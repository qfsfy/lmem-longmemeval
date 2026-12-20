"""Versioned Oracle checkpoints. Only report.json is intended for sharing.

The manifest binds a split of the public dataset to a checkpoint of every card,
not just the clipped reader packet. The original file supplies questions and
grading labels on replay. No transcript or credential is needed by the reader.

    python scripts/benchmark_product_oracle.py snapshot --out BASE --snapshot-embedding hash
    python scripts/benchmark_product_oracle.py snapshot-replay --out BASE --results NEW \
        --typed-memory --snapshot-sha256 TRUSTED_DIGEST

Use --full at capture for all rows. A replay is tied to its immutable BASE
and references its vector files. Pin the printed digest outside that folder
to detect replacement of the manifest plus its local checksum. A hash embedder
only exercises the pipeline. Mock answers are not scored for accuracy.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import time
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from lmem.evals.longmemeval import _to_sessions, load_questions
from lmem.llm.client import _schema_instructions
from lmem.memory.schema import MemoryCard
from lmem.memory.source_copy import SourceCopyGuard
from lmem.memory.sources import SOURCE_TABLES
from lmem.memory.strength import DecayConfig
from lmem.memory.timebase import normalize_day
from lmem.network import normalize_base_url
from lmem.pipeline.generator import AnswerObj, CLAIM_INSTRUCTIONS
from lmem.runtime import FallbackConfig, ResilienceConfig
from scripts import benchmark_product_oracle as oracle
from systems import interactive, retrieval
from systems.embedders import OpenAIEmbedder
from systems.index import DenseIndex
from systems.judge_official import grader_prompt
from systems.prompts import ABSTAIN_PHRASE, GEN_SYSTEM_V3, build_prompt
from systems.runner import ABSTAIN
from systems.three_arm import mcnemar_exact_p

VERSION = 1
READER = dict(max_tokens=400, temperature=0, response_format="json_object", verification=False,
              fallback=False, answer_empty_packet=True)
ATOM_FIELDS = ("subject", "predicate", "object", "kind", "scope", "date", "time_precision",
               "condition", "assertion_type", "importance", "turn_start", "turn_end", "update_intent")
LOCATOR = ("source_id", "session_id", "turn_index", "role", "start", "end")


def digest(data):
    if not isinstance(data, bytes):
        data = json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def elapsed(start):
    return round((time.perf_counter() - start) * 1000, 3)


def checked(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"Snapshot checksum mismatch: {path.name}")
    return raw


def tokens(usage):
    usage = usage or {}
    allowed = {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
               if type(usage.get(k)) is int and usage[k] >= 0}
    if "prompt_tokens" in allowed and "completion_tokens" in allowed:
        allowed.setdefault("total_tokens", allowed["prompt_tokens"] + allowed["completion_tokens"])
    return allowed


def _session_index(row):
    sessions = sorted(_to_sessions(row), key=lambda s: s.date)
    for session in sessions:
        if not normalize_day(session.date):
            raise ValueError("Invalid source session date")
        session.session_id = oracle.session_alias(session.session_id)
    if len({s.session_id for s in sessions}) != len(sessions):
        raise ValueError("Ambiguous source session IDs")
    return sessions


def capture(memory, row):
    """Observe product extraction before deduplication. Never serialize evidence strings."""
    sessions = _session_index(row)
    guards = [SourceCopyGuard(s) for s in sessions]
    stages, calls, atoms = [], [], []
    extract, complete = memory._extract_session, memory.backend.complete

    def observe(*args, **kwargs):
        result = extract(*args, **kwargs)
        for atom in result.atoms:
            if any(g.matches(atom) for g in guards):
                atoms.append({"withheld_source_copy": True})
                continue
            safe = {k: atom[k] for k in ATOM_FIELDS if k in atom}
            safe["refs"] = [{k: loc[k] for k in LOCATOR} for loc in atom["source_refs"]]
            atoms.append(safe)
        return result

    def trace(**kw):
        start = time.perf_counter()
        cfg = kw["model_cfg"]
        event = {"task": kw["task"], "max_tokens": kw.get("max_tokens") or cfg.max_tokens,
                 "temperature": cfg.temperature, "prompt_sha256": digest([kw["system"], kw["user"]])}
        calls.append(event)
        try:
            reply = complete(**kw)
            event.update(usage=tokens(reply.usage), finish_reason=reply.finish_reason)
            return reply
        except Exception as exc:
            # A failed optional call need not invalidate the primary write.
            # Never record the exception message or the provider's response.
            event.update(usage={}, error_type=type(exc).__name__)
            raise
        finally:
            event["ms"] = elapsed(start)

    memory._extract_session, memory.backend.complete = observe, trace
    try:
        for session in sessions:
            calls, atoms = [], []
            start = time.perf_counter()
            status = memory.ingest_session(session)
            conn = memory.store.conn
            if (conn.execute("SELECT 1 FROM source_messages WHERE content<>'' LIMIT 1").fetchone()
                    or conn.execute("SELECT 1 FROM pending_inputs WHERE quote<>'' OR reason<>'' LIMIT 1").fetchone()):
                raise ValueError("Source text survived snapshot ingestion")
            if status["extract_status"] == "extract_exception" or len(atoms) != status["atoms_extracted"]:
                raise ValueError("Extraction failed or incomplete trace")
            stages.append(dict(session=session.session_id, date=session.date, turns=len(session.turns),
                               status=status["extract_status"], ms=elapsed(start), calls=calls, atoms=atoms,
                               counts={k: v for k, v in status.items() if type(v) is int}))
    finally:
        memory._extract_session, memory.backend.complete = extract, complete
    cards = memory.store.all_cards()
    refs = {c.id: memory.sources.reference_locations(c.id) for c in cards}
    meta = list(memory.store.conn.execute("SELECT id,importance,access_count FROM atom_meta ORDER BY id"))
    return dict(cards=[asdict(c) for c in cards], refs=refs, atom_meta=meta, extraction=stages)


def validate(data, row):
    sessions = {s.session_id: s for s in _session_index(row)}
    cards = [MemoryCard(**c) for c in data["cards"]]
    ids = {c.id for c in cards}
    if len(ids) != len(cards) or ids != set(data["refs"]):
        raise ValueError("Snapshot card ID mismatch")
    if any(c.kind not in {"profile", "atom", "fact", "note"} or not c.predicate or not c.value
           or ' — "' in c.content or c.session_id not in sessions for c in cards):
        raise ValueError("Unexpected unrefined or unbound card")
    audit = oracle.audit_text_reuse(row, data["cards"])
    if audit["whole_turn_copy_cards"] or audit["long_passage_copy_cards"] or oracle.guard_hits(row, data["cards"]):
        raise ValueError("Transcript text in snapshot card")
    groups = list(data["refs"].values())
    for step in data["extraction"]:
        if step["session"] not in sessions:
            raise ValueError("Unbound extraction")
        for atom in step["atoms"]:
            if atom == {"withheld_source_copy": True}:
                continue
            if set(atom) - {*ATOM_FIELDS, "refs"}:
                raise ValueError("Unexpected extraction field")
            groups.append(atom["refs"])
    for refs in groups:
        if not refs:
            raise ValueError("Missing source locator")
        for loc in refs:
            s = sessions.get(loc["session_id"])
            i = loc["turn_index"]
            if (set(loc) != set(LOCATOR) or not s or not 0 <= i < len(s.turns)
                    or s.turns[i].role != loc["role"] or not 0 <= loc["start"] < loc["end"] <= len(s.turns[i].content)):
                raise ValueError("Source locator mismatch")
    return cards


def _checkpoint_card(row):
    """Only supply empty fields introduced after the checkpoint's schema."""
    if not hasattr(MemoryCard, "event"):
        return row
    result = {"event": None, **row}
    if isinstance(result["event"], dict):
        from lmem.memory.events import EventFrame

        defaults = {k: [] for k in ("group", "layout") if hasattr(EventFrame, k)}
        result["event"] = {**defaults, **result["event"]}
    return result


def restore(memory, data, cards):
    for card in cards:
        if memory.store.add_card(card) != "inserted":
            raise ValueError("Could not restore card")
    memory.store.conn.executemany("INSERT INTO atom_meta VALUES(?,?,?)", data["atom_meta"])
    memory.store.conn.commit()
    # JSON arrays represent both tuple and list fields. Compare the canonical
    # wire representation without mutating the original checkpoint.
    expected = [_checkpoint_card(row) for row in data["cards"]]
    if digest([asdict(c) for c in memory.store.all_cards()]) != digest(expected):
        raise ValueError("Restored store differs from checkpoint")


def _test_vector(text):
    """Small, deterministic bag-of-words vector for offline pipeline tests only."""
    result = np.zeros(128, dtype="<f4")
    for word in re.findall(r"\w+", text.casefold()):
        result[hashlib.sha256(word.encode()).digest()[0] % 128] += 1
    return result


class FrozenVectors:
    """Bind exact text and role to unnormalised float32 output; never fall back to live."""
    def __init__(self, table):
        self.table = table

    def embed(self, texts):
        return [self.table["doc", t] for t in texts]

    def query_embed(self, texts):
        return [self.table["query", t] for t in texts]


def vectors(path, cards, question, spec, args, cached=None):
    if spec["kind"] == "none" or not cards:
        if cached:
            raise ValueError("Unexpected vector cache")
        return None, {}
    inputs = list(dict.fromkeys(("doc", c.content) for c in cards)) + [("query", question)]
    keys = [digest([spec, side, text]) for side, text in inputs]
    if cached is not None:
        if cached.get("keys") != keys:
            raise ValueError("Vector model, input or order mismatch")
        raw = checked(path, cached["sha256"])
        matrix = np.frombuffer(raw, dtype="<f4").reshape(len(keys), cached["dimensions"])
    else:
        start = time.perf_counter()
        costs = []
        if spec["kind"] == "hash":
            outputs = [_test_vector(text) for _, text in inputs]
        else:
            with closing(OpenAIEmbedder(args.embed_url, spec["model"], args.embed_key,
                                        timeout_s=args.request_timeout)) as backend:
                post = backend._post

                def counted(*a, **kw):
                    result = post(*a, **kw)
                    costs.append(tokens(result.get("usage") or {}))
                    return result

                backend._post = counted
                outputs = backend.embed([t for _, t in inputs[:-1]]) + backend.query_embed([question])
        matrix = np.asarray(outputs, dtype="<f4")
        raw = matrix.tobytes()
        cached = dict(keys=keys, dimensions=matrix.shape[1], sha256=digest(raw),
                      ms=elapsed(start), usage=costs)
        path.write_bytes(raw)
    if matrix.ndim != 2 or not matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("Invalid benchmark vectors")
    return FrozenVectors(dict(zip(inputs, matrix, strict=True))), cached


def retrieve(memory, row, embedder):
    """Trace the production candidate pool, each scoring channel, and post-budget packet."""
    trace = {"dense": []}
    if embedder:
        memory.embedder = embedder
        memory.index = DenseIndex(embedder)
        memory._refresh_index()
        search = memory.index.search

        def dense(*a, **kw):
            trace["dense"] = search(*a, **kw)
            if memory.index.last_error:
                raise ValueError("Frozen vector lookup failed")
            return trace["dense"]

        memory.index.search = dense
    rank = memory.store.rank_lexical

    def lexical(query, k, by_id):
        hits = rank(query, k, by_id)
        trace.update(visible_ids=list(by_id), k=k, lexical=[(c.id, s) for c, s in hits])
        return hits

    memory.store.rank_lexical = lexical
    start = time.perf_counter()
    ev, cards, meta = memory._select_answer_evidence(
        row["question"], normalize_day(row["question_date"]), None, None, False)
    if embedder and memory._ready_index() is None:
        raise ValueError("Frozen vectors not used for retrieval")
    rrf = Counter()
    for hits in (trace["lexical"], trace["dense"]):
        for pos, (cid, _) in enumerate(hits, 1):
            rrf[cid] += 1 / (retrieval.RRF_K + pos)
    trace.update(ms=elapsed(start), query_info=ev.info, as_of=ev.as_of, visibility=ev.visibility,
                 gate_passed=cards is not None, budget=meta, rrf_k=retrieval.RRF_K, rrf=rrf,
                 candidates=[c.id for c in ev.cards], final=[c.brief(i) for i, c in enumerate(cards or [], 1)])
    return trace, cards or []


def answer(memory, row, cards, trace, config, args, prior):
    """One initial generation even on empty evidence. No retries, verifier or fallback."""
    question, qtype = row["question"], trace["query_info"]["qtype"]
    options = {"typed_memory": memory.typed_memory} if "typed_memory" in inspect.signature(build_prompt).parameters else {}
    user = build_prompt(cards, question, trace["as_of"], qtype, **options)
    system = GEN_SYSTEM_V3 + CLAIM_INSTRUCTIONS
    key = digest([config["reader"], system + _schema_instructions(AnswerObj), user])
    if prior and prior["prompt_sha256"] == key:
        return dict(prior, reused=True)
    if config["reader"]["protocol"] == "openai" and args.snapshot_llm != "openai":
        raise ValueError("Changed reader request, explicitly opt into --snapshot-llm openai to reread")
    start = time.perf_counter()
    if memory.llm_choice.protocol == "openai":
        create = memory.backend._create_with_retry
        attempts = 0

        def one_attempt(*a, **kw):
            nonlocal attempts
            attempts += 1
            if attempts != 1:
                raise ValueError("Reader request adaptation is not allowed")
            kw["max_attempts"] = 1
            return create(*a, **kw)

        memory.backend._create_with_retry = one_attempt
        if effort := config["reader"].get("reasoning_effort"):
            memory.llm_choice.extra_body["reasoning_effort"] = effort
    response = memory.backend.complete(
        task="generate", model_cfg=memory._model_cfg("gen"), user=user, system=system,
        schema=AnswerObj, fast_fail=True, max_tokens=READER["max_tokens"], temperature=0,
        extra={"question": question, "evidence": trace["final"], "reader_stage": "initial",
               "answer_timeout_s": args.request_timeout})
    obj = response.data
    text = response.text.strip()
    if obj is not None:
        text = ABSTAIN if obj.abstained else obj.answer.strip() or ABSTAIN
    claims = obj.supported_claims(len(cards)) if obj and text != ABSTAIN else []
    return dict(prompt_sha256=key, hypothesis=text, claims=claims, parsed=obj is not None,
                generated=bool(response.text.strip()),
                abstained=text.lower().strip(". !") == ABSTAIN_PHRASE, usage=tokens(response.usage),
                finish_reason=response.finish_reason, ms=elapsed(start), reused=False)


def judge(row, result, config, args, old):
    if config["judge"] is None:
        return {"verdict": "not_run"}
    text = result["hypothesis"]
    prompt = grader_prompt(row["question_type"], row["question"], str(row["answer"]), text,
                           row["question_id"].endswith("_abs"))
    key = digest([config["judge"], prompt])
    if old and old["prompt_sha256"] == key:
        return dict(old, reused=True)
    if args.snapshot_llm != "openai":
        raise ValueError("Changed judge request, explicitly opt into --snapshot-llm openai to regrade")
    start = time.perf_counter()
    verdict, usage = oracle.grade_with_usage(row, text, args.grader)
    return dict(verdict=verdict, usage=tokens(usage), prompt_sha256=key, ms=elapsed(start), reused=False)


def _metrics(row, data):
    refs = {cid: [(loc["session_id"], loc["turn_index"]) for loc in refs]
            for cid, refs in data["refs"].items()}
    final = [c["id"] for c in data["retrieval"]["final"]]
    gold = oracle.gold_turns(row)
    return dict(gold=len(gold), available=oracle.recall(refs, refs, gold),
                candidates=oracle.recall(data["retrieval"]["candidates"], refs, gold),
                first=oracle.recall(final[:1], refs, gold) > 0, covered=oracle.recall(final, refs, gold),
                passed=data["judge"]["verdict"] == "yes", prompt=data["reader"]["prompt_sha256"],
                final=digest(data["retrieval"]["final"]))


def _pair(pairs, key):
    up = sum(not a[key] and b[key] for a, b in pairs)
    down = sum(a[key] and not b[key] for a, b in pairs)
    return dict(gained=up, lost=down, p=mcnemar_exact_p(up, down))


def report(records, replay):
    """An allowlist of aggregate numeric fields, no prompts, identifiers, URLs or answers."""
    costs = {stage: Counter(ms=0, calls=0) for stage in ("write", "vectors", "retrieval", "reader", "judge")}

    def cost(stage, ms, calls):
        stats = costs[stage]
        stats["ms"] += ms
        stats["calls"] += len(calls)
        for usage in calls:
            stats.update(tokens(usage))
            stats["missing_usage"] += not bool(tokens(usage))

    for _, _, data in records:
        if not replay:
            for step in data["extraction"]:
                cost("write", step["ms"], [c["usage"] for c in step["calls"]])
                costs["write"]["failed_calls"] += sum("error_type" in c for c in step["calls"])
            if info := data["vectors"]:
                cost("vectors", info["ms"], info["usage"])
        cost("retrieval", data["retrieval"]["ms"], [])
        for stage in ("reader", "judge"):
            if "ms" in data[stage] and not data[stage]["reused"]:
                cost(stage, data[stage]["ms"], [data[stage]["usage"]])
    result = {"stages": costs, "questions": len(records)}
    for values in costs.values():
        values["ms"] = round(values["ms"], 3)
    graded = any(data["judge"]["verdict"] != "not_run" for _, _, data in records)
    for name, absq in (("answerable", False), ("abstention", True)):
        group = [(old, data) for row, old, data in records if row["question_id"].endswith("_abs") == absq]
        scores = [d["metrics"] for _, d in group]
        result[name] = stats = dict(n=len(group), invalid=sum(d["judge"]["verdict"] == "invalid" for _, d in group),
                                    parsed=sum(d["reader"]["parsed"] for _, d in group),
                                    abstained=sum(d["reader"]["abstained"] for _, d in group))
        if graded:
            stats["passed"] = sum(s["passed"] for s in scores)
        if not absq:
            for k in ("gold", "available", "candidates", "first", "covered"):
                stats[k] = sum(s[k] for s in scores)
        if replay:
            pairs = [(old["metrics"], d["metrics"]) for old, d in group]
            stats["changed_prompts"] = sum(a["prompt"] != b["prompt"] for a, b in pairs)
            stats["changed_final"] = sum(a["final"] != b["final"] for a, b in pairs)
            if graded:
                usable = [(a["metrics"], b["metrics"]) for a, b in group
                          if "invalid" not in (a["judge"]["verdict"], b["judge"]["verdict"])]
                stats["paired_answers"] = dict(n=len(usable), **_pair(usable, "passed"))
            if not absq:
                stats["paired_first"] = _pair(pairs, "first")
                stats["coverage_delta"] = sum(b["covered"] - a["covered"] for a, b in pairs)
    return result


def _connection(args):
    args.api_key = os.getenv(args.api_key_env) if args.api_key_env else ""
    if args.api_key_env and not args.api_key:
        raise ValueError("Missing LLM key")
    args.url = normalize_base_url("openai", args.url)
    args.model = args.model.strip()
    if not args.model:
        raise ValueError("Missing model name")
    return dict(protocol="openai", model=args.model, endpoint_sha256=digest(args.url))


def _grader(args):
    url = normalize_base_url("openai", args.judge_url or args.url)
    model = (args.judge_model or args.model).strip()
    # Never forward the reader's key to an independently selected endpoint.
    args.judge_key = os.getenv(args.judge_api_key_env) if args.judge_api_key_env else (
        "" if args.judge_url else args.api_key)
    if not model or (args.judge_api_key_env and not args.judge_key):
        raise ValueError("Missing judge model or key")
    args.grader = SimpleNamespace(url=url, model=model, api_key=args.judge_key)
    return dict(protocol="openai", model=model, endpoint_sha256=digest(url), temperature=0, max_tokens=8)


def _config(args, old):
    live = args.snapshot_llm == "openai"
    if not live and any((args.judge_model, args.judge_url, args.judge_api_key_env)):
        raise ValueError("Judge options require --snapshot-llm openai")
    if old:
        if any((args.snapshot_embedding, args.embed_model, args.embed_url, args.embed_api_key_env)):
            raise ValueError("Replay uses only the pinned embedding cache")
        settings = old["config"].copy()
        if args.snapshot_llm and args.snapshot_llm != settings["reader"]["protocol"]:
            raise ValueError("Snapshot model mismatch")
        if live and dict(_connection(args), **READER,
                         reasoning_effort=settings["reader"]["reasoning_effort"]) != settings["reader"]:
            raise ValueError("Reader model or endpoint mismatch")
        if args.reader_effort and args.reader_effort != settings["reader"]["reasoning_effort"]:
            raise ValueError("Reader effort mismatch")
        if live and _grader(args) != settings["judge"]:
            raise ValueError("Judge model or endpoint mismatch")
    else:
        if args.reader_effort and not live:
            raise ValueError("--reader-effort requires --snapshot-llm openai")
        connection = _connection(args) if live else dict(protocol="mock", model="mock")
        embedding = {"kind": args.snapshot_embedding or "none"}
        if embedding["kind"] == "openai":
            if not args.embed_model or not args.embed_url:
                raise ValueError("Set --embed-url and --embed-model for live embeddings")
            args.embed_key = os.getenv(args.embed_api_key_env) if args.embed_api_key_env else ""
            if args.embed_api_key_env and not args.embed_key:
                raise ValueError("Missing embedding key")
            embedding.update(model=args.embed_model, endpoint_sha256=digest(normalize_base_url("openai", args.embed_url)))
        elif embedding["kind"] == "hash":
            embedding.update(model="offline-bow-sha256-v1", dimensions=128)
        settings = dict(writer=dict(connection, capacity=400, derived_only=False, archive="memory",
                                    source_retention_minutes=0, detailed_events=args.detailed_events,
                                    repair_replies=args.repair_replies),
                        reader=dict(connection, **READER, reasoning_effort=args.reader_effort),
                        source_excerpts=False, typed_memory=False, adaptive_retrieval=False,
                        judge=_grader(args) if live else None,
                        embedding=embedding, evidence_tokens=6000, decay=False)
    if args.typed_memory is not None:
        settings["typed_memory"] = args.typed_memory
    if args.adaptive_retrieval is not None:
        settings["adaptive_retrieval"] = args.adaptive_retrieval
    if args.evidence_tokens is not None:
        settings["evidence_tokens"] = args.evidence_tokens
    return settings


def _load(args, data_hash):
    path = args.out
    expected = (path / "manifest.sha256").read_text().strip()
    if args.snapshot_sha256 and args.snapshot_sha256 != expected:
        raise ValueError("Trusted manifest digest mismatch")
    previous = json.loads(checked(path / "manifest.json", expected))
    if previous["version"] != VERSION or previous["data_sha256"] != data_hash or previous.get("base_sha256"):
        raise ValueError("Incompatible snapshot or dataset")
    checked(path / "report.json", previous["report_sha256"])
    return previous, expected


def _save(path, payload, args):
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
    for attr in ("api_key", "embed_key", "judge_key"):
        secret = getattr(args, attr, "")
        if secret and json.dumps(secret, ensure_ascii=False)[1:-1].encode() in encoded:
            raise ValueError("Credential found in snapshot")
    path.write_bytes(encoded)
    return digest(encoded)


def _memory(args, config):
    choice = interactive.LLMChoice()
    if args.snapshot_llm == "openai":
        choice = interactive.LLMChoice(protocol="openai", model=args.model, base_url=args.url,
                                       api_key=args.api_key or "local")
    extra = {"adaptive_retrieval": True} if config["adaptive_retrieval"] else {}
    if config["writer"].get("detailed_events"):
        extra["detailed_events"] = True
    if config["writer"].get("repair_replies"):
        extra["repair_replies"] = True
    return interactive.InteractiveMemory(
        store_path=":memory:", llm=choice, embed=interactive.EmbedChoice("none"),
        source_retention_minutes=0, source_recall=False, source_excerpts=False,
        capacity=400, verify=False, touch_on_answer=False, decay_cfg=DecayConfig(),
        fallback=FallbackConfig(enabled=False), typed_memory=config["typed_memory"],
        evidence_tokens=config["evidence_tokens"], answer_max_tokens=READER["max_tokens"],
        resilience=ResilienceConfig(llm_timeout_s=args.request_timeout, operation_timeout_s=args.operation_timeout),
        **extra)


def _preflight(path, manifest, ids, by_id):
    """Check the complete split before any possible billable call on replay."""
    if [r["id"] for r in manifest["packets"]] != ids:
        raise ValueError("Snapshot split or ordering mismatch")
    packets = []
    for i, qid in enumerate(ids):
        entry = manifest["packets"][i]
        data = json.loads(checked(path / f"{i:04d}.json", entry["sha256"]))
        if data["row_sha256"] != digest(by_id[qid]) or data["id"] != qid:
            raise ValueError("Wrong snapshot row")
        cache = data["vectors"]
        expected = bool(data["cards"]) and manifest["config"]["embedding"]["kind"] != "none"
        if not isinstance(cache, dict) or bool(cache) != expected:
            raise ValueError("Missing or unexpected vector cache")
        if cache:
            if cache["dimensions"] != manifest["dimensions"]:
                raise ValueError("Vector dimension mismatch")
            checked(path / f"{i:04d}.f32", cache["sha256"])
        packets.append(data)
    return packets


def run(args):
    start = time.perf_counter()
    replay = args.mode == "snapshot-replay"
    if replay != bool(args.results) or (not replay and args.snapshot_sha256):
        raise ValueError("snapshot-replay requires a fresh --results directory, snapshot takes only --out")
    root = args.source_root.resolve()
    if not Path(interactive.__file__).resolve().is_relative_to(root):
        raise ValueError("The selected product checkout was not loaded")
    data_hash = digest(args.data.read_bytes())
    old, parent = _load(args, data_hash) if replay else (None, None)
    rows = load_questions(args.data)
    by_id = {r["question_id"]: r for r in rows}
    if not rows or len(by_id) != len(rows) or any(not normalize_day(r["question_date"]) for r in rows):
        raise ValueError("Invalid IDs or dates in Oracle data")
    ids = args.question_id or ([r["id"] for r in old["packets"]] if replay and not args.full else
                               [r["question_id"] for r in oracle.sample(rows, full=args.full)])
    if len(set(ids)) != len(ids) or not set(ids) <= by_id.keys():
        raise ValueError("Unknown or repeated question")
    config = _config(args, old)
    if replay:
        packets = _preflight(args.out / "private", old, ids, by_id)
    output = args.results if replay else args.out
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Snapshot output must be a fresh directory")
    target = output / "private"
    target.mkdir(parents=True, exist_ok=False)
    manifest = dict(version=VERSION, data_sha256=data_hash, source_sha256=oracle.source_hash(root),
                    runner_sha256=digest(Path(__file__).read_bytes() + Path(oracle.__file__).read_bytes()),
                    config=config, base_sha256=parent, packets=[], request_timeout=args.request_timeout,
                    operation_timeout=args.operation_timeout)
    records = []
    dimensions = set()
    for i, qid in enumerate(ids):
        row = by_id[qid]
        name = f"{i:04d}"
        prior = packets[i] if replay else None
        if replay:
            data = prior.copy()
        else:
            history = {k: row[k] for k in ("haystack_session_ids", "haystack_dates") if k in row}
            history["haystack_sessions"] = [
                [{k: turn[k] for k in ("role", "content") if k in turn} for turn in turns]
                for turns in row["haystack_sessions"]
            ]
            with _memory(args, config) as writer:
                data = dict(id=qid, row_sha256=digest(row), **capture(writer, history))
        cards = validate(data, row)
        # The initial reader, like replay, starts cold. The writer's source
        # archive, evidence locations and in-process caches stay behind.
        query = {k: row[k] for k in ("question", "question_date")}
        with _memory(args, config) as memory:
            restore(memory, {k: data[k] for k in ("cards", "atom_meta")}, cards)
            for table in SOURCE_TABLES:
                if memory.store.conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
                    raise ValueError("Unexpected source records in snapshot reader")
            embedder, info = vectors(args.out / "private" / (name + ".f32"), cards, row["question"],
                                     config["embedding"], args, data["vectors"] if replay else None)
            if info:
                dimensions.add(info["dimensions"])
                if len(dimensions) > 1:
                    raise ValueError("Embedding dimensions changed between questions")
            trace, final = retrieve(memory, query, embedder)
            result = answer(memory, query, final, trace, config, args, prior and prior["reader"])
            grading = {k: row[k] for k in ("question", "question_id", "question_type", "answer") if k in row}
            verdict = judge(grading, result, config, args, prior and prior["judge"])
            data.update(vectors=info, retrieval=trace, reader=result, judge=verdict)
            data["metrics"] = _metrics(row, data)
            sha = _save(target / (name + ".json"), data, args)
            manifest["packets"].append(dict(id=qid, sha256=sha))
            records.append((row, prior, data))
    stats = report(records, replay)
    stats["wall_ms"] = elapsed(start)
    manifest["dimensions"] = next(iter(dimensions), None)
    stats["profile"] = dict(version=VERSION, replay=replay, cold_reader=True,
                            mock=config["reader"]["protocol"] == "mock",
                            typed_memory=config["typed_memory"], adaptive_retrieval=config["adaptive_retrieval"],
                            evidence_tokens=config["evidence_tokens"], dimensions=manifest["dimensions"],
                            test_vectors=config["embedding"]["kind"] == "hash")
    manifest["report_sha256"] = _save(output / "report.json", stats, args)
    sha = _save(output / "manifest.json", manifest, args)
    (output / "manifest.sha256").write_text(sha + "\n", encoding="ascii")
    print(json.dumps(dict(manifest_sha256=sha, **stats)))
