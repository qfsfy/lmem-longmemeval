"""Compare the normal reader on frozen facts, bounded quotations, or typed retrieval."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import re
import sqlite3
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts import benchmark_product_oracle as oracle
from scripts.bench.build_competition_evidence import CACHE as ORACLE_ATOM_CACHE, project_source
from lmem.evals.longmemeval import _to_sessions, load_questions
from lmem.memory.grounding import contextual_episodes, ground_atom
from lmem.memory.input_pipeline import estimate_tokens
from lmem.memory.schema import MemoryCard
from lmem.memory.timebase import normalize_day
from lmem.runtime import FallbackConfig, ResilienceConfig
from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
from systems.three_arm import mcnemar_exact_p
from systems.write import atom_to_card, supersede_conflicts


TYPED_SEED = "typed-memory-20261125-v1"
TYPED_MODES = {"typed-structure", "typed-full"}


def typed_sample(rows, size):
    groups = defaultdict(list)
    for row in rows:
        groups[row["question_type"], row["question_id"].endswith("_abs")].append(row)

    def digest(row):
        return hashlib.sha256(f"{TYPED_SEED}/{row['question_id']}".encode()).digest()

    # Give each observed stratum representation, then sample the remaining rows
    # together so large categories contribute more questions.
    minimum = min(3, size // len(groups))
    ranked = [sorted(group, key=digest) for group in groups.values()]
    selected = [row for group in ranked for row in group[:minimum]]
    rest = sorted((row for group in ranked for row in group[minimum:]), key=digest)
    return sorted([*selected, *rest[:size - len(selected)]], key=digest)


def frozen_atoms(rows, cache):
    # Resolve each legacy file against the full dataset, even when judging a subset.
    keys = {row["question_id"]: project_source(row)[0] for row in rows}
    unique = Counter(keys.values())
    by_question = {}
    digests = {}
    for question_id, key in keys.items():
        path = cache / (key + ".json")
        if unique[key] != 1 or not path.is_file():
            continue
        raw = path.read_bytes()
        by_question[question_id] = json.loads(raw)
        digests[key] = hashlib.sha256(raw).hexdigest()
    if not digests:
        raise ValueError("No uniquely matched frozen atom snapshots")
    fingerprint = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
    return by_question, fingerprint


def capture_typed_inputs(memory, session, cached, refs):
    episodes = contextual_episodes(session) if cached else []
    memory.sources.capture(session, episodes, record_attempts=False)
    for index, atom in enumerate(cached):
        for episode in episodes:
            grounded, _ = ground_atom(atom, episode)
            if grounded is not None:
                break
        else:
            continue
        # Persist a compact fact plus provenance. The archive owns verbatim text.
        card = atom_to_card({**grounded, "quote": ""}, session)
        card.id = hashlib.sha256(f"{session.session_id}/{index}".encode()).hexdigest()[:12]
        memory.store.add_card(card)
        memory.store.upsert_atom_meta(card.id, grounded["importance"])
        supersede_conflicts(memory.store, [card], session.date)
        memory.sources.record_evidence(card.id, grounded["source_refs"])
        refs[card.id] = [[r["session_id"], r["turn_index"]] for r in grounded["source_refs"]]


def read_facts(frozen, qid, memory):
    packet = json.loads((frozen / (qid + ".cards.json")).read_text(encoding="utf-8"))
    cards = [MemoryCard(**row) for row in packet["cards"]]
    oracle.audit_cards(cards)
    for card in cards:
        memory.store.add_card(card)
    # Restore the facts' original provenance and importance, not retrieval results.
    uri = (frozen / (qid + ".sqlite3")).resolve().as_uri() + "?mode=ro"
    db = memory.store.conn
    with closing(sqlite3.connect(uri, uri=True)) as src:
        for cid, value in src.execute("SELECT id,importance FROM atom_meta"):
            memory.store.upsert_atom_meta(cid, value)
        for edge in src.execute(
                "SELECT e.card_id,e.source_id,e.quote_start,e.quote_end,s.message_id,s.start,s.end "
                "FROM memory_evidence e JOIN source_spans s ON e.source_id=s.source_id"):
            cid, sid, a, b, mid, start, end = edge
            if not db.execute("SELECT 1 FROM source_messages WHERE message_id=?", (mid,)).fetchone():
                raise RuntimeError("Frozen provenance does not match this exact archive")
            db.execute("INSERT OR IGNORE INTO source_spans VALUES(?,?,?,?)", (sid, mid, start, end))
            db.execute("INSERT OR IGNORE INTO memory_evidence VALUES(?,?,?,?)", (cid, sid, a, b))
        db.commit()
    return packet["turns"]


def session_in_prompt(prompt, history):
    return any(messages and all(text in prompt for text in messages)
               for messages in history.values())


def output_kind(result):
    if result["citation_status"] == "abstain":
        return "abstention"
    if result["citation_status"] == "retrieval" or result["degraded_to"] == "evidence":
        return "evidence_only"
    return "answer"


def check_evidence(evidence, history, fact_ids, allow, excerpt_limit=6, fused=False, full_packet=False):
    locations = set()
    excerpt_ids = set()
    intervals = {}
    extra = 0
    for item in evidence:
        if item["kind"] != "source_excerpt":
            if item["id"] not in fact_ids:
                raise ValueError("Unexpected derived fact in the reader")
            continue
        if not allow:
            raise ValueError("Facts-only reader received a source quotation")
        if item["id"] in excerpt_ids:
            raise ValueError("A quotation identifier appeared twice in the evidence")
        ref, = item["source_refs"]
        sid, turn = ref["session_id"], ref["turn_index"]
        start, end = ref["start"], ref["end"]
        text = history[sid][turn]
        if not (0 <= start < end <= len(text) and end - start <= 480):
            raise ValueError("A quotation exceeded its published position or length")
        if item["content"] != text[start:end]:
            raise ValueError("Quoted text differs from its source interval")
        key = (sid, turn)
        previous = intervals.setdefault(key, [])
        if previous:
            if not fused or len(previous) >= 3:
                raise ValueError("One turn occupied too many excerpt slots")
            for lo, hi in previous:
                left, right = (hi, start) if hi <= start else (end, lo)
                if not any(left <= m.start() and m.end() <= right
                           for m in re.finditer(r"[a-zA-Z0-9]+|[^\W_]", text)):
                    raise ValueError("Two quotations from the same turn overlap or disclose the intervening words")
            extra += 1
        elif full_packet and extra:
            raise ValueError("An additional anchor followed the supplemental excerpts")
        previous.append((start, end))
        locations.add((sid, turn))
        excerpt_ids.add(item["id"])
    if len(excerpt_ids) > excerpt_limit:
        raise ValueError("The requested count limit on archived quotations was exceeded")
    if fused and (len(locations) > 12 or extra > 4):
        raise ValueError("The requested 12-anchor and 4-supplement limits were exceeded")
    if fused and full_packet and extra:
        for sid in {sid for (sid, _), spans in intervals.items() if len(spans) > 1}:
            size = sum(len(text) for text in history[sid])
            exposed = sum(hi - lo for (s, _), spans in intervals.items() if s == sid for lo, hi in spans)
            if exposed > 0.9 * size:
                raise ValueError("Supplemental excerpts crossed the session exposure cap")
    return locations, excerpt_ids


def observed_complete(backend, history, facts, allow, events, evidence_budget=None, trace_drafts=False,
                      excerpt_limit=6, fused=False):
    original = backend.complete
    def complete(**kw):
        user = kw.get("user", "")
        # The product quotes may JSON-escape controls and delimiters.
        plain = user.replace(r"\n", "\n").replace(r'\"', '"').replace(r"\\", "\\")
        extra = kw.get("extra") or {}
        items = extra.get("evidence", [])
        task = kw["task"]
        stage = extra.get("reader_stage", task)
        body = user.rpartition("\nMemories:\n")[2]
        body_sha = hashlib.sha256(body.encode()).hexdigest()
        rendered = body.splitlines()
        line_hashes = [hashlib.sha256(line.encode()).hexdigest() for line in rendered]
        ids = [item["id"] for item in items]
        try:
            if session_in_prompt(user, history) or session_in_prompt(plain, history):
                raise ValueError("An entire history session entered the model prompt")
            check_evidence(items, history, facts, allow, excerpt_limit, fused, task=="generate" and fused)
            if task == "generate":
                if len(rendered) != len(items) or any(
                        item["kind"] == "source_excerpt" and not line.endswith(
                            json.dumps(item["content"], ensure_ascii=False))
                        for line, item in zip(rendered, items)):
                    raise ValueError("Rendered prompt differs from the bounded evidence list")
            if task in ("generate", "verify") and evidence_budget is not None:
                if not body or estimate_tokens(body) > evidence_budget:
                    raise ValueError("Reader prompt has missing or over-budget evidence")
                previous = [e for e in events if e.get("task") == "generate"]
                if task == "verify":
                    # Hash the complete rendered line, including its original citation number,
                    # so a verifier can request a subset without renumbering or substituting it.
                    matches = [re.match(r"^\[(\d+)\] ", line) for line in rendered]
                    indices = [int(match[1]) - 1 for match in matches if match]
                    matching_ids = None
                    declared = [item.get("cite", i + 1) for item, i in zip(items, indices)]
                    if (len(indices) == len(set(indices)) == len(rendered) and
                            (not items or declared == [i + 1 for i in indices])):
                        for e in reversed(previous):
                            if all(0 <= i < len(e["evidence_ids"]) and h == e["evidence_line_sha256"][i]
                                   for i, h in zip(indices, line_hashes)):
                                expected = [e["evidence_ids"][i] for i in indices]
                                if not ids or ids == expected:
                                    matching_ids = expected
                                    break
                    if matching_ids is None:
                        raise ValueError("Verifier saw a different evidence list from the submitted proposal")
                    ids = matching_ids
                if stage == "revision" and not any(e["evidence_ids"] == ids and
                                                    e["evidence_sha256"] == body_sha for e in previous):
                    raise ValueError("Revision changed the fixed evidence list")
        except ValueError as exc:
            events.append({"invalid": str(exc)})
            raise
        event = {"task": task, "reader_stage": stage, "chars": len(user),
                 "sha256": hashlib.sha256(user.encode()).hexdigest(), "evidence_sha256": body_sha,
                 "system_sha256": hashlib.sha256((kw.get("system") or "").encode()).hexdigest(),
                 "evidence_line_sha256": line_hashes, "evidence_ids": ids,
                 "evidence_items": len(ids), "validated": True}
        events.append(event)
        started = time.perf_counter()
        try:
            response = original(**kw)
        except Exception as exc:
            event["error_type"] = type(exc).__name__
            raise
        finally:
            event["elapsed_ms"] = (time.perf_counter() - started) * 1000
        usage = response.usage or {}
        event.update({k: usage[k] for k in ("prompt_tokens", "completion_tokens") if k in usage})
        if trace_drafts:
            if task == "generate":
                data = getattr(response, "data", None)
                event["draft"] = {"answer": getattr(data, "answer", None),
                                  "abstained": getattr(data, "abstained", None)}
                if hasattr(data, "evidence_notes"):
                    event["draft"]["evidence_notes"] = data.evidence_notes
                    try:
                        fields = list(json.loads(response.text))
                        event["draft"]["notes_before_answer"] = fields.index("evidence_notes") < fields.index("answer")
                    except (TypeError, ValueError):
                        event["draft"]["notes_before_answer"] = None
                if data is None:
                    event["draft"]["answer"] = getattr(response, "text", "")
            elif task == "verify":
                from lmem.pipeline.generator import parse_verdict
                raw = response.text or ""
                verdict = parse_verdict(raw, extra.get("question", ""))
                event["verdict"] = {"text": raw, "quality": verdict.quality, "status": verdict.status,
                                    "issue": verdict.issue, "question_part": verdict.question_part}
        return response
    return complete


def score_arm(memory, row, refs, history, args, allow, name=None):
    q = row["question"]
    day = normalize_day(row["question_date"])
    ids = {c.id for c in memory.store.all_cards()}
    events = []
    fused = args.excerpt_ranking == "dialogue_fused"
    observer = observed_complete(memory.backend, history, ids, allow, events, args.evidence_tokens,
                                 args.trace_drafts, args.excerpt_limit, fused)
    with patch.object(memory.backend, "complete", observer):
        before_search = time.perf_counter()
        found = memory.search(q, k=8, as_of=day, use_source_excerpts=allow)
        before_answer = time.perf_counter()
        result = memory.answer(q, as_of=day, use_source_excerpts=allow)
        after_answer = time.perf_counter()
    if any(e.get("invalid") for e in events):
        raise ValueError(str(events))
    gold = oracle.gold_turns(row)
    evidence = result["evidence"]
    if (result["meta"].get("verification_strategy") != args.verification_strategy or
            result["meta"].get("reader_verification", {}).get("strategy") != args.verification_strategy):
        raise ValueError("Product reader did not record its requested verification strategy")
    search_turns, _ = check_evidence(found, history, ids, allow, args.excerpt_limit, fused)
    final_turns, excerpt_ids = check_evidence(evidence, history, ids, allow, args.excerpt_limit, fused, fused)
    if result["meta"].get("evidence_estimated_tokens", 0) > args.evidence_tokens:
        raise ValueError("Product exceeded the common evidence budget")
    cites = result.get("citations", [])
    if any(i < 1 or i > len(evidence) for i in cites):
        raise ValueError("Citation outside the final evidence list")
    used = [evidence[i - 1] for i in cites]
    used_turns, cited_excerpts = check_evidence(used, history, ids, allow, args.excerpt_limit, fused)
    quoted_chars = sum(len(item["content"]) for item in evidence if item["kind"] == "source_excerpt")
    archive_chars = sum(len(turn) for turns in history.values() for turn in turns)
    def covered(positions, items):
        turns = positions | {tuple(loc) for item in items for loc in refs.get(item["id"], [])}
        return len(turns & gold)
    return {"arm": name or ("with_excerpts" if allow else "facts_only"), "hypothesis": result["answer"],
            "search_ms": (before_answer - before_search) * 1000, "answer_ms": (after_answer - before_answer) * 1000,
            "abstain": result["citation_status"] == "abstain",
            "output_kind": output_kind(result),
            "generated": result["generated"], "degraded_to": result["degraded_to"],
            "citation_status": result["citation_status"], "claim_count": len(result.get("claim_citations", [])),
            "claim_citations": result.get("claim_citations", []),
            "reader_verification": result["meta"].get("reader_verification", {}),
            "verification_strategy": result["meta"]["verification_strategy"],
            "gate_action": result["meta"].get("gate_action", ""),
            "citations": cites, "llm_status": result["llm_status"],
            "final_cards": len(evidence), "final_excerpts": len(excerpt_ids),
            "quoted_chars": quoted_chars, "exposed_fraction": quoted_chars / max(1, archive_chars),
            "cited_cards": len(cites), "cited_excerpts": len(cited_excerpts),
            "gold_turns": len(gold), "search8_gold": covered(search_turns, found),
            "final_gold": covered(final_turns, evidence), "cited_gold": covered(used_turns, used),
            "evidence_estimated_tokens": result["meta"].get("evidence_estimated_tokens", 0),
            "evidence": [{"id": x["id"], "kind": x["kind"], "source_refs": x.get("source_refs", [])}
                         for x in evidence], "calls": events,
            "retrieval": result["meta"].get("source_excerpt_retrieval", {}),
            **({"memory_types": dict(Counter(item["memory_type"] for item in evidence if "memory_type" in item))}
               if name == "typed" else {})}


def run_case(row, args):
    structural = args.mode in {"structure", "typed-structure"}
    typed = args.mode in TYPED_MODES
    llm = (LLMChoice(protocol="mock") if structural else
           LLMChoice(protocol="openai", model=args.model, base_url=args.url, api_key=args.api_key or "local"))
    options = {}
    if "excerpt_ranking" in inspect.signature(InteractiveMemory).parameters:
        options.update(excerpt_limit=args.excerpt_limit, excerpt_ranking=args.excerpt_ranking)
    elif args.excerpt_limit != 6 or args.excerpt_ranking != "passage":
        raise ValueError("This product version does not implement configurable excerpt ranking and limits")
    if typed:
        options["typed_memory"] = False
    memory = InteractiveMemory(llm=llm, embed=args.embedding_choice, source_excerpts=True, **options,
                               avoid_full_source_sessions=True,
                               verification_strategy=args.verification_strategy,
                               evidence_tokens=args.evidence_tokens, touch_on_answer=False,
                               fallback=FallbackConfig(enabled=False), resilience=ResilienceConfig(
                                   llm_timeout_s=60, operation_timeout_s=180, index_wait_s=15))
    try:
        if args.embed != "none" and memory.embedder is None:
            raise RuntimeError("Selected embedding service or frozen vector cache is unavailable")
        history, refs = {}, {}
        sessions = _to_sessions(row)
        frozen = args.atoms_by_question.get(row["question_id"]) if typed else None
        atoms = frozen if frozen is not None else [[] for _ in sessions]
        for sess, cached in sorted(zip(sessions, atoms, strict=True), key=lambda pair: pair[0].date):
            sess.session_id = oracle.session_alias(sess.session_id)
            history[sess.session_id] = [turn.content for turn in sess.turns]
            if typed:
                capture_typed_inputs(memory, sess, cached, refs)
            else:
                memory.capture_source_session(sess)
        if args.mode == "paired":
            refs = read_facts(args.frozen, row["question_id"], memory)
        if typed:
            arms = [("baseline", True), ("typed", True)]
        elif args.mode == "full":
            arms = [(None, True)]
        else:
            arms = [(None, False), (None, True)]
        if (typed or args.mode == "paired") and hashlib.sha256(row["question_id"].encode()).digest()[-1] % 2:
            arms.reverse()
        records = {}
        for name, allow in arms:
            if typed:
                memory.typed_memory = name == "typed"
            record = score_arm(memory, row, refs, history, args, allow, name)
            if allow and args.prefix_by_id is not None:
                expected = args.prefix_by_id[row["question_id"]]
                initial = next((c["evidence_line_sha256"] for c in record["calls"] if c["task"] == "generate"), [])
                if initial[:len(expected)] != expected:
                    raise ValueError("The initial packet did not preserve the independent anchor prefix")
                record["matching_anchor_prefix"] = len(expected)
            if record["retrieval"].get("mode") == "bm25_fallback" and args.embed != "none":
                raise RuntimeError("The requested embedding model fell back to lexical retrieval")
            if not structural:
                verdict, usage = oracle.grade_with_usage(row, record["hypothesis"], args)
                record.update(local_judge=verdict, judge_usage=usage,
                              direct_pass=(verdict == "yes" and record["output_kind"] != "evidence_only"),
                              legacy_direct_pass=(verdict == "yes" and record["degraded_to"] != "evidence"))
            records[record["arm"]] = record
        if args.embedding_source == "frozen":
            if memory.embedder is None or sum(memory.embedder.misses.values()):
                raise ValueError("Dense arm missing benchmark vector")
            dense_trace = {"hits": memory.embedder.hits, "misses": memory.embedder.misses}
        elif args.embedding_source == "live":
            dense_trace = {"source": "live", "model": memory.embedder.name}
        else:
            dense_trace = {}
        return {"question_id": row["question_id"], "question_type": row["question_type"],
                "is_abs": row["question_id"].endswith("_abs"), "question": row["question"],
                "gold_answer": row["answer"], "sessions": len(history),
                "source_turns": sum(len(s) for s in history.values()),
                "source_chars": sum(len(t) for s in history.values() for t in s),
                "facts": len(memory.store.all_cards()), "dense_cache": dense_trace, "arms": records,
                **({"frozen_atom_snapshot": frozen is not None} if typed else {})}
    finally:
        memory.close()


def summarize(records):
    result = {}
    groups = {"all": records, "answerable": [r for r in records if not r["is_abs"]],
              "abstention": [r for r in records if r["is_abs"]]}
    for kind in sorted({r["question_type"] for r in records}):
        groups[kind] = [r for r in records if r["question_type"] == kind]
    for group, rows in groups.items():
        result[group] = {}
        if not rows:
            continue
        for name in rows[0]["arms"]:
            sides = [r["arms"][name] for r in rows]
            keys = ("abstain", "final_cards", "final_excerpts", "cited_excerpts", "gold_turns",
                    "search8_gold", "final_gold", "cited_gold", "evidence_estimated_tokens")
            totals = {k: sum(x[k] for x in sides) for k in keys}
            if "exposed_fraction" in sides[0]:
                totals["archive_fraction"] = {"median": statistics.median(x["exposed_fraction"] for x in sides),
                                            "max": max(x["exposed_fraction"] for x in sides)}
            if "search_ms" in sides[0]:
                latencies = sorted(x["search_ms"] for x in sides)
                totals["search_latency_ms"] = {"median": statistics.median(latencies),
                                               "p95": latencies[(95 * len(latencies) - 1) // 100],
                                               "max": latencies[-1]}
            reads = [e for x in sides for e in x["calls"] if e["task"] == "generate"]
            totals.update(n=len(sides), with_claims=sum(bool(x["claim_count"]) for x in sides),
                          prompts=len(reads), generation_prompt_tokens=sum(e.get("prompt_tokens", 0) for e in reads),
                          max_prompt_tokens=max([e.get("prompt_tokens", 0) for e in reads] or [0]),
                          degraded_to_evidence=sum(x["degraded_to"] == "evidence" for x in sides))
            if "direct_pass" in sides[0]:
                totals["direct_pass"] = sum(x["direct_pass"] for x in sides)
                totals["output_kinds"] = dict(Counter(x.get("output_kind", output_kind(x)) for x in sides))
                totals["legacy_direct_pass"] = sum(x.get("legacy_direct_pass", x["direct_pass"]) for x in sides)
                totals["invalid_judgements"] = sum(x["local_judge"] == "invalid" for x in sides)
                stages = {task: [event for row in sides for event in row["calls"] if event["task"] == task]
                          for task in ("generate", "verify")}
                stages["judge"] = [side.get("judge_usage", {}) for side in sides]
                totals["usage_by_stage"] = {
                    task: {"calls": len(events), "missing_usage": sum("prompt_tokens" not in e for e in events),
                           **{key: sum(e.get(key, 0) for e in events) for key in ("prompt_tokens", "completion_tokens")}}
                    for task, events in stages.items()}
                events = [e for side in sides for e in side["calls"]]
                by_stage = {stage: [e for e in events if e.get("reader_stage", e["task"]) == stage]
                            for stage in sorted({e.get("reader_stage", e["task"]) for e in events})}
                totals["reader_stages"] = {stage: {"calls": len(items),
                      "elapsed_ms": sum(e.get("elapsed_ms", 0) for e in items),
                      **{k: sum(e.get(k, 0) for e in items) for k in ("prompt_tokens", "completion_tokens")}}
                      for stage, items in by_stage.items()}
                totals["call_errors"] = dict(Counter(e["error_type"] for e in events if "error_type" in e))
                totals["llm_statuses"] = dict(Counter(x["llm_status"] for x in sides))
                totals["verification_initial"] = dict(Counter(x.get("reader_verification", {}).get("initial", "unreported") for x in sides))
                totals["verification_revision"] = dict(Counter(x.get("reader_verification", {}).get("revision", "unreported") for x in sides))
            result[group][name] = totals
        if "facts_only" in rows[0]["arms"] and "direct_pass" in rows[0]["arms"]["facts_only"]:
            flips = Counter((r["arms"]["facts_only"]["direct_pass"],
                             r["arms"]["with_excerpts"]["direct_pass"]) for r in rows)
            gains, losses = flips[False, True], flips[True, False]
            result[group]["paired"] = {"gains": gains, "losses": losses,
                                       "mcnemar_exact_p": mcnemar_exact_p(gains, losses)}
        if "typed" in rows[0]["arms"]:
            result[group]["paired"] = summarize_typed_pairs(rows)
    return result


def summarize_typed_pairs(rows):
    pairs = [(r["arms"]["baseline"], r["arms"]["typed"]) for r in rows]
    report = {"frozen_atom_snapshots": sum(r["frozen_atom_snapshot"] for r in rows),
              "with_facts": sum(r["facts"] > 0 for r in rows),
              "different_final_evidence": sum(a["evidence"] != b["evidence"] for a, b in pairs)}
    for metric in ("search8_gold", "final_gold"):
        gains = sum(b[metric] > a[metric] for a, b in pairs)
        losses = sum(b[metric] < a[metric] for a, b in pairs)
        report[metric] = {"gains": gains, "losses": losses,
                          "delta_turns": sum(b[metric] - a[metric] for a, b in pairs),
                          "baseline_all_gold": sum(a["gold_turns"] > 0 and a[metric] == a["gold_turns"] for a, _ in pairs),
                          "typed_all_gold": sum(b["gold_turns"] > 0 and b[metric] == b["gold_turns"] for _, b in pairs)}
    if "direct_pass" in pairs[0][0]:
        gains = sum(b["direct_pass"] and not a["direct_pass"] for a, b in pairs)
        losses = sum(a["direct_pass"] and not b["direct_pass"] for a, b in pairs)
        report["direct_pass"] = {"gains": gains, "losses": losses,
                                 "mcnemar_exact_p": mcnemar_exact_p(gains, losses),
                                 "identical_answers": sum(a["hypothesis"] == b["hypothesis"] for a, b in pairs)}
    return report


def configure_embedding(parser, args):
    if args.embed_api_key_env and not os.environ.get(args.embed_api_key_env):
        parser.error("--embed-api-key-env names an empty or missing variable")
    if args.embed == "none":
        args.embedding_source = "none"
    if args.embedding_source != "live" and (args.embed_url or args.embed_model or args.embed_api_key_env):
        parser.error("Embedding service options require --embedding-source live and a dense --embed tier")
    if args.embed == "openai" and (args.embedding_source != "live" or not args.embed_url or not args.embed_model):
        parser.error("--embed openai needs --embedding-source live, --embed-url and --embed-model")
    if args.embed == "bge" and args.embedding_source != "frozen":
        parser.error("The BGE benchmark tier uses a precomputed public vector database")
    if args.embed_url:
        endpoint = urlsplit(args.embed_url)
        if endpoint.scheme not in ("http", "https") or not endpoint.hostname:
            parser.error("--embed-url must be an HTTP(S) embedding service")
    if args.embed_api_key_env and args.embed in ("qwen4b", "qwen8b"):
        parser.error("For an authenticated Qwen service, use --embed openai with its URL and model")
    args.embedding_choice = EmbedChoice(
        tier="small" if args.embed == "bge" else args.embed, url=args.embed_url, model=args.embed_model,
        api_key="ENV:" + args.embed_api_key_env if args.embed_api_key_env else None,
        cache_path=str(args.out / "live-embedding-cache.sqlite3") if args.embedding_source == "live" else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("paired", "structure", "full", "typed-structure", "typed-full"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data/longmemeval/longmemeval_oracle.json")
    parser.add_argument("--frozen", type=Path, default=ROOT / "runs/product-oracle-derived-20261124-end-to-end")
    parser.add_argument("--embed", default="none", choices=("none", "qwen4b", "qwen8b", "zhipu", "openai", "bge"))
    parser.add_argument("--embedding-source", choices=("frozen", "live"), default="frozen",
                        help="Reuse the public benchmark vectors or call the product's configured embedding service.")
    parser.add_argument("--embed-url", help="Embedding base URL for live mode")
    parser.add_argument("--embed-model", help="Model identifier sent to the live embedding service")
    parser.add_argument("--embed-api-key-env", help="Environment variable holding the live embedding credential")
    parser.add_argument("--vectors", type=Path, default=ROOT / "runs/oracle-embedding-20261124")
    parser.add_argument("--url", default="http://127.0.0.1:18431/v1")
    parser.add_argument("--api-key-env")
    parser.add_argument("--model", default="qwen3-4b-instruct-2507")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--evidence-tokens", type=int, default=1200)
    parser.add_argument("--excerpt-limit", type=int, default=6, choices=range(1, 17))
    parser.add_argument("--excerpt-ranking", choices=("passage", "dialogue", "dialogue_fused"), default="passage")
    parser.add_argument("--verification-strategy", choices=("legacy", "claims"), default="legacy",
                        help="Use whole-answer validation or claim-specific validation and bounded revision")
    parser.add_argument("--trace-drafts", action="store_true",
                        help="Save draft answers and verifier text in local per-question evaluation records.")
    parser.add_argument("--audit-prefix", type=Path, help="After answering, compare with this independent JSONL of anchor evidence")
    parser.add_argument("--typed-sample", type=int, default=60,
                        help="Size of the fixed stratified sample in typed-full mode")
    parser.add_argument("--typed-atom-cache", type=Path, default=ORACLE_ATOM_CACHE,
                        help="Question-independent atom snapshots for the typed comparison")
    args = parser.parse_args()
    oracle.use_endpoint(parser, args)
    configure_embedding(parser, args)
    data_rows = load_questions(args.data)
    structural = args.mode in {"structure", "typed-structure"}
    if args.mode in TYPED_MODES and "typed_memory" not in inspect.signature(InteractiveMemory).parameters:
        parser.error("This product version does not implement typed memory retrieval")
    if args.mode == "typed-full" and not 0 < args.typed_sample <= len(data_rows):
        parser.error("--typed-sample must be between 1 and the size of the dataset")
    rows = (typed_sample(data_rows, args.typed_sample) if args.mode == "typed-full" else
            oracle.sample(data_rows, full=args.mode != "paired"))
    args.prefix_by_id = None
    if args.audit_prefix:
        anchors = [json.loads(line) for line in args.audit_prefix.read_text(encoding="utf-8").splitlines()]
        args.prefix_by_id = {r["question_id"]: [hashlib.sha256(line.encode()).hexdigest()
                             for line in r["evidence"].splitlines()] for r in anchors}
    if args.mode == "paired":
        audit = json.loads((args.frozen / "audit.json").read_text(encoding="utf-8"))
        if any(audit["summary"][k] for k in ("production_guard_hits", "whole_turn_copy_cards", "long_passage_copy_cards")):
            raise ValueError("Unapproved fact snapshot")
        expected = {r["question_id"]: r["snapshot_sha256"] for r in audit["records"]}
        if any(hashlib.sha256((args.frozen / (r["question_id"] + ".cards.json")).read_bytes()).hexdigest()
               != expected.get(r["question_id"]) for r in rows):
            raise ValueError("Wrong frozen facts")
    manifest = {"mode": args.mode, "model": "mock" if structural else args.model,
                "embedding": args.embed, "evidence_tokens": args.evidence_tokens, "workers": args.workers,
                "embedding_source": args.embedding_source, "embedding_model": args.embed_model,
                "embedding_endpoint_fingerprint": hashlib.sha256(args.embed_url.encode()).hexdigest() if args.embed_url else None,
                "dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
                "code_sha256": oracle.source_hash(ROOT),
                "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "trace_drafts": args.trace_drafts,
                "anchor_prefix_sha256": hashlib.sha256(args.audit_prefix.read_bytes()).hexdigest() if args.audit_prefix else None,
                "verification_strategy": args.verification_strategy,
                "settings": {"session_filter": "as_of_question_date", "avoid_full_source_sessions": True, "search_k": 8,
                             "max_excerpts": args.excerpt_limit, "excerpt_ranking": args.excerpt_ranking,
                             "max_excerpt_chars": 480,
                             "read_sampling_temperature": 0, "grade_sampling_temperature": 0,
                             "llm_timeout_s": 60, "operation_timeout_s": 180,
                             "grader": "same model, official prompt, unofficial verdict"},
                "question_ids": [r["question_id"] for r in rows]}
    if args.mode in TYPED_MODES:
        args.atoms_by_question, cache_sha = frozen_atoms(data_rows, args.typed_atom_cache)
        manifest["paired_typed_memory"] = {
            "arms": {"baseline": False, "typed": True}, "same_source_store": True,
            "arm_order": "parity of SHA-256 of question ID", "conversation_id": None,
            "sample_seed": TYPED_SEED if args.mode == "typed-full" else None,
            "atom_cache_sha256": cache_sha,
            "atom_snapshots_with_unique_history": len(args.atoms_by_question),
            "atom_cache_resolution": "legacy key unique in the full input dataset and quote re-grounded to the current source",
        }
    if args.embedding_source == "frozen":
        vectors_path = args.vectors if args.vectors.is_file() else args.vectors / (
            "bge-cache.sqlite3" if args.embed == "bge" else args.embed + ".sqlite3")
        with vectors_path.open("rb") as vector_file:
            digest = hashlib.sha256()
            for block in iter(lambda: vector_file.read(1024 * 1024), b""):
                digest.update(block)
            manifest["vector_cache_sha256"] = digest.hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    config = args.out / "manifest.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Run configuration changed. Use a new result directory.")
    oracle.write_json(config, manifest)
    progress = args.out / "records.jsonl"
    prior = [json.loads(s) for s in progress.read_text(encoding="utf-8").splitlines()] if progress.exists() else []
    done = {r["question_id"] for r in prior}
    pending = [q for q in rows if q["question_id"] not in done]
    context = nullcontext()
    if args.embedding_source == "frozen":
        from scripts.oracle_frozen_embeddings import FrozenPublicEmbedder
        context = patch("systems.interactive.resolve_embedder",
                        side_effect=lambda _: FrozenPublicEmbedder(args.embed, args.vectors))
    started = time.monotonic()
    with context, progress.open("a", encoding="utf-8") as output, ThreadPoolExecutor(args.workers) as pool:
        for item in pool.map(lambda q: run_case(q, args), pending):
            output.write(json.dumps(item, ensure_ascii=False) + "\n")
            output.flush()
            prior.append(item)
            if len(prior) % 10 == 0 or len(prior) == len(rows):
                print(f"{len(prior)}/{len(rows)} in {time.monotonic() - started:.1f}s", flush=True)
    if {r["question_id"] for r in prior} != set(manifest["question_ids"]) or len(prior) != len(rows):
        raise ValueError("Incomplete result set")
    oracle.write_json(args.out / "summary.json", {"counts": summarize(prior), "elapsed_s": time.monotonic() - started})
    if not structural:
        for arm in prior[0]["arms"]:
            with (args.out / (arm + ".hypotheses.jsonl")).open("w", encoding="utf-8") as f:
                for row in prior:
                    f.write(json.dumps({"question_id": row["question_id"], "hypothesis": row["arms"][arm]["hypothesis"]},
                                       ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
