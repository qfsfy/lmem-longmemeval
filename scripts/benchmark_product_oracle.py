"""Local LongMemEval diagnostic. Separate ingestion, retrieval and answer grading.

Run ingest, then answer against the same directory. An older checkout can run
replay against the exact same derived cards to isolate changes on the read side.
The reader only receives derived cards. The default inference service runs on loopback.
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, fields
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
SEED = "20261124"
MULTI = {"multi-session", "temporal-reasoning"}


def sample(rows, full=False):
    groups = defaultdict(list)
    for row in rows:
        groups[row["question_type"], row["question_id"].endswith("_abs")].append(row)
    selected = []
    for (kind, abstention), group in sorted(groups.items()):
        group.sort(key=lambda q: hashlib.sha256((SEED + "/" + q["question_id"]).encode()).hexdigest())
        count = 2 if kind in MULTI and not abstention else 1
        selected.extend(group if full else group[:count])
    return selected


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def source_hash(root):
    digest = hashlib.sha256()
    for folder in ("systems", "src/lmem"):
        for path in sorted((root / folder).rglob("*.py")):
            digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def check_benchmark_routes(parser, args):
    # This driver can load older checkouts. Validate before importing their code.
    coding = "https://open.bigmodel.cn/api/coding/paas/v4"

    def uses(name, reserved):
        if not name:
            return False
        value = os.getenv(name, "").strip()
        return name.strip().upper() == reserved or bool(value and value == os.getenv(reserved, "").strip())

    for name, url in ((args.api_key_env, args.url),
                      (args.judge_api_key_env, args.judge_url or args.url)):
        if uses(name, "ZHIPU_EMBED_KEY"):
            parser.error("ZHIPU_EMBED_KEY is reserved for embeddings")
        if uses(name, "ZAI_CODING_KEY") and url.rstrip("/") != coding:
            parser.error("ZAI_CODING_KEY requires the Coding Plan endpoint")
    if uses(args.embed_api_key_env, "ZAI_CODING_KEY"):
        parser.error("ZAI_CODING_KEY cannot be used for embeddings")


def use_endpoint(parser, args):
    endpoint = urlsplit(args.url)
    if endpoint.scheme not in ("http", "https") or not endpoint.hostname:
        parser.error("--url must be an HTTP(S) OpenAI-compatible base URL")
    args.api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.api_key_env and not args.api_key:
        parser.error(f"--api-key-env names an empty or missing variable: {args.api_key_env}")
    try:
        loopback = ipaddress.ip_address(endpoint.hostname).is_loopback
    except ValueError:
        loopback = endpoint.hostname == "localhost"
    if loopback:
        for key in ("NO_PROXY", "no_proxy"):
            current = os.environ.get(key, "")
            if endpoint.hostname not in (item.strip() for item in current.split(",")):
                os.environ[key] = ",".join(filter(None, (current, endpoint.hostname)))


def session_alias(original):
    # Neutralize dataset naming conventions such as answer_* before ingestion.
    return "s_" + hashlib.sha256(str(original).encode()).hexdigest()[:20]


def gold_turns(row):
    return {(session_alias(sid), i)
            for sid, turns in zip(row["haystack_session_ids"], row["haystack_sessions"])
            for i, turn in enumerate(turns) if turn.get("has_answer")}


def reader_row(row):
    fields = ("question_id", "question_type", "question_date", "question", "answer")
    return {**{k: row[k] for k in fields}, "labeled_turns": gold_turns(row)}


def audit_text_reuse(row, cards):
    # Grader-side check only. Eight words catches a copied full English turn;
    # the 32-word window separately catches passages inside longer turns.
    def words(value):
        return re.findall(r"\w+", value.casefold())

    turns = [words(t["content"]) for session in row["haystack_sessions"] for t in session]
    complete = {tuple(t) for t in turns if len(t) >= 8}
    windows = {tuple(t[i:i + 32]) for t in turns for i in range(len(t) - 31)}
    lengths = {len(t) for t in complete}
    full_hits, passage_hits = set(), set()
    for card in cards:
        for field in ("content", "value", "subject", "predicate", "condition"):
            seq = words(card.get(field, ""))
            if any(tuple(seq[i:i + size]) in complete for size in lengths
                   for i in range(len(seq) - size + 1)):
                full_hits.add(card["id"])
            if any(tuple(seq[i:i + 32]) in windows for i in range(len(seq) - 31)):
                passage_hits.add(card["id"])
    return {"cards": len(cards), "whole_turn_copy_cards": len(full_hits),
            "long_passage_copy_cards": len(passage_hits)}


def guard_hits(row, cards):
    from lmem.evals.longmemeval import _to_sessions
    from lmem.memory.source_copy import SourceCopyGuard

    guards = [SourceCopyGuard(session) for session in _to_sessions(row)]
    hits = 0
    for card in cards:
        atom = {**card, "object": card["value"], "_event": card.get("event")}
        hits += any(guard.matches(atom) for guard in guards)
    return hits


def grade_with_usage(row, answer, args):
    import httpx
    from systems.judge_official import grader_prompt

    prompt = grader_prompt(row["question_type"], row["question"], str(row["answer"]),
                          answer, row["question_id"].endswith("_abs"))
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    with httpx.Client(timeout=60) as client:
        response = client.post(args.url.rstrip("/") + "/chat/completions", headers=headers, json={
            "model": args.model, "temperature": 0, "max_tokens": 8,
            "messages": [{"role": "user", "content": prompt}]})
        response.raise_for_status()
        payload = response.json()
        reply = payload["choices"][0]["message"]["content"].strip()
    verdict = re.fullmatch(r"(yes|no)[.!]?", reply, re.IGNORECASE)
    return verdict.group(1).lower() if verdict else "invalid", payload.get("usage", {})


def grade(row, answer, args):
    return grade_with_usage(row, answer, args)[0]


def open_memory(args, *, path=None, derived=False):
    from lmem.runtime import FallbackConfig, ResilienceConfig
    from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice

    mode = {"derived_only": True} if derived else {}
    if args.detailed_events:
        mode["detailed_events"] = True
    if args.repair_replies:
        mode["repair_replies"] = True
    llm = (LLMChoice(protocol="mock") if args.mode == "structure" else
           LLMChoice(protocol="openai", model=args.model, base_url=args.url, api_key=args.api_key or "local"))
    return InteractiveMemory(
        llm=llm,
        embed=EmbedChoice(tier="none"), store_path=str(path) if path else ":memory:",
        fallback=FallbackConfig(enabled=False), touch_on_answer=False,
        resilience=ResilienceConfig(llm_timeout_s=args.request_timeout,
                                    operation_timeout_s=args.operation_timeout), **mode)


def audit_cards(cards):
    for card in cards:
        if (card.kind not in {"profile", "atom"} or not card.predicate or not card.value
                or ' — "' in card.content):
            raise ValueError("Source excerpts or unstructured cards cannot enter answer/replay")


def trace_model_calls(backend):
    """Observe the same backend, recording status metadata without prompts or output text."""
    events = []
    complete = backend.complete
    def traced(**kwargs):
        event = {"task": kwargs["task"], "output_budget": kwargs.get("max_tokens")
                 or kwargs["model_cfg"].max_tokens}
        events.append(event)
        try:
            response = complete(**kwargs)
        except Exception as exc:
            event["error_type"] = type(exc).__name__
            raise
        event["finish_reason"] = response.finish_reason
        event["completion_tokens"] = response.usage.get("completion_tokens", 0)
        return response
    backend.complete = traced
    return events


def ingest(row, args):
    from lmem.evals.longmemeval import _to_sessions

    qid = row["question_id"]
    db = args.out / (qid + ".sqlite3")
    snapshot = args.out / (qid + ".cards.json")
    structural = args.mode == "structure"
    if not structural and (db.exists() or snapshot.exists()):
        raise FileExistsError(f"Use a fresh run directory for ingest: {qid}")
    memory = open_memory(args, path=None if structural else db, derived=True)
    try:
        started = time.perf_counter()
        statuses = []
        events = [] if structural else trace_model_calls(memory.backend)
        for session in sorted(_to_sessions(row), key=lambda s: s.date):
            session.session_id = session_alias(session.session_id)
            previous = len(events)
            result = memory.ingest_session(session)
            if result["rule_cards_added"] or result["note_cards_added"]:
                raise ValueError("Production write published a transcript-derived fallback card")
            status = {k: result[k] for k in (
                "extract_status", "llm_status", "atoms_extracted", "atoms_accounted", "atoms_added",
                "atoms_deduped", "atoms_held_for_review", "atoms_withdrawn", "atoms_skipped_tombstone",
                "atoms_skipped_source_copy", "rule_cards_added", "note_cards_added", "degraded_to")}
            if status["atoms_accounted"] != status["atoms_extracted"]:
                raise ValueError(f"Unaccounted extracted atoms in {qid}/{session.session_id}")
            status["extraction_counts"] = {key: count for key, count in result["input"].items()
                                           if type(count) is int}
            if not structural:
                status["model_calls"] = events[previous:]
            statuses.append(status)
        cards = memory.store.all_cards()
        audit_cards(cards)
        raw_count = memory.store.conn.execute(
            "SELECT count(*) FROM source_messages WHERE length(content)>0").fetchone()[0]
        if raw_count:
            raise ValueError("Production store retained source text")
        refs = defaultdict(set)
        for cid, sid, turn in memory.store.conn.execute(
                "SELECT e.card_id,m.session_id,m.turn_index FROM memory_evidence e "
                "JOIN source_spans s ON s.source_id=e.source_id "
                "JOIN source_messages m ON m.message_id=s.message_id"):
            refs[cid].add((sid, turn))
        record = {"question_id": qid, "sessions": len(statuses),
                "turns": sum(map(len, row["haystack_sessions"])), "write_status": statuses,
                "cards": len(cards), "source_text_rows": raw_count,
                "write_s": round(time.perf_counter() - started, 3)}
        if structural:
            from lmem.memory.timebase import normalize_day
            retrieved = memory.search(row["question"], k=8)
            result = memory.answer(row["question"], as_of=normalize_day(row["question_date"]))
            known = {c.id for c in cards}
            if any(c["id"] not in known for c in [*retrieved, *result["evidence"]]):
                raise ValueError("Unexpected evidence outside the derived card store")
            marked = gold_turns(row)
            record.update(question_type=row["question_type"], is_abs=qid.endswith("_abs"),
                          gold_turns=len(marked), written_gold_turns=recall(known, refs, marked),
                          search8_gold_turns=recall([c["id"] for c in retrieved], refs, marked),
                          final_gold_turns=recall([c["id"] for c in result["evidence"]], refs, marked))
        else:
            write_json(snapshot, {"question_id": qid, "cards": [asdict(c) for c in cards],
                                  "turns": {cid: sorted(loc) for cid, loc in refs.items()}})
        return record
    finally:
        memory.close()


def recall(card_ids, refs, gold):
    found = {tuple(loc) for cid in card_ids for loc in refs.get(cid, [])}
    return len(found & gold)


def answer(row, args):
    from lmem.memory.schema import MemoryCard
    from lmem.memory.timebase import normalize_day

    qid = row["question_id"]
    snapshot = json.loads((args.out / (qid + ".cards.json")).read_text(encoding="utf-8"))
    supported = {f.name for f in fields(MemoryCard)}
    # New reader-only strength counters start at zero and did not exist on HEAD.
    cards = [MemoryCard(**{k: v for k, v in c.items() if k in supported})
             for c in snapshot["cards"]]
    audit_cards(cards)
    if args.mode == "answer":
        path = args.out / (qid + ".sqlite3")
        if not path.exists():
            raise FileNotFoundError(path)
        memory = open_memory(args, path=path, derived=True)
    else:
        # Reader-only baseline. No raw session is passed to the older product.
        memory = open_memory(args)
    try:
        if args.mode == "replay":
            for card in cards:
                memory.store.add_card(card)
            uri = (args.out / (qid + ".sqlite3")).resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as source:
                for cid, importance in source.execute("SELECT id,importance FROM atom_meta"):
                    memory.store.upsert_atom_meta(cid, importance)
        live = {c.id: c for c in memory.store.all_cards()}
        audit_cards(live.values())
        if {c.id for c in cards} != set(live):
            raise ValueError("Card IDs differ between ingestion and answer")
        text_fields = ("content", "predicate", "value", "subject", "scope", "condition")
        if any(getattr(c, f) != getattr(live[c.id], f) for c in cards for f in text_fields):
            raise ValueError("Stored card text differs from audited snapshot")
        start = time.perf_counter()
        retrieved = memory.search(row["question"], k=8)
        search_ms = round((time.perf_counter() - start) * 1000, 2)
        start = time.perf_counter()
        out = memory.answer(row["question"], as_of=normalize_day(row["question_date"]))
        answer_s = round(time.perf_counter() - start, 3)
        for item in [*retrieved, *out["evidence"]]:
            if item["id"] not in live:
                raise ValueError("Unexpected evidence outside the derived card store")
        # Retrieval/answer have now finished; grading data is used only from this point.
        gold = row["labeled_turns"]
        refs = snapshot["turns"]
        evidence_ids = [item["id"] for item in out["evidence"]]
        indices = out.get("citations", [])
        if any(not isinstance(i, int) or i < 1 or i > len(evidence_ids) for i in indices):
            raise ValueError("Answer includes a citation outside its final evidence")
        cited = [out["evidence"][i - 1] for i in indices]
        verdict = grade(row, out["answer"], args)
        return {"question_id": qid, "question_type": row["question_type"],
                "is_abs": qid.endswith("_abs"), "question": row["question"],
                "gold_answer": row["answer"], "hypothesis": out["answer"],
                "local_judge": verdict, "generated": out["generated"],
                "direct_answer_pass": verdict == "yes" and out["degraded_to"] != "evidence",
                "degraded_to": out["degraded_to"], "gate_action": out["meta"].get("gate_action", ""),
                "citation_status": out.get("citation_status"), "claim_citations": out.get("claim_citations", []),
                "cited_cards": len(cited), "cited_cards_with_locators": sum(bool(c.get("source_refs")) for c in cited),
                "final_cards_without_explicit_citation": len(set(evidence_ids)) -
                    (len({c["id"] for c in cited}) if out.get("citation_status") == "explicit" else 0),
                "cited_gold_turns": recall([c["id"] for c in cited], refs, gold), "gold_turns": len(gold),
                "written_gold_turns": recall(live, refs, gold),
                "search8_gold_turns": recall([c["id"] for c in retrieved], refs, gold),
                "final_gold_turns": recall(evidence_ids, refs, gold),
                "final_evidence_ids": evidence_ids,
                "final_cards": len(evidence_ids), "search_ms": search_ms, "answer_s": answer_s}
    finally:
        memory.close()


def summary(records):
    groups = {}
    for name, rows in (("answerable", [r for r in records if not r["is_abs"]]),
                       ("abstention", [r for r in records if r["is_abs"]])):
        groups[name] = {"n": len(rows), "local_grades": dict(Counter(r["local_judge"] for r in rows)),
                        "direct_answer_pass": sum(r["direct_answer_pass"] for r in rows),
                        "with_claim_citations": sum(bool(r.get("claim_citations")) for r in rows),
                        "final_cards_without_explicit_citation": sum(
                            r.get("final_cards_without_explicit_citation", 0) for r in rows),
                        "generated": sum(r["generated"] for r in rows),
                        "retrieval_only": sum(r["degraded_to"] == "evidence" for r in rows)}
        if name == "answerable":
            keys = ("gold_turns", "written_gold_turns", "search8_gold_turns", "final_gold_turns")
            groups[name].update({k: sum(r[k] for r in rows) for k in keys})
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("structure", "ingest", "audit", "answer", "replay",
                                         "snapshot", "snapshot-replay"),
                        help="structure runs CPU-only mock write/search/answer and never judges QA")
    parser.add_argument("--data", type=Path, default=ROOT / "data/longmemeval/longmemeval_oracle.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path, help="Separate result directory when rechecking a frozen store")
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--url", default="http://127.0.0.1:18431/v1")
    parser.add_argument("--api-key-env", help="Environment variable holding the selected endpoint's API key")
    parser.add_argument("--model", default="qwen3-4b-instruct-2507")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--request-timeout", type=float, default=60)
    parser.add_argument("--operation-timeout", type=float, default=180)
    parser.add_argument("--question-id", action="append", help="Isolated diagnostic on named IDs")
    parser.add_argument("--full", action="store_true", help="All rows instead of the fixed pilot")
    parser.add_argument("--snapshot-llm", choices=("mock", "openai"),
                        help="snapshot defaults to mock. Replay is offline unless openai is explicitly selected.")
    parser.add_argument("--snapshot-embedding", choices=("none", "hash", "openai"),
                        help="Snapshot only. hash is a deterministic offline test double, not a semantic model.")
    parser.add_argument("--embed-url")
    parser.add_argument("--embed-model")
    parser.add_argument("--embed-api-key-env")
    parser.add_argument("--judge-url", help="Use a separate judge endpoint, with its own key if required")
    parser.add_argument("--judge-model", help="Judge model for live snapshots. Defaults to the reader.")
    parser.add_argument("--judge-api-key-env")
    parser.add_argument("--snapshot-sha256", help="Trusted manifest SHA-256 to pin on snapshot-replay")
    parser.add_argument("--typed-memory", action=argparse.BooleanOptionalAction, default=None)
    writers = parser.add_mutually_exclusive_group()
    writers.add_argument("--repair-replies", action="store_true",
                         help="Enable one bounded extra call for missing structured assistant lists")
    writers.add_argument("--detailed-events", action="store_true",
                        help="Request explicit event arguments and ordered replies during extraction")
    parser.add_argument("--adaptive-retrieval", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--reader-effort", choices=("low", "medium", "high"),
                        help="Optional OpenAI-compatible reasoning_effort for first answers only")
    parser.add_argument("--evidence-tokens", type=int)
    args = parser.parse_args()
    if args.detailed_events and args.mode not in ("ingest", "structure", "snapshot"):
        parser.error("--detailed-events selects a writer. Replay uses the existing cards.")
    if args.repair_replies and args.mode not in ("ingest", "structure", "snapshot"):
        parser.error("--repair-replies selects a writer. Replay uses the existing cards.")
    check_benchmark_routes(parser, args)
    root = args.source_root.resolve()
    sys.path[:0] = [str(root / "src"), str(root), str(ROOT)]
    if args.mode in ("snapshot", "snapshot-replay"):
        from scripts.oracle_snapshot import run
        return run(args)
    use_endpoint(parser, args)
    args.out.mkdir(parents=True, exist_ok=True)
    from lmem.evals.longmemeval import load_questions
    from systems import interactive
    if not Path(interactive.__file__).resolve().is_relative_to(root):
        raise RuntimeError("The requested checkout was not loaded")
    rows = sample(load_questions(args.data), full=args.full or bool(args.question_id))
    if args.question_id:
        requested = set(args.question_id)
        rows = [row for row in rows if row["question_id"] in requested]
        if len(rows) != len(requested):
            raise ValueError("Question ID not found in dataset")
    if args.mode == "audit":
        data = []
        for row in rows:
            raw = (args.out / (row["question_id"] + ".cards.json")).read_bytes()
            cards = json.loads(raw)["cards"]
            data.append({"question_id": row["question_id"], "snapshot_sha256": hashlib.sha256(raw).hexdigest(),
                         **audit_text_reuse(row, cards), "production_guard_hits": guard_hits(row, cards)})
        checks = ("whole_turn_copy_cards", "long_passage_copy_cards", "production_guard_hits")
        totals = {k: sum(r[k] for r in data) for k in ("cards", *checks)}
        write_json(args.out / "audit.json", {"summary": totals, "source_sha256": source_hash(root), "records": data})
        if any(totals[k] for k in checks):
            raise ValueError("Derived text copy detected. Inspect audit.json before running QA.")
        return
    if args.mode in ("answer", "replay"):
        copy_audit = json.loads((args.out / "audit.json").read_text(encoding="utf-8"))
        if ({r["question_id"] for r in copy_audit["records"]} != {r["question_id"] for r in rows}
                or any(copy_audit["summary"][k] for k in (
                    "whole_turn_copy_cards", "long_passage_copy_cards", "production_guard_hits"))):
            raise ValueError("The text-reuse audit did not pass on this evaluation split")
        for record in copy_audit["records"]:
            raw = (args.out / (record["question_id"] + ".cards.json")).read_bytes()
            if hashlib.sha256(raw).hexdigest() != record["snapshot_sha256"]:
                raise ValueError("Snapshot changed since the text-reuse audit")
        rows = [reader_row(row) for row in rows]
    inputs = {"data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
              "source_sha256": source_hash(root), "sample_seed": SEED,
              "question_ids": [r["question_id"] for r in rows],
              "local_model": "mock" if args.mode == "structure" else args.model,
              "request_timeout_s": args.request_timeout, "operation_timeout_s": args.operation_timeout,
              "embedding": "none", "workers": args.workers, "mode": args.mode,
              "detailed_events": args.detailed_events, "repair_replies": args.repair_replies}
    result_dir = args.results or args.out
    result_dir.mkdir(parents=True, exist_ok=True)
    manifest = result_dir / (args.mode + ".json")
    if manifest.exists():
        raise FileExistsError(f"Result already exists: {manifest}")
    run = ingest if args.mode in ("structure", "ingest") else answer
    def process(row):
        result = run(row, args)
        if args.mode != "structure":
            print(row["question_id"], result.get("cards", result.get("local_judge")), flush=True)
        return result
    wall_clock = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(process, rows))
    inputs["wall_seconds"] = round(time.perf_counter() - wall_clock, 3)
    if args.mode == "structure":
        answerable = [r for r in records if not r["is_abs"]]
        aggregates = {"structure_checks_passed": len(records), "sources_with_text": sum(
                      r["source_text_rows"] for r in records), "questions_with_cards": sum(
                      bool(r["cards"]) for r in records), "no_qa_grade": True}
        for key in ("sessions", "turns", "cards"):
            aggregates[key] = sum(r[key] for r in records)
        for key in ("gold_turns", "written_gold_turns", "search8_gold_turns", "final_gold_turns"):
            aggregates[key] = sum(r[key] for r in answerable)
    else:
        aggregates = {} if args.mode == "ingest" else summary(records)
    write_json(manifest, {"manifest": inputs, "summary": aggregates, "records": records})
    if args.mode in ("answer", "replay"):
        submission = result_dir / (args.mode + ".hypotheses.jsonl")
        with submission.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps({k: record[k] for k in ("question_id", "hypothesis")},
                                   ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
