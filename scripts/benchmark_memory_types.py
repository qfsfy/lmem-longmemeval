"""Offline paired retrieval test. Each Oracle history is written once to an in-memory store."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from lmem.evals.longmemeval import _to_sessions, load_questions
from lmem.memory.memory_types import rank_memory_types
from lmem.memory.schema import UPDATE_PREDICATES, canonical_predicate
from lmem.memory.strength import DecayConfig
from lmem.memory.timebase import normalize_day
from lmem.runtime import FallbackConfig, ResilienceConfig
from scripts.benchmark_product_oracle import gold_turns, session_alias
from systems import interactive


# Freeze the previous algorithm here so the product needs just one implementation.
_PAST = re.compile(
    r"\b(?:what (?:did|happened)|where (?:did|was|were)|who did|how did|when did|"
    r"which .{1,45} did|did (?:i|we|you)|you (?:recommended|suggested|told me|mentioned))\b"
    r"|发生了什么|(?:哪次|那次|上次|当时|之前).{0,12}(?:做|去了|说|推荐|建议|提到)", re.I)
_STATES = set(UPDATE_PREDICATES) | {"name", "birthday", "birth_date", "likes"}


def _legacy_type(card):
    if card.kind == "source_excerpt":
        return "working" if card.working else "episodic"
    if card.kind in {"event", "summary"} or card.assertion_type in {"plan", "assistant_statement"}:
        return "episodic"
    if card.kind == "profile":
        return "semantic"
    if card.event_time and canonical_predicate(card.predicate) not in _STATES:
        return "episodic"
    if card.predicate and card.value and card.assertion_type in {"fact", "opinion", "negated", "conditional"}:
        return "semantic"
    return "unclassified"


def _legacy_rank(cards, question, info):
    preferred = None
    if info["qtype"] in {"knowledge_update", "single_session_preference"}:
        preferred = "semantic"
    elif (info["qtype"] in {"temporal_reasoning", "multi_session"} or info["include_past"]
          or info["include_future"] or _PAST.search(question)):
        preferred = "episodic"

    def priority(entry):
        rank, card = entry
        kind = _legacy_type(card)
        return (0, rank) if kind == "working" else (1, (rank + 4) * (.72 if kind == preferred else 1))

    return [card for _, card in sorted(enumerate(cards), key=priority)]


def _covered(items, references, gold):
    locations = set()
    for item in items:
        if item["kind"] == "source_excerpt":
            locations.add((item["session_id"], item["turn_start"]))
        else:
            locations.update(references[item["id"]])
    return len(gold & locations)


def compare(rows, *, source_excerpts=False, evidence_tokens=2400):
    """Only score source positions. Gold annotations never enter memory or the queries."""
    arms = {"off": None, "legacy": _legacy_rank, "local": rank_memory_types}
    counts = {name: Counter() for name in arms}
    total = Counter()
    for row in rows:
        with interactive.InteractiveMemory(
            store_path=":memory:", llm=interactive.LLMChoice("mock"), embed=interactive.EmbedChoice("none"),
            fallback=FallbackConfig(), resilience=ResilienceConfig(), decay_cfg=DecayConfig(),
            verify=False, touch_on_answer=False, source_excerpts=source_excerpts,
            excerpt_ranking="dialogue", excerpt_limit=12, evidence_tokens=evidence_tokens,
        ) as memory:
            for session in sorted(_to_sessions(row), key=lambda s: s.date):
                session.session_id = session_alias(session.session_id)
                memory.ingest_session(session)
            day = normalize_day(row["question_date"])
            references = {}
            for card in memory.store.all_cards():
                refs = memory.sources.reference_locations(card.id, known_at=day)
                references[card.id] = {(ref["session_id"], ref["turn_index"]) for ref in refs}
            gold = gold_turns(row)
            represented = gold & set().union(*references.values())
            total.update(questions=1, gold_turns=len(gold), cards=len(references),
                         card_gold_available=len(represented), questions_with_card_gold=int(bool(represented)))
            original = {}
            for name, rank in arms.items():
                memory.typed_memory = rank is not None
                with patch.object(interactive, "rank_memory_types", rank or rank_memory_types):
                    search = memory.search(row["question"], k=8, as_of=day)
                    result = memory.answer(row["question"], as_of=day)
                assert result["meta"].get("evidence_estimated_tokens", 0) <= evidence_tokens
                for field, items in (("search", search), ("evidence", result["evidence"])):
                    if not source_excerpts and any(e["kind"] == "source_excerpt" for e in items):
                        raise RuntimeError("Unexpected source excerpt")
                    ids = tuple(item["id"] for item in items)
                    first = bool(_covered(items[:1], references, gold))
                    baseline, baseline_first = original.setdefault(field, (ids, first))
                    counts[name][field + "_changed"] += ids != baseline
                    counts[name][field + "_set_changed"] += set(ids) != set(baseline)
                    counts[name][field + "_first_hits"] += first
                    counts[name][field + "_first_gained"] += first and not baseline_first
                    counts[name][field + "_first_lost"] += baseline_first and not first
                    counts[name][field + "_gold"] += _covered(items, references, gold)
    return {"source_excerpts": source_excerpts, "evidence_tokens": evidence_tokens,
            "reader": "mock", "embedding": "none", **total, "arms": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/longmemeval/longmemeval_oracle.json")
    parser.add_argument("--source-excerpts", action="store_true", help="Include bounded archive quotations in all arms.")
    parser.add_argument("--limit", type=int, help="Run a prefix of the dataset for a smoke test.")
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 17))
    args = parser.parse_args()
    rows = load_questions(args.data)[:args.limit]
    if not rows:
        parser.error("No input questions.")
    measure = partial(compare, source_excerpts=args.source_excerpts)
    if args.workers == 1:
        report = measure(rows)
    else:
        workers = min(args.workers, len(rows))
        with ProcessPoolExecutor(workers) as pool:
            parts = pool.map(measure, (rows[i::workers] for i in range(workers)))
            report = next(parts)
            for part in parts:
                for key in ("questions", "gold_turns", "cards", "card_gold_available", "questions_with_card_gold"):
                    report[key] += part[key]
                for name, stats in part["arms"].items():
                    report["arms"][name].update(stats)
    report["sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
