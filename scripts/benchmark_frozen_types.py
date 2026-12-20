"""Rank the same frozen Oracle evidence, optionally reading a fixed subset on loopback."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from lmem.memory.memory_types import rank_memory_types
from lmem.memory.timebase import normalize_day
from scripts.benchmark_memory_types import _legacy_rank
from scripts.benchmark_product_oracle import gold_turns, write_json
from scripts.frozen_oracle import load_packets, shared_sessions
from systems import interactive
from systems.prompts import build_prompt
from systems.query import analyze_query_rules
from systems.three_arm import mcnemar_exact_p

SEED = "lmem-typed-v2/"
ARMS = {"off": None, "legacy": _legacy_rank, "typed": rank_memory_types}


def _hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _split(packets):
    ordered = sorted(packets, key=lambda p: _hash(SEED + p[0]["question_id"]))
    return ordered[:len(ordered) // 5], ordered[len(ordered) // 5:]


def sample60(holdout):
    """IDs, type and abstention status are used for sampling only."""
    counts = Counter()
    for packet in holdout:
        row = packet[0]
        abstain = row["question_id"].endswith("_abs")
        key = row["question_type"], abstain
        if counts[key] < (3 if abstain else 8):
            counts[key] += 1
            yield packet


def session_audit(dev, holdout, details):
    """Recount existing first hits after excluding entire shared-history components."""
    rows = [p[0] for p in (*dev, *holdout)]
    clusters = {row["question_id"]: group for row, group in zip(rows, shared_sessions(rows), strict=True)}
    scores = {item["id"]: item for item in details}
    development = {p[0]["question_id"] for p in dev}
    pilot = {p[0]["question_id"] for p in sample60(holdout)}
    candidates = {p[0]["question_id"] for p in holdout}

    def counts(sample, seen):
        blocked = {clusters[q] for q in seen}
        retained = {q for q in sample if clusters[q] not in blocked}
        return dict(excluded_questions=len(sample) - len(retained),
                    excluded_clusters=len({clusters[q] for q in sample} & blocked),
                    retained_questions=len(retained),
                    retained_clusters=len({clusters[q] for q in retained}),
                    first_hits={name: sum(scores[q][name]["first"] == 1 for q in retained)
                                for name in ARMS})

    return dict(holdout=counts(candidates, development),
                remaining=counts(candidates - pilot, development | pilot))


def _paired(pairs):
    pairs = list(pairs)
    gains = sum(b and not a for a, b in pairs)
    losses = sum(a and not b for a, b in pairs)
    return dict(gains=gains, losses=losses, p=mcnemar_exact_p(gains, losses))


def rankings(row, cards):
    question = row["question"]
    info = analyze_query_rules(question)
    return {name: rank(cards, question, info) if rank else cards for name, rank in ARMS.items()}


def _measure(cards, gold):
    locations = [(c.session_id, c.turn_start) for c in cards]
    first = next((i for i, loc in enumerate(locations, 1) if loc in gold), None)
    return dict(first=first, top3=len(gold.intersection(locations[:3])),
                top8=len(gold.intersection(locations[:8])), covered=len(gold.intersection(locations)))


def _reindex(row, cards):
    """Rebuild from just the projected facts. Discard the historical retrieval order."""
    from lmem.memory.strength import DecayConfig
    from lmem.runtime import FallbackConfig, ResilienceConfig

    results = {"search": {}, "answer_evidence": {}}
    day = normalize_day(row["question_date"])
    with interactive.InteractiveMemory(
        store_path=":memory:", capacity=400, evidence_tokens=6000, touch_on_answer=False,
        source_excerpts=False, verify=False, llm=interactive.LLMChoice("mock"), embed=interactive.EmbedChoice("none"),
        decay_cfg=DecayConfig(), resilience=ResilienceConfig(), fallback=FallbackConfig(enabled=False),
    ) as memory:
        # The source order, not the old retrieval rank, should break lexical ties.
        for card in sorted(cards, key=lambda c: (c.observed_at, c.session_id, c.turn_start, c.id)):
            if memory.store.add_card(replace(card)) != "inserted":
                raise ValueError("Could not restore the complete projected packet")
        stored = {c.id: c for c in memory.store.all_cards()}
        for name, rank in ARMS.items():
            memory.typed_memory = rank is not None
            with patch.object(interactive, "rank_memory_types", rank or rank_memory_types):
                search = memory.search(row["question"], k=8, as_of=day)
                answer = memory.answer(row["question"], as_of=day)
            if answer["meta"].get("evidence_estimated_tokens", 0) > 6000:
                raise ValueError("Evidence budget exceeded")
            results["search"][name] = [stored[x["id"]] for x in search]
            results["answer_evidence"][name] = [stored[x["id"]] for x in answer["evidence"]]
    return results


def retrieval(packets, column, details, orders=None):
    counts = {name: Counter() for name in ARMS}
    rows = []
    for i, packet in enumerate(packets):
        row, cards = packet[0], packet[column]
        gold = gold_turns(row)
        item = {"id": row["question_id"], "cards": len(cards), "gold": len(gold)}
        groups = orders[i] if orders is not None else rankings(row, cards)
        for name, ranked in groups.items():
            item[name] = score = _measure(ranked, gold)
            first = score["first"]
            counts[name].update(first_hits=int(first == 1), top3=score["top3"], top8=score["top8"],
                                available=score["covered"], changed=int(ranked != groups["off"]),
                                reciprocal_rank=1 / first if first else 0)
        rows.append(item)
    details.extend(rows)
    for stats in counts.values():
        stats["mrr"] = round(stats.pop("reciprocal_rank") / len(rows), 6)
    return dict(questions=len(rows), cards=sum(r["cards"] for r in rows),
                nonempty=sum(bool(r["cards"]) for r in rows), gold_turns=sum(r["gold"] for r in rows),
                arms=counts, paired_first={ref: _paired((r[ref]["first"] == 1, r["typed"]["first"] == 1)
                                                       for r in rows) for ref in ("off", "legacy")})


def read_sample(packets, out, *, remaining=False, ranking_only=False):
    """Share identical prompts and judgments. Never send archived text to the reader."""
    from scripts.oracle_local_reader import LocalReader, MODEL, MAX_TOKENS

    sample = list(sample60(packets))
    if len(sample) != 60:
        raise ValueError("Expected 8 per answerable group and 3 per abstention group")
    if remaining:
        seen = {p[0]["question_id"] for p in sample}
        sample = [p for p in packets if p[0]["question_id"] not in seen]
    records = []
    with LocalReader() as reader:
        for row, _, cards in sample:
            qid = row["question_id"]
            info = analyze_query_rules(row["question"])
            prompts, answers, arms = {}, {}, {}
            orders = rankings(row, cards)
            # Deterministic interleaving so no ranking is always read first.
            for name in sorted(orders, key=lambda n: _hash(qid + "/" + n)):
                ranked = orders[name]
                typed = name == "typed" and not ranking_only
                key = _hash(build_prompt(ranked, row["question"], normalize_day(row["question_date"]),
                                         info["qtype"], typed_memory=typed))
                if key not in prompts:
                    prompts[key] = reader.read(row, ranked, info, typed_memory=typed)
                result = prompts[key]
                answer = result["answer"]
                if answer not in answers:
                    answers[answer] = reader.grade(row, answer)
                arms[name] = dict(**result, verdict=answers[answer], prompt_sha256=key)
            records.append(dict(id=qid, abstention=qid.endswith("_abs"), arms=arms,
                                reads=len(prompts), grades=len(answers)))
            write_json(out / "answers.json", records)
            print(f"{len(records)}/{len(sample)}", flush=True)
    return dict(model=MODEL, max_tokens=MAX_TOKENS, temperature=0, typed_hints=not ranking_only,
                remaining=remaining, **summarize_answers(records))


def summarize_answers(records):
    def passed(r, name):
        return r["arms"][name]["verdict"] == "yes"
    result = dict(reads=sum(r["reads"] for r in records), grades=sum(r["grades"] for r in records))
    for key, group in (("all", records), ("answerable", [r for r in records if not r["abstention"]]),
                       ("abstention", [r for r in records if r["abstention"]])):
        arms = {n: dict(passed=sum(passed(r, n) for r in group),
                        abstained=sum(r["arms"][n]["abstained"] for r in group),
                        invalid=sum(r["arms"][n]["verdict"] == "invalid" for r in group))
                for n in ARMS}
        pairs = {ref: _paired((passed(r, ref), passed(r, "typed")) for r in group)
                 for ref in ("off", "legacy")}
        result[key] = dict(n=len(group), arms=arms, paired=pairs)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/longmemeval/longmemeval_oracle.json")
    parser.add_argument("--run", type=Path, required=True, help="Historical run containing questions/*/answer-evidence.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local-reader", choices=["sample", "remaining"],
                        help="Also read and grade the 60-question sample or the remaining question IDs on loopback")
    parser.add_argument("--ranking-only", action="store_true", help="Use the same original reader hints in all arms")
    parser.add_argument("--reindex", action="store_true", help="Also run real BM25 search and answer selection on the held-out facts")
    args = parser.parse_args()
    packets = list(load_packets(args.data, args.run))
    dev, holdout = _split(packets)
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(), seed=SEED,
                  prompts_sha256=hashlib.sha256((ROOT / "systems/prompts.py").read_bytes()).hexdigest(),
                  ranker_sha256=hashlib.sha256((ROOT / "src/lmem/memory/memory_types.py").read_bytes()).hexdigest())
    for label, column in (("facts", 2), ("historical_packet", 1)):
        rows = []
        report[label] = {
            "dev": retrieval(dev, column, rows),
            "holdout": retrieval(holdout, column, rows),
            "all": retrieval(packets, column, []),
        }
        if label == "facts":
            report["facts_session_audit"] = session_audit(dev, holdout, rows)
        write_json(args.out / (label + ".json"), rows)
    if args.reindex:
        orders = [_reindex(row, facts) for row, _, facts in holdout]
        report["bm25"] = {field: retrieval(holdout, 2, [], [o[field] for o in orders])
                          for field in ("search", "answer_evidence")}
    write_json(args.out / "summary.json", report)
    if args.local_reader:
        report["local"] = read_sample(holdout, args.out, remaining=args.local_reader == "remaining",
                                      ranking_only=args.ranking_only)
        write_json(args.out / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
