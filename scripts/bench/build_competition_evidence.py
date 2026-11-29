"""Export bounded evidence for the public Oracle benchmark without making API calls."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from lmem.memory.bounded_evidence import build_bounded_evidence, normalized_probes
from lmem.memory.schema import Session, Turn

CACHE = ROOT / "runs/project-audit-2026-10-29/atom_cache_deepseek"
DATA = ROOT / "data/longmemeval/longmemeval_oracle.json"
PUBLIC_SHA = "821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c"
OUTPUT = ROOT / "runs/competition-v8-evidence-20261124"


def h(value):
    return hashlib.sha256(
        value if isinstance(value, bytes) else value.encode()
    ).hexdigest()


def project_source(row):
    # Original IDs are used exclusively to resolve the pre-existing public cache. They do not enter documents.
    dates = [d[:10].replace("/", "-") for d in row["haystack_dates"]]
    legacy = [
        [sid, d] for sid, d in zip(row["haystack_session_ids"], dates, strict=True)
    ]
    key = hashlib.md5(json.dumps(legacy, sort_keys=True).encode()).hexdigest()[:16]
    history = [
        (
            day,
            [
                (t["role"], t["content"])
                for t in turns
                if t["role"] in ("user", "assistant")
            ],
        )
        for day, turns in zip(dates, row["haystack_sessions"], strict=True)
    ]
    fingerprint = h(json.dumps(history, ensure_ascii=False, separators=(",", ":")))
    return key, fingerprint, history


def read_question_ids(path):
    if path.suffix == ".jsonl":
        values = [
            json.loads(line)["question_id"]
            for line in path.read_bytes().splitlines()
            if line.strip()
        ]
    else:
        values = json.loads(path.read_bytes())
        if isinstance(values, dict):
            values = values["question_ids"]
    if (
        not values
        or any(not isinstance(i, str) for i in values)
        or len(values) != len(set(values))
    ):
        raise ValueError("Selection must be a nonempty list of unique question IDs")
    return set(values)


def read_probes(path):
    result = {}
    invalid = set()
    for line in path.read_bytes().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        i = row["question_id"]
        if i in result:
            raise ValueError(f"Duplicate probe row {i}")
        raw = row["hypothesis"]
        if isinstance(raw, str) and raw.strip().startswith("```"):
            raw = "\n".join(raw.strip().splitlines()[1:-1])
        try:
            terms = json.loads(raw) if isinstance(raw, str) else None
        except json.JSONDecodeError:
            terms = None
        if not isinstance(terms, list) or not all(
            isinstance(term, str) for term in terms
        ):
            invalid.add(i)
            terms = []
        result[i] = terms
    return result, invalid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--budget", type=int, default=3600)
    parser.add_argument("--question-ids", type=Path)
    parser.add_argument("--query-variants", type=Path)
    args = parser.parse_args()
    raw = DATA.read_bytes()
    if h(raw) != PUBLIC_SHA:
        raise ValueError("Dataset SHA-256 does not match the public Oracle benchmark")
    rows = json.loads(raw)
    eligible = {row["question_id"] for row in rows}
    selected = read_question_ids(args.question_ids) if args.question_ids else eligible
    if not selected <= eligible:
        raise ValueError("Unknown question ID in the selection")
    probes, invalid = (
        read_probes(args.query_variants) if args.query_variants else ({}, set())
    )
    if args.query_variants and (
        not selected <= set(probes) or not set(probes) <= eligible
    ):
        raise ValueError(
            "Frozen probe submission must cover every selected question and use valid IDs"
        )
    projected = [project_source(q) for q in rows]
    keys = Counter(key for key, _, _ in projected)
    counts = Counter()
    usage = []
    packets = []
    traces = []
    source_digests = {}
    probe_counts = Counter()
    for q, (key, fp, history) in zip(rows, projected, strict=True):
        if q["question_id"] not in selected:
            continue
        path = args.cache_dir / (key + ".json")
        if keys[key] != 1 or not path.exists():
            path = None
        if path:
            counts["source_groups_with_unique_cache"] += 1
            source_digests[key] = h(path.read_bytes())
        sessions = [
            Session("source-" + str(k), d, [Turn(role, text) for role, text in turns])
            for k, (d, turns) in enumerate(history)
        ]
        loaded = json.loads(path.read_bytes()) if path else [[] for _ in history]
        atoms = {s.session_id: a for s, a in zip(sessions, loaded, strict=True)}
        query, day = q["question"], q["question_date"][:10].replace("/", "-")
        variants = normalized_probes(query, probes.get(q["question_id"], ()))
        probe_counts[len(variants)] += 1
        built = build_bounded_evidence(
            sessions,
            query,
            day,
            grounded_atoms=atoms,
            budget=args.budget,
            query_variants=variants,
        )
        counts.update(built.atom_stats)
        picks, ev, cost = built.entries, built.evidence, built.estimated_tokens
        usage.append(cost)
        packets.append(
            {
                "question_id": q["question_id"],
                "question": query,
                "question_date": day,
                "evidence": ev,
            }
        )
        traces.append(
            {
                "question_id": q["question_id"],
                "source_sha256": fp,
                "cache_key": key if path else None,
                "cache_sha256": source_digests.get(key) if path else None,
                "evidence_sha256": h(ev),
                "estimated_tokens": cost,
                "entries": [
                    {
                        "session": p.session,
                        "turn": p.turn,
                        "start": p.start,
                        "end": p.end,
                        "source_sha256": h(p.quote),
                        "atom": p.atom,
                    }
                    for p in picks
                ],
            }
        )
        counts["entries"] += len(picks)
        counts["atom_entries"] += sum(p.atom is not None for p in picks)
        counts["displayed_semantic_relations"] += sum(
            bool((p.atom or {}).get("display")) for p in picks
        )
        counts["empty_packets"] += not bool(picks)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, items in [("evidence.jsonl", packets), ("provenance.jsonl", traces)]:
        with (args.out / name).open("w", encoding="utf8", newline="\n") as out:
            for item in items:
                out.write(json.dumps(item, ensure_ascii=False) + "\n")
    manifest = {
        "dataset_sha256": PUBLIC_SHA,
        "questions": len(packets),
        "budget": args.budget,
        "cache": "10-29 DeepSeek Flash question-independent extraction",
        "cache_set_sha256": h(json.dumps(sorted(source_digests.items()))),
        "script_sha256": h(Path(__file__).read_bytes()),
        "dependencies_sha256": {
            str(p): h((ROOT / p).read_bytes())
            for p in (
                "src/lmem/memory/bounded_evidence.py",
                "src/lmem/memory/store.py",
                "src/lmem/memory/excerpts.py",
                "src/lmem/memory/input_pipeline.py",
            )
        },
        "sha256": {
            f: h((args.out / f).read_bytes())
            for f in ("evidence.jsonl", "provenance.jsonl")
        },
        "counts": dict(counts),
        "estimated_tokens": {
            "min": min(usage),
            "median": statistics.median(usage),
            "max": max(usage),
            "total": sum(usage),
        },
    }
    if args.question_ids:
        manifest["question_ids"] = sorted(selected)
        manifest["selection_sha256"] = h(args.question_ids.read_bytes())
    if args.query_variants:
        manifest["query_variants"] = {
            "submission_sha256": h(args.query_variants.read_bytes()),
            "selected_with_invalid_json": len(selected & invalid),
            "used_count_histogram": dict(probe_counts),
            "ranking": "45% original normalized BM25 + 25% original reciprocal rank + 30% mean probe reciprocal rank (k=16); role, quantity, temporal and disclosure guards use the original question",
        }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
