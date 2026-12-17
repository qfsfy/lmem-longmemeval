"""Freeze an evaluation-only slice of RUMBA English without exporting any text.

The independent unit for resampling is the source dialogue. Keep complete
annotated evidence sessions, preserve the calendar dates, and never pass the
semantic type, evidence numbers, question or answer to an extraction model.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from datetime import datetime
import hashlib
import json
from pathlib import Path
import unicodedata

REVISION = "08551d3cab549cb3c5988152da91cd231431c175"
FILE_SHA256 = "909651a69ba4a2a9aec584371ebe7098126533e0f6c2ac552642b04cd465ac28"
SEED = "speaker-time-holdout-20261217-v1"
STRATA = ("assistant", "date", "ordering", "calendar", "other_temporal")


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _group(category: str) -> str:
    kind, scope, temporality = (part.strip() for part in category.split(","))
    if kind == "AsstQuery":
        return "assistant"
    if temporality != "temporal" or kind == "Abstention":
        return ""
    return {"DateExtraction": "date", "Ordering": "ordering",
            "CalendarUnderstanding": "calendar"}.get(kind, "other_temporal")


def _date(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def evidence_sessions(row: dict) -> list[dict]:
    """Return the annotated sessions as written, without truncating any of them."""
    requested = set(row["evidence"])
    sessions = [s for s in row["conversation"] if s["session_idx"] in requested]
    if (not requested or {s["session_idx"] for s in sessions} != requested
            or len(sessions) != len(requested)):
        return []
    cutoff = _date(row["question_date"])
    for session in sessions:
        if (_date(session["session_datetime"]) > cutoff or not session["conversation"]
                or any(m["role"] not in {"user", "assistant"} or not m["message"].strip()
                       for m in session["conversation"])):
            return []
    return sorted(sessions, key=lambda x: _date(x["session_datetime"]))


def _session_key(session: dict) -> str:
    turns = session["conversation"]
    body = "\n".join(m["role"] + " " + m["message"] for m in turns)
    return _hash(" ".join(unicodedata.normalize("NFKC", body).casefold().split()))


def select(rows, max_questions: int = 120, max_sessions: int = 240) -> dict:
    """Round-robin by stratum, keyed only by public IDs within each stratum."""
    pool, skipped, counts = defaultdict(list), Counter(), Counter()
    for idx, row in enumerate(rows):
        group = _group(row["category"])
        # Dialogue zero appears in the public dataset preview.
        if not group or row["conversation_idx"] == 0:
            continue
        counts[group] += 1
        sessions = evidence_sessions(row)
        if not sessions or not row["question"].strip() or not row["answer"].strip():
            skipped["incomplete_or_future"] += 1
            continue
        rank = _hash(SEED + "/" + row["id"])
        record = dict(ordinal=idx, qid="rt_" + rank[:20], group=group,
                      dialogue=row["conversation_idx"], sessions=len(sessions),
                      turns=sum(len(s["conversation"]) for s in sessions))
        question = _hash(" ".join(row["question"].casefold().split()))
        pool[group].append((rank, record, question, [_session_key(s) for s in sessions]))
    queues = [deque(sorted(pool[group], key=lambda x: x[0])) for group in STRATA]
    questions, bodies, chosen = set(), set(), []
    while any(queues) and len(chosen) < max_questions:
        for queue in queues:
            while queue and len(chosen) < max_questions:
                _, record, question, keys = queue.popleft()
                if len(bodies) + len(keys) > max_sessions:
                    skipped["session_budget"] += 1
                    continue
                if len(set(keys)) != len(keys) or bodies.intersection(keys) or question in questions:
                    skipped["repeated_question_or_session"] += 1
                    continue
                questions.add(question)
                bodies.update(keys)
                chosen.append(record)
                break
    if len({r["qid"] for r in chosen}) != len(chosen):
        raise ValueError("Duplicate question IDs")
    chosen.sort(key=lambda r: _hash(SEED + "/order/" + r["qid"]))
    return dict(seed=SEED, limits=dict(questions=max_questions, sessions=max_sessions),
                available=dict(counts), skipped=dict(skipped),
                selected=dict(Counter(r["group"] for r in chosen)),
                dialogues=len({r["dialogue"] for r in chosen}), sessions=len(bodies),
                turns=sum(r["turns"] for r in chosen), records=chosen)


def freeze(source: Path) -> dict:
    if _file_hash(source) != FILE_SHA256:
        raise ValueError("Expected the pinned RUMBA English release")
    with source.open("rb") as f:
        plan = select(json.loads(line) for line in f if line.strip())
    return dict(dataset="sashaaro/RUMBA", revision=REVISION, sha256=FILE_SHA256, **plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Pinned rumba-en.jsonl from Hugging Face")
    parser.add_argument("output", type=Path, help="New metadata-only manifest file")
    args = parser.parse_args()
    plan = freeze(args.source)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in plan.items() if k != "records"}))


if __name__ == "__main__":
    main()
