"""Independent Chinese transfer check on a pinned release of TimlMemBench.

Adaptation of lyirs/TimlMemBench (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/).
The contact in a synthetic two-person dialogue takes the assistant channel.
Ingest each world once, then query only snapshots through the declared cutoff.
This is a custom fact-only task, not the official governed-memory score.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path

REVISION = "447b195344a2feaf995176446379e60632831f94"
SOURCE = f"https://github.com/lyirs/TimlMemBench/tree/{REVISION}/data/timlmembench/zh/canonical"
PINS = {
    "sessions.jsonl": "53a6545cfcdcf6c14fc191662decb6455cbe1ea0f8f79c39801d07ffb8f6ea34",
    "questions.jsonl": "a6835de49ee3338436a2b0fc7f5fc4c32da164d39e3157c6f5fd4f6912bfb961",
}
TYPES = frozenset({"knowledge_update", "temporal_reasoning", "information_extraction"})
_CHANNEL = {("user", "B"): "user", ("contact", "A"): "assistant"}


def _key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()[:24]


def pinned(folder: Path, filename: str):
    """The writer calls this only for sessions. No gold data in that process."""
    expected = PINS[filename]
    raw = (folder / filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Expected the pinned TimlMemBench {filename}")
    return (json.loads(line) for line in raw.splitlines() if line.strip())


def _start(row: dict) -> datetime:
    # Some source timestamps describe a range. Only the initial local day
    # is used as the session's report date, never as an event's actual date.
    stamp = datetime.fromisoformat(row["started_at"].split(" -> ", 1)[0])
    if stamp.tzinfo is None:
        raise ValueError("Expected a timezone-aware session start")
    return stamp


def dialogues(rows) -> dict[str, list[dict]]:
    """Filter whole worlds by role schema. Return only public speaker turns and dates."""
    groups = defaultdict(list)
    for row in rows:
        groups[_key("world", row["world_id"])].append(row)
    streams = {}
    for world, sessions in sorted(groups.items()):
        if any(s["surface"] != "private_chat" for s in sessions):
            continue
        roles = {(t["speaker_role"], t["speaker_id"]) for s in sessions for t in s["turns"]}
        if roles != _CHANNEL.keys():
            continue
        stream = []
        for s in sorted(sessions, key=_start):  # stable on timestamp ties
            turns = [{"role": _CHANNEL[t["speaker_role"], t["speaker_id"]], "content": t["text"]}
                     for t in s["turns"]]
            if not turns or any(not t["content"].strip() for t in turns):
                raise ValueError("Empty dialogue input")
            stream.append(dict(session_id=_key(world, s["session_id"]),
                               date=_start(s).date().isoformat(), turns=turns))
        if len({s["session_id"] for s in stream}) != len(stream):
            raise ValueError("Duplicate session within one dialogue")
        streams[world] = stream
    return streams


def _record(streams, row: dict, ordinal: int) -> dict:
    world = _key("world", row["world_id"])
    keys = [s["session_id"] for s in streams[world]]
    cutoff = _key(world, row["source_session_window"]["end_session_id"])
    if cutoff not in keys:
        raise ValueError("Missing query cutoff")
    return dict(qid=_key("query", row["question_id"]), dialogue=world, ordinal=ordinal,
                count=keys.index(cutoff) + 1, group=row["question_type"])


def evaluation_plan(streams, questions) -> dict:
    """Question types select the audit population only. Never select by answers or evidence."""
    records = [_record(streams, row, index) for index, row in enumerate(questions)
               if row["question_type"] in TYPES and _key("world", row["world_id"]) in streams]
    if len({r["qid"] for r in records}) != len(records):
        raise ValueError("Duplicate evaluation item")
    return dict(dialogues=len(streams), sessions=sum(map(len, streams.values())),
                turns=sum(len(s["turns"]) for thread in streams.values() for s in thread),
                selected=dict(Counter(r["group"] for r in records)), records=records)


def reader_task(row, record, streams):
    """Do not supply the cutoff ID, question type, evidence IDs or target to the reader."""
    if record != _record(streams, row, record["ordinal"]):
        raise ValueError("Invalid dialogue or session cutoff")
    end = streams[record["dialogue"]][record["count"] - 1]
    return dict(question_id=record["qid"], question_date=end["date"],
                question="对话中，B 是用户，A 是记忆里标为助手的对话另一方。\n" + row["question"])


def freeze(folder: Path) -> dict:
    streams = dialogues(pinned(folder, "sessions.jsonl"))
    plan = evaluation_plan(streams, pinned(folder, "questions.jsonl"))
    return dict(source=SOURCE, sha256=PINS, **plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Pinned TimlMemBench zh/canonical directory")
    parser.add_argument("manifest", type=Path, help="New metadata-only file")
    args = parser.parse_args()
    plan = freeze(args.source)
    with args.manifest.open("x", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in plan.items() if k != "records"}))
