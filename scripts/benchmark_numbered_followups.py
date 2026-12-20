"""Offline checks for numbered replies after deleting the source messages.

The mock writer deliberately rearranges or merges suggestions and returns no
user fact. The follow-up must therefore stand on the stored references alone.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, timedelta
from itertools import product
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from lmem.llm.client import Completion, MockBackend
from lmem.memory.schema import Session, Turn
from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice


class _ReorderedWriter(MockBackend):
    def __init__(self, items):
        self.items = items
        self.calls = 0

    def complete(self, *, task, schema, **kwargs):
        if task != "extract":
            raise ValueError(f"Unexpected model task {task}")
        self.calls += 1
        reply = dict(turn=0, topic="venues", items=self.items, quote="Pine Cove")
        output = schema(atoms=[], replies=[reply] if self.calls == 1 else [])
        return Completion(data=output, text=output.model_dump_json())


def followups(language, index, action, offset):
    if language == "zh":
        verb = ("购买了", "预订了", "参加了", "选择了")[action]
        position = ("第一项", "第二个", "第３个", "最后一个")[index]
        when = ("今天", "昨天", "前天")[offset]
        return f"我{when}{verb}{position}。", (
            f"小周{verb}{position}。", f"我{verb}{position}或者其他的。", f"我{verb}第一组的{position}。"
        )[offset]
    verb = ("bought", "reserved", "attended", "chose")[action]
    ordinal = ("first", "2nd", "third", "last")[index]
    position = ordinal + " " + ("option", "choice", "entry", "item")[action]
    when = ("today", "yesterday", "two days ago")[offset]
    return f"I {verb} the {position} {when}.", (
        f"We {verb} the {position}.", f"I {verb} the {position} or another one.",
        f"I {verb} the {position} of group 1."
    )[offset]


def _no_messages(memory):
    if memory.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone():
        raise RuntimeError("Conversation text must expire before the next write")


def check_case(names, items, day, listing, followup, expected, when):
    backend = _ReorderedWriter(items)
    with InteractiveMemory(LLMChoice("mock"), EmbedChoice("none"), ":memory:", backend=backend,
                           source_retention_minutes=0, source_recall=False, source_excerpts=False) as memory:
        issued = (day - timedelta(days=6)).isoformat()
        memory.ingest_session(Session("A", issued, [Turn("assistant", listing)], conversation_id="chat"))
        prior, = memory.store.all_cards()
        _no_messages(memory)
        result = memory.ingest_session(Session("B", day.isoformat(), [Turn("user", followup)], conversation_id="chat"))
        _no_messages(memory)
        if backend.calls != 2 or result["atoms_accounted"]:
            raise RuntimeError("Unexpected model contribution to the follow-up")
        later = [c for c in memory.store.all_cards() if c.session_id == "B"]
        links = memory.store.fact_dependents([prior.id])
        selected = {c.value for c in later if c.value in names}
        success = any(c.value == expected and c.event_time == when and c.id in links for c in later)
        wrong = bool(selected - {expected}) if expected else bool(selected or links)
        if links:
            memory.sources.purge_session("A", preview=False)
            if memory.store.all_cards():
                raise RuntimeError("A dependent survived source erasure")
        return Counter(total=1, positive=int(bool(expected)), negative=int(not expected),
                       linked_day=int(bool(expected and success)), wrong=int(wrong))


def measure(language, index, action, offset, merged):
    """One reference with two controls, an invalid sentence and a missing label."""
    number = index + 4 * (action + 4 * (offset + 3 * int(merged)))
    rng = random.Random(61347 + number)
    names = (["Pine Cove", "银洲", "漆谷", "秋峡"] if language == "zh" else
             ["Pine Cove", "Bare Hill", "Tamarack", "Delta Bay"])
    rng.shuffle(names)
    prices = rng.sample(range(10, 99), 4)
    listing = "\n".join(f"{j + 1}. **{n}** — ${prices[j]}" for j, n in enumerate(names))
    order = list(range(4))
    rng.shuffle(order)
    if order[index] == index:
        order = order[1:] + order[:1]
    day = date(2028, 3, 1) + timedelta(days=number // 3 - 3)
    when = (day - timedelta(days=offset)).isoformat()
    valid, invalid = followups(language, index, action, offset)
    counts = Counter()
    for text, omit, target in [(valid, False, names[index]), (invalid, False, None), (valid, True, None)]:
        values = [f"{names[j]} / ${prices[j]}" for j in order if not omit or j != index]
        items = [" · ".join(values[:2]), " · ".join(values[2:])] if merged else values
        counts.update(check_case(names, items, day, listing, text, target, when))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="fail on any miss, wrong choice or spurious link")
    args = parser.parse_args()
    results = {}
    for language in ("zh", "en"):
        stats = results[language] = Counter()
        for condition in product(range(4), range(4), range(3), (False, True)):
            stats.update(measure(language, *condition))
    print(json.dumps(results, indent=2))
    if args.strict and any(row["positive"] != 96 or row["negative"] != 192 or row["linked_day"] != 96
                           or row["wrong"] for row in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
