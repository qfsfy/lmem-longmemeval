"""Offline stress test for reading an assistant's original numbered choices.

Compare the same cases in two checkouts. No corpus, database, network or
model is needed. --strict requires every requested option to survive at the
exact content limit, and none to be replaced by a sibling below that limit.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from lmem.memory.events import EventFrame
from lmem.memory.input_pipeline import estimate_tokens
from lmem.memory.schema import MemoryCard
from systems.evidence import budget_evidence


SHAPES = ("reversed", "combined", "shuffled", "grouped")
POSITIONS = {0: ("first option", "第一个"), 1: ("2nd option", "第二个"), -1: ("last item", "最后一项")}


@dataclass(frozen=True)
class Trial:
    shape: str
    question: str
    original: EventFrame
    expected: EventFrame
    title: str


def trials():
    """The original order determines the target before summary items are shuffled."""
    for zh, n, seed, shape in product((False, True), range(5, 9), range(8), SHAPES):
        rng = random.Random(43 + seed + 17 * n)
        names = (["青峰", "原野", "杉谷", "绿沙", "梅港", "海桥", "栖山", "石门"] if zh else
                 ["Maple Street", "Birch Point", "Oak Harbour", "Cedar View",
                  "Violet Town", "Pear Court", "Hill Base", "River Moon"])[:n]
        rng.shuffle(names)
        groups = [list(range(n))] if shape != "grouped" else [list(range(2)), list(range(2, n))]
        group = seed % len(groups)
        order = list(range(n))
        rng.shuffle(order)
        if shape == "reversed":
            order = list(reversed(range(n)))
        width = 2 if shape == "combined" else 1
        items, refs = [], {}
        for i, offset in enumerate(range(0, n, width)):
            members = order[offset:offset + width]
            item = " / ".join(names[k] for k in members)
            item += f" | capacity={1000 + i} | condition=by appointment only "
            item += chr(82 + i) * rng.randrange(80, 200)
            items.append(item)
            for k in members:
                start = item.index(names[k])
                refs[k] = (i, start, start + len(names[k]))
        layout = tuple(tuple(refs[k] for k in row) for row in groups)
        frame = EventFrame("候选" if zh else "Venues", items=tuple(items), layout=layout)
        for ordinal, (english, chinese) in POSITIONS.items():
            if zh:
                section = "第" + "一二"[group] + "组的" if len(groups) > 1 else ""
                question = f"你给的{section}{chinese}是什么？"
            else:
                section = f" from group {group + 1}" if len(groups) > 1 else ""
                question = f"What was your {english}{section}?"
            target = names[groups[group][ordinal]]
            # Find the target independently of the position pointers used by the reader.
            expected = frame.with_items(tuple(v if target in v else None for v in frame.items))
            yield Trial(shape, question, frame, expected, target)


def card_for(frame):
    value = frame.render()
    frame.serialize(value)
    return MemoryCard("atom", "result: " + value + " [while open]", subject="assistant", event=frame,
                      value=value, assertion_type="assistant_statement", observed_at="2024-02-26",
                      valid_from="2024-02-26", condition="while open")


def measure(trial):
    card = card_for(trial.original)
    before = deepcopy(card.brief())
    limit = estimate_tokens(card_for(trial.expected).content)
    if limit >= estimate_tokens(card.content):
        raise ValueError("Case does not force clipping")
    visible, stats = budget_evidence([card], trial.question, per_card_tokens=limit)
    if visible:
        view, = visible
        if (view.id != card.id or view.condition != card.condition or view.event != MemoryCard(**view.brief()).event
                or view.value != view.event.render() or view.value not in view.content
                or estimate_tokens(view.content) > limit
                or stats["evidence_estimated_tokens"] > stats["evidence_budget_tokens"]):
            raise ValueError("Inconsistent projection or budget")
        outcome = "correct" if view.event == trial.expected and trial.title in view.value else "wrong"
    else:
        outcome = "missing"
    smaller, _ = budget_evidence([card], trial.question, per_card_tokens=limit - 1)
    complete, _ = budget_evidence([card], "Describe the places.")
    if before != card.brief() or len(complete) != 1 or complete[0].brief() != before:
        raise ValueError("Original card changed or ordinary query lost evidence")
    result = Counter(n=1, safe_if_too_large=int(not smaller))
    result[outcome] += 1
    return result


def run():
    groups = defaultdict(Counter)
    for trial in trials():
        groups[trial.shape].update(measure(trial))
    return dict(groups=groups, total=sum(groups.values(), Counter()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    report = run()
    print(json.dumps(report, indent=2))
    if args.strict and report["groups"] != {
        shape: {"n": 192, "correct": 192, "safe_if_too_large": 192} for shape in SHAPES
    }:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
