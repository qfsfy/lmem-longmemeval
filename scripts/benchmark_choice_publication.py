"""Offline check for a model that returns a wrong list member, ordinal or date.

Only fabricated conversations run here. Compare the control digest between two
checkouts to see if the handling of non-eligible claims changed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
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


@dataclass(frozen=True)
class Trial:
    group: str
    names: list[str]
    items: list[str]
    listing: str
    user: str
    reported: str
    target: str
    when: str
    cite: bool
    minutes: int
    date: str = ""
    fields: dict = field(default_factory=dict)

    @property
    def visit(self):
        return self.group in ("dated", "undated", "controls")


def name_trials():
    groups = ("alternate", "literal", "expected", "unrelated", "attribute")
    for lang, i, group, cite, minutes, merge in product(("en", "zh"), range(4), groups,
                                                        (False, True), (0, 30), (0, 1)):
        names = (["Arven Hill", "金谷", "Copper Key", "香木"] if lang == "zh" else
                 ["Vera Park", "Arrow Key", "Xeno Room", "Sky Wing"])
        rng = random.Random(73 + merge + 17 * i)
        rng.shuffle(names)
        fees = rng.sample(range(100, 800), 4)
        listing = "\n".join(f"{j + 1}. **{name}** — fee {fees[j]} credits" for j, name in enumerate(names))
        items = names[:]
        rng.shuffle(items)
        if merge:
            items = [" / ".join(items[:2]), " / ".join(items[2:])]
        if lang == "zh":
            ordinal = ("第一项", "第二个", "第三个", "最后一项")[i]
            text = f"我昨天预订了{ordinal}。"
        else:
            ordinal = "the " + ("first", "second", "third", "last")[i] + " option"
            text = f"I booked {ordinal} yesterday."
        target = names[i]
        value = dict(alternate=names[(i + 2) % 4], literal=ordinal, expected=target,
                     unrelated="Venue pass", attribute=target + " | room=small")[group]
        yield Trial(group, names, items, listing, text, value, target, "2032-02-29", cite, minutes)


def date_trials():
    names = ["Wren Bank", "蓬湾", "Fox Gardens"]
    listing = "\n".join(f"{i}. **{name}** — {i + 8} galleries" for i, name in enumerate(names, 1))
    choices = [
        ("I visited the last option yesterday.", "2032-01-01"),
        ("我昨天去了最后一个。", "2032-01-01"),
        ("前天我去了第二个。", "2031-12-31"),
        ("I visited the second option two days ago.", "2031-12-31"),
        ("I visited the second option.", ""),
        ("我去了最后一个。", ""),
        ("我在2031年12月31日去了第二个。", "2031-12-31"),
        ("On 2031-12-31 I visited the last option.", "2031-12-31"),
    ]
    controls = [
        ("我想去最后一个。", {}), ("我去了最后一个吗？", {}), ("我没去最后一个。", {}),
        ("我们去了最后一个。", {}), ("I visited the second option.", {"condition": "pending review"}),
        ("I visited the last option.", {"assertion_type": "plan"}), ("I last visited the second option.", {}),
        ("I visited the second option before the deadline.", {}), ("I visited the second option with him.", {}),
        ("I visited the second option on the following day.", {}),
        ("I visited the second option.", {"fields": ["route=west"]}),
        ("I visited the second option.", {"subject": "Lia"}), ("I visited the last option two years ago.", {}),
    ]
    for (text, entry), date, minutes, cite, correct in product(
        choices + controls, ("2031-12-29", "2031-12", ""), (0, 30), (True, False), (True, False)
    ):
        target = names[-1] if "最后" in text or "last option" in text else names[1]
        group = "controls" if isinstance(entry, dict) else "dated" if entry else "undated"
        yield Trial(group, names, names[::-1], listing, text, target if correct else names[0],
                    target, entry if isinstance(entry, str) else "", cite, minutes, date,
                    entry if isinstance(entry, dict) else {})


class Writer(MockBackend):
    def __init__(self, trial):
        self.trial = trial
        self.calls = 0
        self.saw_position = False

    def complete(self, *, task, schema, user, **kwargs):
        if task != "extract":
            raise ValueError("Unexpected model task")
        self.calls += 1
        t = self.trial
        if self.calls == 1:
            reply = dict(turn=0, topic="Galleries" if t.visit else "venues", items=t.items, quote=t.names[0])
            data = schema(atoms=[], replies=[reply])
        else:
            self.saw_position = "mentioned_item" in user and (" galleries" if t.visit else "credits") not in user
            claim = dict(kind="event", predicate="visited" if t.visit else "booked", object=t.reported,
                         quote=t.user[:-1], date=t.date, importance=.67 if t.visit else .77,
                         antecedents=["F0"] if t.cite and "F0" in user else [], **t.fields)
            data = schema(atoms=[claim])
        return Completion(data=data, text=data.model_dump_json())


def check(t: Trial, controls: list) -> bool:
    writer = Writer(t)
    with InteractiveMemory(LLMChoice("mock"), EmbedChoice("none"), ":memory:", backend=writer,
                           source_retention_minutes=t.minutes, source_recall=False, source_excerpts=False) as m:
        issued, observed = ("2031-12-29", "2032-01-02") if t.visit else ("2032-02-27", "2032-03-01")
        m.ingest_session(Session("A", issued, [Turn("assistant", t.listing)], conversation_id="chat"))
        parent, = m.store.all_cards()
        if parent.event.section_labels[0] != tuple(t.names):
            raise RuntimeError("Expected the complete list in original order")
        result = m.ingest_session(Session("B", observed, [Turn("user", t.user)], conversation_id="chat"))
        if (writer.calls != 2 or result["extract_status"] != "ok"
                or result["atoms_accounted"] != 1 or result["atoms_extracted"] != 1):
            raise RuntimeError("An unsuccessful extraction cannot count as a control")
        cards = [c for c in m.store.all_cards() if c.session_id == "B"]
        if t.group == "controls":
            controls.append(sorted([c.value, c.event_time, c.predicate, c.subject, c.scope, c.assertion_type]
                                   for c in cards))
            return True
        if len(cards) != 1 or not writer.saw_position:
            return False
        card, = cards
        if t.group in ("attribute", "unrelated"):
            return card.value == t.reported
        if ((card.value, card.event_time) != (t.target, t.when)
                or m.store.fact_dependents([parent.id]) != {card.id: [parent.id]}):
            return False
        m.sources.purge_session("A", preview=False)
        return not m.store.all_cards()


def run():
    stats = defaultdict(Counter)
    controls = []
    for cases in (name_trials(), date_trials()):
        for trial in cases:
            success = check(trial, controls)
            if trial.group != "controls":
                stats[trial.group].update(total=1, passed=int(success))
    digest = hashlib.sha256((json.dumps(controls, ensure_ascii=False) + "\n").encode()).hexdigest()
    return dict(results=stats, controls=len(controls), control_sha256=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="fail on wrong names, links, dates or edited objects")
    parser.add_argument("--control-sha256", help="require the same out-of-scope results as a previous run")
    args = parser.parse_args()
    report = run()
    print(json.dumps(report, indent=2))
    sizes = {"alternate": 64, "literal": 64, "expected": 64, "unrelated": 64, "attribute": 64,
             "dated": 144, "undated": 48}
    if args.strict and (report["controls"] != 312 or report["results"] != {
        key: {"total": n, "passed": n} for key, n in sizes.items()
    }):
        raise SystemExit(1)
    if args.control_sha256 and args.control_sha256 != report["control_sha256"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
