"""Offline NLPCC-MH diagnostic. Measures path coverage, never answer accuracy.

The supplied graph is already structured. Pool the triples from 100 questions
at a time; shuffle and deduplicate them without exposing graph IDs, path order,
question grouping or queries to storage. A card carries one isolated fact.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import unicodedata

from lmem.memory.events import Argument, EventFrame
from lmem.memory.schema import MemoryCard
from systems.interactive import InteractiveMemory, LLMChoice

TEST_SHA256 = "f7392edb37f1001d78642d0e9d4d4c0371dd9e207738f30cfdb21337a1a8cb3f"
TRAIN_SHA256 = "0a6133728a1b1af8309d5ed3e42024d049119fbf7b609d486070200e8fc84253"


def _key(value):
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def read_test(path):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != TEST_SHA256:
        raise ValueError("Expected the pinned NLPCC-MH test split in the original byte encoding")
    return json.loads(data)


def _edge(triple):
    head, role, tail = triple
    return head.partition("|||")[0].strip(), role.strip(), tail.partition("|||")[0].strip()


def disjoint_rows(test, train):
    """Exclude test questions, shared triples and repeated training questions."""
    def fold(s):
        return "".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())

    def identity(triple):
        return tuple(map(fold, _edge(triple)))

    seen = {fold(r["q"]) for r in test}
    held = {identity(t) for r in test for t in r["path"]}
    result = []
    for row in train:
        key = fold(row["q"])
        if key in seen or any(identity(t) in held for t in row["path"]):
            continue
        seen.add(key)
        result.append(row)
    return result


def _card(edge):
    if not all(edge):
        return None
    head, role, tail = edge
    frame = EventFrame(head, (Argument(role, tail),))
    value = frame.render()
    if EventFrame.restore(frame.as_dict(), value) != frame:
        return None
    uid = _key(edge)[:24]
    return MemoryCard(id=uid, kind="atom", atom_kind="event", content="record: " + value,
                      predicate="record", value=value, event=frame, session_id="unit-" + uid)


def make_pool(rows):
    edges = set()
    tasks = []
    for row in rows:
        path = [_edge(t) for t in row["path"]]
        if len(path) not in (2, 3):
            raise ValueError("Expected a two- or three-edge path")
        edges.update(path)
        tasks.append((row["q"], len(path), {_key(t)[:24] for t in path}))
    cards = [_card(t) for t in sorted(edges, key=_key)]
    return [c for c in cards if c is not None], tasks


def retrieve(cards, questions, active):
    """Use the same public answer selection path, without embeddings or generation."""
    options = {"structured_retrieval": True} if active else {}
    with InteractiveMemory(LLMChoice("mock"), store_path=":memory:", touch_on_answer=False, verify=False,
                           source_retention_minutes=0, source_recall=False, source_excerpts=False,
                           evidence_tokens=6000, **options) as memory:
        for card in cards:
            memory.store.add_card(card)
        if memory.index is not None or len(memory.store.all_cards()) != len(cards):
            raise RuntimeError("Expected all input facts, with no dense index")
        for query in questions:
            _, evidence, meta = memory._select_answer_evidence(query, "2026-12-25", None, None, False)
            yield [card.id for card in evidence or ()], meta.get("fact_route", "ordinary")


def measure(rows, *, reader=retrieve, compact=False):
    order = sorted(range(len(rows)), key=lambda i: _key(["graph-probe-20261225", i]))
    counts = defaultdict(Counter)
    sizes = []
    for start in range(0, len(order), 100):
        cards, tasks = make_pool([rows[i] for i in order[start:start + 100]])
        if compact:
            # Keep values, predicates, IDs and ordering identical. Only the
            # separate EventFrame differs from the structured control.
            cards = [replace(c, atom_kind="other", event=None) for c in cards]
        visible = {c.id for c in cards}
        sizes.append(len(visible))
        queries = [q for q, _, _ in tasks]
        results = [list(reader(cards, queries, active)) for active in (False, True)]
        for (_, hops, target), (before, _), (after, way) in zip(tasks, *results, strict=True):
            item = Counter(n=1, available=int(target <= visible), collapsed=int(hops != len(target)),
                           changed=int(before != after), base_cards=len(before), new_cards=len(after))
            for key, width in (("first3", 3), ("first6", 6), ("first12", 12), ("all", None)):
                a, b = target <= set(before[:width]), target <= set(after[:width])
                item.update({"base_" + key: int(a), "new_" + key: int(b),
                             "gain_" + key: int(b and not a), "lost_" + key: int(a and not b)})
            for group in ("total", "hop" + str(hops), "route_" + way):
                counts[group].update(item)
    return {"groups": counts, "pools": sizes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_file", type=Path)
    parser.add_argument("--disjoint-training", type=Path,
                        help="Evaluate the remaining training rows. Use the test file only for exclusions.")
    parser.add_argument("--compact", action="store_true", help="Omit separate event fields on the same facts.")
    args = parser.parse_args()
    rows = read_test(args.test_file)
    info = {"sha": TEST_SHA256}
    if args.disjoint_training:
        data = args.disjoint_training.read_bytes()
        if hashlib.sha256(data).hexdigest() != TRAIN_SHA256:
            parser.error("Expected the pinned NLPCC-MH training split in the original byte encoding")
        rows = disjoint_rows(rows, json.loads(data))
        info.update(training=TRAIN_SHA256, selected=_key(rows))
    if args.compact:
        info["compact"] = True
    report = measure(rows, compact=args.compact)
    print(json.dumps(dict(report, **info), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
