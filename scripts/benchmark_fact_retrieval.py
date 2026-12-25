"""Local-only CrossWOZ sampling for the structured retrieval study.

This is a derived task, not the official CrossWOZ benchmark. Never supply the
annotation view, stable sample keys, or other questions to a writer or reader.
"""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import io
import itertools
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

from scripts.benchmark_zh_recovery import UNITS, _targets, fingerprint

ARCHIVES = {
    "val": "b2b717990f6f0a1c98daaf5dc465e61d42f7de69c0d31e88e674275b1f34c94c",
    "test": "e57703894995211bba8638f130dc7df81e8992b71f3c05c10022ad23d6ca5310",
}


def _order(obj):
    return fingerprint(["episode-retrieval-20261225", obj])


def _read(path, split):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != ARCHIVES[split]:
        raise ValueError("Wrong split or revision of the CrossWOZ archive")
    with ZipFile(io.BytesIO(data)) as archive:
        return json.loads(archive.read(split + ".json"))


def _pairs(messages):
    """A named subject, and a different domain on a different assistant turn."""
    for a, b in itertools.permutations(_targets(messages), 2):
        if a[4] != "名称" or a[3] == b[3] or a[2] == b[2]:
            continue
        if not (b[4] == "名称" or b[4] in UNITS):
            continue
        if b[1][0] in a[1][0] or a[1][0] in b[1][0]:
            continue
        if b[4] == "名称" and b[1][0] in messages[a[2]]["content"]:
            continue
        yield a, b


def _link(anchor, domain, slot, form):
    target = domain + ("的名字" if slot == "名称" else "的" + slot)
    variants = (
        f"聊到{anchor}的那次，你提到的{target}是什么？",
        f"你介绍{anchor}时还说过{target}，我想查一下当时你给的答案。",
        f"我问过好几次出行的事。和{anchor}一起讨论的{target}是？",
        f"请回忆一下你说到{anchor}的那段对话。里面你给我的{target}是什么？",
    )
    return variants[form] + ("只填完整名称。" if slot == "名称" else f"只填数字，单位为{UNITS[slot]}。")


def _fmt(x):
    return format(Decimal(x).normalize(), "f")


def _questions(names, values, direct, missing, key, dates):
    rows = []

    def put(kind, query, answer, refs):
        rows.append((query, dict(kind=kind, answer=answer, refs=refs)))

    for i, (a, b) in enumerate(zip(names, values, strict=True)):
        form = int(_order([key, i])[:4], 16) % 4
        put("association", _link(a[1][0], b[3], b[4], form), b[1][0], [(i, a[2]), (i, b[2])])

    a, b = values[:2]
    left, right = (n[1][0] for n in names[:2])
    both = [(i, t[2]) for i in (0, 1) for t in (names[i], values[i])]
    if a[4] in UNITS:
        diff = abs(Decimal(a[1][0]) - Decimal(b[1][0]))
        put("composition", f"你分别聊起{left}和{right}的那两次，告诉我的{a[3]}{a[4]}相差多少{UNITS[a[4]]}？"
            "只填差值的绝对数。", _fmt(diff), both)
    else:
        put("composition", f"你和我聊过{left}，也聊过{right}。这两次对话里，你给出的{a[3]}名称分别是什么？"
            "按我提问的顺序写出两个全名，用顿号隔开。", a[1][0] + "、" + b[1][0], both)

    if direct is not None:
        i, entity, term = direct
        put("direct", f"你介绍的{entity[1][0]}的{term[4]}是多少{UNITS[term[4]]}？只填数字。",
            term[1][0], [(i, term[2])])
    else:
        t = names[2]
        put("direct", f"{dates[2]}那天你提到的{t[3]}名称是什么？只填完整名称。", t[1][0], [(2, t[2])])
    put("absent", _link(missing, values[2][3], values[2][4], int(key[0], 16) % 4), "", [])
    return sorted(rows, key=lambda r: _order([key, r[0]]))


def assemble(items, limit):
    """Pack three disjoint dialogues. Choose with source annotations only."""
    if limit < 1:
        raise ValueError("Positive sample size required")
    spoken = {k: "\n".join(m["content"] for m in r["messages"]) for k, r in items.items()}
    available = {}
    seen = set()
    for k in sorted(items, key=_order):
        if spoken[k] in seen:
            continue
        seen.add(spoken[k])
        choices = sorted(_pairs(items[k]["messages"]), key=lambda pair: _order([k, pair]))
        if choices:
            available[k] = choices
    names_pool = sorted({a[1][0] for opts in available.values() for a, _ in opts}, key=_order)
    eligible = len(available)
    inputs, questions, labels = {}, {}, {}

    def fits(part):
        return all(a[1][0] not in spoken[j] for k, (a, _) in part for j, _ in part if j != k)

    def candidates():
        for k, options in available.items():
            for a, b in options:
                for j, others in available.items():
                    if j == k or a[1][0] in spoken[j]:
                        continue
                    for c, e in others:
                        if b[3:] != e[3:] or b[1][0] == e[1][0] or c[1][0] in spoken[k]:
                            continue
                        pair = [(k, (a, b)), (j, (c, e))]
                        for z, last in available.items():
                            if z in {j, k}:
                                continue
                            for option in last:
                                full = pair + [(z, option)]
                                if fits(full):
                                    yield full

    while available and len(inputs) < limit:
        group = next(candidates(), None)
        if not group:
            break
        keys = [k for k, _ in group]
        uid = _order(keys)[:20]
        if uid in inputs:
            raise ValueError("Duplicate sample id")
        # Synthetic dates do not determine which of the compared subjects is first.
        dates = sorted(["2026-03-02", "2026-03-14", "2026-03-27"], key=lambda v: _order([uid, v]))
        entities, values = zip(*(opt for _, opt in group))
        direct = []
        input_rows = []
        for i, k in enumerate(keys):
            messages = items[k]["messages"]
            turns = [dict(role="user" if m["role"] == "usr" else "assistant", content=m["content"])
                     for m in messages]
            input_rows.append(dict(day=dates[i], turns=turns))
            direct.extend((i, a, b) for a, b in itertools.product(_targets(messages), repeat=2)
                          if a[4] == "名称" and b[4] in UNITS and a[3] == b[3] and b[1][0] not in a[1][0]
                          and all(a[1][0] not in spoken[o] for o in keys if o != k))
        missing = next((v for v in names_pool if all(v not in spoken[o] for o in keys)), None)
        if not missing:
            raise ValueError("Cannot construct a missing-entity control")
        probes = _questions(entities, values, min(direct, key=_order, default=None), missing, uid, dates)
        inputs[uid] = input_rows
        questions[uid] = [q for q, _ in probes]
        labels[uid] = [r for _, r in probes]
        for k in keys:
            del available[k]
    return eligible, inputs, questions, labels


def exact_score(hypothesis, target, *, abstained=False):
    """No substring credit. Only an explicit abstention earns the missing-item point."""
    if not target:
        return bool(abstained)
    if abstained:
        return False

    def norm(s):
        text = "".join(unicodedata.normalize("NFKC", s).casefold().split()).rstrip("。.!")
        if re.fullmatch(r"(?:\d+(?:\.\d+)?|\.\d+)", text):
            return _fmt(text)
        return text

    return norm(hypothesis) == norm(target)


def paired_summary(pairs):
    """Keep each independent pack intact, including its two controls."""
    import numpy as np

    if not pairs or any(len(a) != 4 or any(x not in (-1, 0, 1) for x in a)
                        or b not in (-1, 0, 1) or c not in (-1, 0, 1) for a, b, c in pairs):
        raise ValueError("Expected paired differences on four tasks and two controls")
    by_group = np.array([sum(a) for a, _, _ in pairs], dtype=int)
    random = np.random.default_rng(20261225)
    sample = random.choice(by_group, size=(20000, len(pairs))).mean(axis=1) / 4
    low, high = np.percentile(sample, (2.5, 97.5))
    delta = float(by_group.mean()) / 4
    direct = sum(b for _, b, _ in pairs)
    absent = sum(c for _, _, c in pairs)
    return dict(packs=len(pairs), delta_pp=round(100 * delta, 3),
                interval_pp=[round(float(x) * 100, 3) for x in (low, high)],
                direct_net=direct, absent_net=absent,
                pass_primary=bool(len(pairs) >= 10 and delta >= 0.08 and low > 0
                                  and min(direct, absent, direct + absent) >= -1))


def describe(items, limit):
    eligible, inputs, questions, labels = assemble(items, limit)
    return dict(eligible=eligible, packs=len(inputs), dialogues=sum(map(len, inputs.values())),
                turns=sum(len(row["turns"]) for group in inputs.values() for row in group),
                categories=dict(Counter(label["kind"] for row in labels.values() for label in row)),
                hashes=dict(inputs=fingerprint(inputs), questions=fingerprint(questions), labels=fingerprint(labels)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--split", required=True, choices=ARCHIVES)
    args = parser.parse_args()
    report = describe(_read(args.archive, args.split), 4 if args.split == "val" else 16)
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
