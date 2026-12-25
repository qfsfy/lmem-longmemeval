"""Local-only CrossWOZ sampling for the structured retrieval study.

This is a derived task, not the official CrossWOZ benchmark. Never supply the
annotation view, stable sample keys, or other questions to a writer or reader.
"""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, localcontext
from hashlib import sha256
import io
import itertools
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

if __package__:
    from .benchmark_zh_recovery import TRAIN_SHA256, UNITS, _targets, fingerprint
else:
    from benchmark_zh_recovery import TRAIN_SHA256, UNITS, _targets, fingerprint

ARCHIVES = {
    "val": "b2b717990f6f0a1c98daaf5dc465e61d42f7de69c0d31e88e674275b1f34c94c",
    "test": "e57703894995211bba8638f130dc7df81e8992b71f3c05c10022ad23d6ca5310",
}


def _order(obj):
    return fingerprint(["episode-retrieval-20261225", obj])


def _read(path, split):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != (TRAIN_SHA256 if split == "train" else ARCHIVES[split]):
        raise ValueError("Wrong split or revision of the CrossWOZ archive")
    with ZipFile(io.BytesIO(data)) as archive:
        return json.loads(archive.read(split + ".json"))


def _fold(value):
    return "".join(unicodedata.normalize("NFKC", value).casefold().split())


def _alias(value):
    return _fold(value).rstrip("。.!")


def transcript(messages):
    """Match role and utterance sequences even with punctuation and case changes."""
    return fingerprint([[m["role"] in ("usr", "user"), "".join(
        c for c in _fold(m["content"]) if c.isalnum())] for m in messages])


def _fmt(x):
    # Decimal.normalize() rounds to the active context before trimming zeros.
    text = format(Decimal(x), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _norm(value):
    name = _alias(value)
    if re.fullmatch(r"(?:\d+(?:\.\d+)?|\.\d+)", name):
        return _fmt(name)
    return name


def _contains(text, value, numeric):
    if not numeric:
        return _alias(value) in _fold(text)
    return any(_fmt(m.group()) == _fmt(value)
               for m in re.finditer(r"(?<![\d.])(?:\d+(?:\.\d+)?|\.\d+)(?!\d|\.\d)", _fold(text)))


def _shortcuts(messages, a, b):
    """Conservative diagnostic only. A match does not prove use of a shortcut."""
    subject = _alias(a[1][0])
    by_turn = [(subject in _fold(m["content"]), _contains(m["content"], b[1][0], b[4] in UNITS))
               for m in messages]
    return dict(turn=any(x and y for x, y in by_turn),
                exchange=any((x or u) and (y or v) for (x, y), (u, v)
                             in zip(by_turn[::2], by_turn[1::2], strict=True)),
                subject_in_reply=by_turn[b[2]][0], target_in_subject_turn=by_turn[a[2]][1])


def _pairs(messages, *, frozen=False):
    """A named subject, and a different domain on a different assistant turn."""
    for a, b in itertools.permutations(_targets(messages), 2):
        if a[4] != "名称" or a[3] == b[3] or a[2] == b[2]:
            continue
        if not (b[4] == "名称" or b[4] in UNITS):
            continue
        name = str if frozen else _alias
        left, right = name(a[1][0]), name(b[1][0])
        if right in left or left in right:
            continue
        if b[4] == "名称" and right in name(messages[a[2]]["content"]):
            continue
        if not frozen and (_shortcuts(messages, a, b)["exchange"] or any(
                _contains(_link(a[1][0], b[3], b[4], form), b[1][0], b[4] in UNITS)
                for form in range(4))):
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


def _difference(x, y):
    with localcontext() as ctx:
        # _targets only produces unsigned strings in fixed-point notation.
        ctx.prec = max(ctx.prec, len(x) + len(y) + 2)
        return _fmt(abs(Decimal(x) - Decimal(y)))


def _composition(left, right, a, b):
    if a[4] in UNITS:
        query = (f"你分别聊起{left}和{right}的那两次，告诉我的{a[3]}{a[4]}相差多少{UNITS[a[4]]}？"
                 "只填差值的绝对数。")
        return query, _difference(a[1][0], b[1][0])
    query = (f"你和我聊过{left}，也聊过{right}。这两次对话里，你给出的{a[3]}名称分别是什么？"
             "按我提问的顺序写出两个全名，用顿号隔开。")
    return query, a[1][0] + "、" + b[1][0]


def _composition_echo(query, answer, targets):
    measured = targets[0][4] in UNITS
    return (any(_contains(query, b[1][0], measured) for b in targets)
            or measured and _contains(query, answer, True))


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
    put("composition", *_composition(left, right, a, b), both)

    if direct is not None:
        i, entity, term = direct
        put("direct", f"你介绍的{entity[1][0]}的{term[4]}是多少{UNITS[term[4]]}？只填数字。",
            term[1][0], [(i, term[2])])
    else:
        t = names[2]
        put("direct", f"{dates[2]}那天你提到的{t[3]}名称是什么？只填完整名称。", t[1][0], [(2, t[2])])
    put("absent", _link(missing, values[2][3], values[2][4], int(key[0], 16) % 4), "", [])
    return sorted(rows, key=lambda r: _order([key, r[0]]))


def _diagnose(items, group, probes, missing):
    """Never expose these local diagnostics in writer or reader inputs."""
    sources = [items[k]["messages"] for k, _ in group]
    spoken = [_fold("\n".join(m["content"] for m in messages)) for messages in sources]
    links = {label["refs"][0][0]: q for q, label in probes if label["kind"] == "association"}
    composition = next((q, label["answer"]) for q, label in probes if label["kind"] == "composition")
    edges = []
    for i, (_, (a, b)) in enumerate(group):
        subject = _alias(a[1][0])
        edges.append(dict(**_shortcuts(sources[i], a, b),
                          collision=any(subject in text for j, text in enumerate(spoken) if j != i),
                          echo=_contains(links[i], b[1][0], b[4] in UNITS)))
    targets = [b for _, (_, b) in group[:2]]
    composition_echo = _composition_echo(*composition, targets)
    return dict(edges=edges, composition_echo=composition_echo, missing=fingerprint(_alias(missing)),
                absent_hit=any(_alias(missing) in text for text in spoken))


def diagnostics(audit):
    edges = [e for data in audit.values() for e in data["edges"]]
    absent = Counter(data["missing"] for data in audit.values())
    keys = ("turn", "exchange", "subject_in_reply", "target_in_subject_turn", "collision", "echo")
    return dict(associations=len(edges), counts={k: sum(e[k] for e in edges) for k in keys},
                composition_echo=sum(data["composition_echo"] for data in audit.values()),
                absent_hits=sum(data["absent_hit"] for data in audit.values()),
                distinct_absent=len(absent), max_absent_frequency=max(absent.values(), default=0))


def assemble(items, limit, *, frozen=False, excluded=(), audit=None):
    """Pack three disjoint dialogues. Frozen mode only reproduces the original study."""
    if limit < 1:
        raise ValueError("Positive sample size required")
    if frozen and excluded:
        raise ValueError("Frozen sampling does not permit changes to the input pool")
    name = str if frozen else _alias
    value = str if frozen else _norm
    spoken = {k: (str if frozen else _fold)("\n".join(m["content"] for m in r["messages"]))
              for k, r in items.items()}
    available = {}
    seen = set(excluded)
    for k in sorted(items, key=_order):
        messages = items[k]["messages"]
        signature = spoken[k] if frozen else transcript(messages)
        if signature in seen:
            continue
        seen.add(signature)
        choices = sorted(_pairs(messages, frozen=frozen), key=lambda pair: _order([k, pair]))
        if choices:
            available[k] = choices
    names_pool = sorted({a[1][0] for opts in available.values() for a, _ in opts}, key=_order)
    eligible = len(available)
    inputs, questions, labels = {}, {}, {}
    controls = set()

    def fits(part):
        return all(name(a[1][0]) not in spoken[j] for k, (a, _) in part for j, _ in part if j != k)

    def candidates():
        for k, options in available.items():
            for a, b in options:
                for j, others in available.items():
                    if j == k or name(a[1][0]) in spoken[j]:
                        continue
                    for c, e in others:
                        if b[3:] != e[3:] or value(b[1][0]) == value(e[1][0]) or name(c[1][0]) in spoken[k]:
                            continue
                        pair = [(k, (a, b)), (j, (c, e))]
                        if not frozen and _composition_echo(
                                *_composition(a[1][0], c[1][0], b, e), (b, e)):
                            continue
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
                          if a[4] == "名称" and b[4] in UNITS and a[3] == b[3]
                          and name(b[1][0]) not in name(a[1][0])
                          and (frozen or not _contains(a[1][0], b[1][0], True))
                          and all(name(a[1][0]) not in spoken[o] for o in keys if o != k))
        missing = next((v for v in names_pool if name(v) not in controls
                        and all(name(v) not in spoken[o] for o in keys)), None)
        if not missing:
            if frozen:
                raise ValueError("Cannot construct a missing-entity control")
            break
        if not frozen:
            controls.add(name(missing))
        probes = _questions(entities, values, min(direct, key=_order, default=None), missing, uid, dates)
        if audit is not None:
            audit[uid] = _diagnose(items, group, probes, missing)
        inputs[uid] = input_rows
        questions[uid] = [q for q, _ in probes]
        labels[uid] = [r for _, r in probes]
        for k in keys:
            del available[k]
    return eligible, inputs, questions, labels


def exact_score(hypothesis, target, *, abstained=False):
    """No substring credit. Only an explicit abstention earns the missing-item point."""
    if type(abstained) is not bool or not isinstance(target, str) or not isinstance(hypothesis, str):
        return False
    if not target:
        return abstained
    if abstained:
        return False
    return bool(_alias(target)) and _norm(hypothesis) == _norm(target)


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


def sensitivity(audit, scores):
    """Post-hoc diagnostic, never a new gate.

    Each score pack holds (base, candidate) for sessions 0, 1, 2 and the joint
    question, in that order. Resample the original packs for every subset.
    """
    import numpy as np

    if not audit or set(audit) != set(scores):
        raise ValueError("Expected the original packs including excluded questions")
    paired = np.asarray([scores[k] for k in audit])
    if paired.shape != (len(audit), 4, 2) or not np.isin(paired, [0, 1]).all():
        raise ValueError("Expected four binary score pairs per pack")
    paired = paired.astype(int)
    samples = np.random.default_rng(20261225).integers(len(audit), size=(20000, len(audit)))

    def summarize(mask):
        left, right = (paired[:, :, i] * mask for i in (0, 1))
        diff = right - left
        counts = mask.sum(axis=1)
        n = int(counts.sum())
        row = dict(n=n, packs=int(np.count_nonzero(counts)), base_ok=int(left.sum()), new_ok=int(right.sum()),
                   gained=int((diff > 0).sum()), lost=int((diff < 0).sum()))
        if n:
            den = counts[samples].sum(axis=1)
            num = diff.sum(axis=1)[samples].sum(axis=1)
            draws = num[den > 0] / den[den > 0]
            row.update(delta_pp=round(int(diff.sum()) * 100 / n, 3), draws=len(draws),
                       interval_pp=[round(float(x) * 100, 3) for x in np.percentile(draws, [2.5, 97.5])])
        return row

    def parts(mask):
        return dict(primary=summarize(mask), association=summarize(mask & [1, 1, 1, 0]),
                    composition=summarize(mask & [0, 0, 0, 1]))

    result = {"all": parts(np.ones(paired.shape[:2], dtype=bool))}
    for key in ("turn", "exchange"):
        masks = []
        for info in audit.values():
            valid = [not (e[key] or e["collision"] or e["echo"]) for e in info["edges"]]
            masks.append([*valid, valid[0] and valid[1] and not info["composition_echo"]])
        select = np.asarray(masks)
        result["no_" + key] = parts(select)
        result["omitted_" + key] = parts(~select)
    return result


def describe(items, limit, *, frozen=False, excluded=()):
    audit = {}
    eligible, inputs, questions, labels = assemble(items, limit, frozen=frozen, excluded=excluded, audit=audit)
    return dict(eligible=eligible, packs=len(inputs), dialogues=sum(map(len, inputs.values())),
                frozen=frozen, excluded_pool_size=len(excluded), checks=diagnostics(audit),
                turns=sum(len(row["turns"]) for group in inputs.values() for row in group),
                categories=dict(Counter(label["kind"] for row in labels.values() for label in row)),
                hashes=dict(inputs=fingerprint(inputs), questions=fingerprint(questions), labels=fingerprint(labels)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--split", required=True, choices=ARCHIVES)
    parser.add_argument("--frozen-20261225", action="store_true",
                        help="Reproduce the 2026-12-25 sample without changing its membership")
    parser.add_argument("--exclude-train", type=Path, help="Exclude transcripts from pinned train.zip")
    parser.add_argument("--exclude-val", type=Path, help="Exclude transcripts from pinned val.zip")
    args = parser.parse_args()
    if args.exclude_val and args.split == "val":
        parser.error("Cannot exclude the selected split")
    if args.frozen_20261225 and (args.exclude_val or args.exclude_train):
        parser.error("Cannot resample the frozen experiment")
    excluded = {transcript(row["messages"]) for split, path in
                (("train", args.exclude_train), ("val", args.exclude_val)) if path
                for row in _read(path, split).values()}
    report = describe(_read(args.archive, args.split), 4 if args.split == "val" else 16,
                      frozen=args.frozen_20261225, excluded=excluded)
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
