"""Recreate the Chinese dialogue sample and audit paired exact answers offline.

Input is the pinned CrossWOZ train archive. The CLI prints counts and file
fingerprints only. It does not extract files, call models or upload examples.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile


TRAIN_SHA256 = "b81f6a0845011bb4593d21dd58e2d76af4dd5d52e300ecc68cb8dee17ccc3cf8"
UNITS = {"人均消费": "元", "价格": "元", "评分": "分", "门票": "元", "游玩时间": "小时"}
CATEGORIES = {"名称", "酒店类型", "推荐菜"}
DOMAINS = {"景点", "餐馆", "酒店"}


def stable(value):
    return sha256(("lmem-dec23-external:v1:" + value).encode()).hexdigest()


def fingerprint(obj):
    value = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256((value + "\n").encode()).hexdigest()


def _targets(messages):
    if not 6 <= len(messages) <= 18 or any(
            m["role"] != ("usr", "sys")[i % 2] for i, m in enumerate(messages)):
        return []
    if any(re.search(r"\d{7}|@", m["content"]) or
           any(act[2] in {"电话", "车牌"} for act in m["dialog_act"]) for m in messages):
        return []
    groups = defaultdict(list)
    for i, message in enumerate(messages):
        if message["role"] != "sys":
            continue
        for action, domain, slot, value in message["dialog_act"]:
            if (action in {"Inform", "Recommend"} and domain in DOMAINS
                    and (slot in UNITS or slot in CATEGORIES)):
                groups[domain, slot].append((i, action, value.strip()))
    targets = []
    for (domain, slot), group in groups.items():
        if len(group) != 1:
            continue
        i, action, value = group[0]
        text = messages[i]["content"]
        if action != "Inform" or value not in text or value in {"无", "免费", "未知", ""}:
            continue
        if slot in UNITS:
            unit = UNITS[slot]
            match = re.fullmatch(r"(\d+(?:\.\d+)?)" + unit, value)
            if not match or not re.search(r"(?<![\d.])" + re.escape(value), text):
                continue
            answers = [match[1]]
            if "." in match[1] and float(match[1]).is_integer():
                answers.append(str(int(float(match[1]))))
            task = f"你当时给出的{domain}{slot}是多少{unit}？只填数字。"
        else:
            if not 2 <= len(value) <= 24 or re.search(r"[|、，；。]", value):
                continue
            answers = [value]
            task = f"你在那段对话里明确说出的{domain}的{slot}是什么？只填完整名称。"
        targets.append((task, answers, i, domain, slot))
    return targets


def choose_examples(items, limit=48, *, offset=0):
    """Pick at least two distinct turns and one measured value per dialogue."""
    if offset < 0 or limit < 1:
        raise ValueError("Expected nonnegative offset and positive limit")
    eligible = []
    for key in sorted(items, key=stable):
        choices = sorted(_targets(items[key]["messages"]), key=lambda t: stable(key + t[0]))
        if len(choices) < 3 or len({t[2] for t in choices}) < 2:
            continue
        measured = next((t for t in choices if t[4] in UNITS), None)
        if measured is None:
            continue
        second = next(t for t in choices if t[2] != measured[2])
        third = next(t for t in choices if t not in (measured, second))
        triple = sorted((measured, second, third), key=lambda t: stable(t[0] + key))
        eligible.append((key, triple))

    inputs, questions, references = {}, {}, {}
    for key, triple in eligible[offset:offset + limit]:
        uid = stable("cross|" + key)[:16]
        if uid in inputs:
            raise ValueError("Duplicate sample key")
        turns = [dict(role="user" if m["role"] == "usr" else "assistant", content=m["content"])
                 for m in items[key]["messages"]]
        inputs[uid] = [dict(day="2026-05-11", turns=turns)]
        questions[uid] = [t[0] for t in triple]
        references[uid] = dict(tag="public", y=[t[1] for t in triple], meta=[list(t[2:]) for t in triple])
    return len(eligible), inputs, questions, references


def sample_report(path):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != TRAIN_SHA256:
        raise ValueError("Unexpected CrossWOZ archive. See the pinned train.json.zip revision in the report.")
    with ZipFile(io.BytesIO(data)) as archive:
        items = json.loads(archive.read("train.json"))
    count, inputs, questions, labels = choose_examples(items)
    _, rest, tasks, answers = choose_examples(items, 16, offset=48)
    if len(inputs) != 48 or len(rest) != 16 or inputs.keys() & rest.keys():
        raise ValueError("Expected two disjoint sample blocks")

    def describe(block, prompts, refs):
        return dict(sampled=len(block), turns=sum(len(s[0]["turns"]) for s in block.values()),
                    tasks=sum(map(len, prompts.values())),
                    digests=dict(inputs=fingerprint(block), questions=fingerprint(prompts),
                                 labels=fingerprint(refs)))

    return dict(population=len(items), eligible=count, initial=describe(inputs, questions, labels),
                transfer=describe(rest, tasks, answers))


def normalize_answer(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split()).strip("。！.!,，'“”\"")


def score_triples(answers, references):
    """A missing, extra or malformed response cannot silently leave the denominator."""
    if set(answers) != set(references):
        raise ValueError("Inconsistent coverage")
    triples = []
    for key in sorted(references):
        result, expected = answers[key], references[key]["y"]
        if not isinstance(result, list) or len(result) != 3 or len(expected) != 3:
            raise ValueError("Expected three answers per dialogue")
        triples.append([int(normalize_answer(x) in map(normalize_answer, allowed))
                        for x, allowed in zip(result, expected, strict=True)])
    return triples


def paired_counts(base, candidate):
    """Bootstrap entire dialogues with all three answers preserved."""
    import numpy as np

    if not base or len(candidate) != len(base) or any(
            len(t) != 3 or any(x not in (0, 1) for x in t) for t in [*base, *candidate]):
        raise ValueError("Expected aligned binary triples")
    a = np.array(base, dtype=int)
    b = np.array(candidate, dtype=int)
    diff = (b - a).sum(axis=1)
    random = np.random.default_rng(20261223)
    draws = random.choice(diff, (20000, len(diff))).sum(axis=1) / len(diff) * 100 / 3
    return dict(wins=int((b > a).sum()), losses=int((b < a).sum()),
                paired_pp=round(int(diff.sum()) * 100 / len(diff) / 3, 2),
                interval=[round(float(v), 2) for v in np.percentile(draws, [2.5, 97.5])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local, unchanged CrossWOZ train.json.zip")
    args = parser.parse_args()
    print(json.dumps(sample_report(args.archive), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
