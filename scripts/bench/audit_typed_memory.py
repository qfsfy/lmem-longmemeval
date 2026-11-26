"""Audit evidence changes and identical-prompt sensitivity in a typed memory run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from systems.three_arm import mcnemar_exact_p


def initial_prompt(side):
    return next(((call["sha256"], call.get("system_sha256")) for call in side["calls"]
                 if call["task"] == "generate" and call["reader_stage"] == "initial"), None)


def passing_pairs(pairs):
    gains = sum(typed and not baseline for baseline, typed in pairs)
    losses = sum(baseline and not typed for baseline, typed in pairs)
    return {"baseline": sum(baseline for baseline, _ in pairs),
            "typed": sum(typed for _, typed in pairs), "gains": gains, "losses": losses,
            "mcnemar_exact_p": mcnemar_exact_p(gains, losses)}


def compare(rows, judged):
    pairs = [(r["arms"]["baseline"], r["arms"]["typed"]) for r in rows]
    prompt_matches = [initial_prompt(a) is not None and initial_prompt(a) == initial_prompt(b)
                      for a, b in pairs]
    result = {
        "n": len(pairs), "same_initial_prompt": sum(prompt_matches),
        "both_without_initial_prompt": sum(initial_prompt(a) is None and initial_prompt(b) is None
                                          for a, b in pairs),
        "different_final_evidence_order_or_membership": sum(a["evidence"] != b["evidence"] for a, b in pairs),
        "different_final_evidence_membership": sum({x["id"] for x in a["evidence"]}
                                                   != {x["id"] for x in b["evidence"]} for a, b in pairs),
    }
    if judged:
        raw = [(a["direct_pass"], b["direct_pass"]) for a, b in pairs]
        adjusted = [(baseline, baseline if match else typed)
                    for (baseline, typed), match in zip(raw, prompt_matches, strict=True)]
        result.update(
            measured=passing_pairs(raw), identical_prompt_sensitivity=passing_pairs(adjusted),
            same_initial_prompt_different_answer=sum(match and a["hypothesis"] != b["hypothesis"]
                                                     for (a, b), match in zip(pairs, prompt_matches, strict=True)),
            identical_answer_different_judgment=sum(a["hypothesis"] == b["hypothesis"] and
                                                    a["local_judge"] != b["local_judge"] for a, b in pairs),
            same_initial_prompt_with_pass_flip=[r["question_id"] for r, (a, b), match in
                                               zip(rows, raw, prompt_matches, strict=True) if match and a != b],
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = (args.run / "manifest.json").read_bytes()
    config = json.loads(manifest)
    if config["mode"] not in {"typed-structure", "typed-full"}:
        raise ValueError("Expected a paired typed memory run")
    raw = (args.run / "records.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if [r["question_id"] for r in rows] != config["question_ids"]:
        raise ValueError("Run does not contain the complete ordered question set")
    groups = {"all": rows, "answerable": [r for r in rows if not r["is_abs"]],
              "abstention": [r for r in rows if r["is_abs"]]}
    for kind in sorted({r["question_type"] for r in rows}):
        groups[kind] = [r for r in rows if r["question_type"] == kind]
    report = {
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "records_sha256": hashlib.sha256(raw).hexdigest(),
        "sensitivity_rule": "Use the baseline answer and judgment for both arms when the initial generation prompt hashes match.",
        "groups": {name: compare(group, config["mode"] == "typed-full") for name, group in groups.items()},
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["groups"]["all"]))


if __name__ == "__main__":
    main()
