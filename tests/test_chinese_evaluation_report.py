"""Check the archived aggregates without downloading a dataset or calling a model."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re

import pytest


FILE = Path(__file__).resolve().parents[1] / "docs/evidence/zh-context-20261222/summary.json"


@pytest.fixture(scope="module")
def report():
    def unpack(rows):
        assert len(rows) == len(dict(rows))
        return dict(rows)

    return json.loads(FILE.read_bytes(), object_pairs_hook=unpack)


def test_only_aggregate_counts_statistics_and_digests(report):
    def check(node):
        if isinstance(node, dict):
            for key, value in node.items():
                assert re.fullmatch(r"[a-zA-Z0-9_./-]{1,68}", key)
                assert key.casefold() not in {
                    "question", "prompt", "quote", "transcript", "source_messages", "api_key", "password",
                    "token", "authorization", "answer_text", "payload", "content", "expected", "hypothesis",
                }
                check(value)
        elif isinstance(node, list):
            for x in node:
                check(x)
        elif isinstance(node, str):
            assert re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", node)
        else:
            assert type(node) in (float, int) and math.isfinite(node)

    check(report)
    assert report["main"] != report["candidate"]
    assert report["code"]["main"] != report["code"]["candidate"]
    assert report["version"] == 1


def check_pair(group, arm="final"):
    n = group["n"]
    assert 0 < group["clusters"] <= n
    a, b = group["main"], group[arm]
    for side in (a, b):
        assert 0 <= side["correct"] <= n
        assert abs(side["first"] - side["second"]) <= side["disputed"] <= n
        agreed = (side["first"] + side["second"] - side["disputed"]) / 2
        assert agreed.is_integer() and agreed <= side["correct"] <= agreed + side["disputed"]
    w, l = group["wins"], group["losses"]
    assert 0 <= w + l <= group["changed_answers"] <= group["changed_requests"] <= n
    assert b["correct"] - a["correct"] == w - l
    assert group["pp"] == round((w - l) * 100 / n, 2)
    probability = 2 * sum(math.comb(w + l, k) for k in range(min(w, l) + 1)) / (2 ** (w + l))
    assert group["p"] == round(min(1, probability), 7)
    lo, hi = group["cluster_ci"]
    assert -100 <= lo <= hi <= 100


def check_groups(groups, n):
    assert groups["all"]["n"] == n
    for g in groups.values():
        check_pair(g)
    parts = [g for name, g in groups.items() if name != "all"]
    for key in ("n", "wins", "losses", "changed_requests", "changed_answers"):
        assert sum(g[key] for g in parts) == groups["all"][key]
    for arm in ("main", "final"):
        assert sum(g[arm]["correct"] for g in parts) == groups["all"][arm]["correct"]


def check_order(data, n):
    counts = data["summary"]
    assert data["calibrated"] == data["controls"] == 32
    assert counts["unchanged"] + counts["unique_pairs"] == n == counts["n"]
    assert counts["reversed"] <= counts["discordant"] <= counts["shifted_grade"] <= counts["unique_pairs"]
    assert counts["stable_win"] + counts["stable_loss"] + counts["discordant"] <= counts["unique_pairs"]
    net = counts["first_delta"] + counts["second_delta"]
    assert data["pp"] == round(net * 50 / n, 2)


@pytest.mark.parametrize("mode,n,sessions", [("zh", 330, 499), ("loco", 240, 272), ("en", 500, 948), ("life", 58, 178)])
def test_paired_arithmetic_and_purged_writes(report, mode, n, sessions):
    result = report[mode]
    check_groups(result["groups"], n)
    for arm, side in result["arms"].items():
        writes, answers, voters = side["write"], side["answer"], side["voters"]
        assert writes["sessions"] == sessions == report["inputs"][mode]["sessions"]
        assert writes["source_remaining"] == writes["role_mismatch"] == writes["guard_flags"] == 0
        assert answers["questions"] == writes["reader_sets"] == n == report["inputs"][mode]["questions"]
        assert answers["generated"] == n
        assert 0 <= answers["limited"] <= n and 0 <= answers["abstained"] <= n
        assert voters["controls"] == voters["calibrated"]
        assert voters["correct"] == result["groups"]["all"][arm]["correct"]
        cost = side["measured"]["coding_plan"]
        assert cost.get("extract_tokens", 0) == writes["actual_write_tokens"]
        assert cost.get("generate_tokens", 0) == answers["actual_tokens"]
    if mode == "zh":
        check_groups(result["mixed"], n)
        check_order(result["read_only"]["swap_vs_final"], n)
        assert result["read_only"]["measured"]["embedding"]["texts"] == 0
    if mode != "en":
        check_order(result["swap"], n)
    if mode in ("zh", "loco"):
        literal = result["literal"]
        old, new = (literal["stats"][k]["all"] for k in ("main", "final"))
        changes = literal["change"]["final"]
        assert old["observed"] == new["observed"]
        assert changes["both"] + changes["lost"] == old["kept"]
        assert changes["both"] + changes["added"] == new["kept"]
    elif mode == "en":
        for field in ("cards", "candidates", "final", "request", "answer"):
            assert result["identical"][field] == n
        assert result["groups"]["all"]["changed_answers"] == 0
        for side in result["arms"].values():
            assert result["identical"]["write_requests"] == side["write"]["writes"]
        assert not result["arms"]["final"]["measured"]["coding_plan"]
        assert result["arms"]["final"]["measured"]["embedding"]["texts"] == 0


def test_independent_development_is_not_added_to_held_out_scores(report):
    dev = report["development"]
    for checks in dev["anchors"].values():
        assert checks["user"] + checks["assistant"] == checks["n"] == 138
        assert checks["user_ok"] + checks["assistant_ok"] == checks["passed"]
    for kind in ("direct", "mixed"):
        for g in dev[kind].values():
            assert g["n"] == 128
            check_pair(g, "candidate")
    for match in dev["position"].values():
        check_order(match, 128)
    for counts in report["synthetic"].values():
        assert sum(v["total"] for v in counts.values()) == 1784
        assert all(0 <= v["passed"] <= v["total"] for v in counts.values())


def test_followup_copy_change_did_not_change_any_replayed_cards(report):
    for mode in ("dev", "zh", "en", "loco", "life"):
        replay = report["notice"]["counts"][mode]
        assert replay.get("diff", 0) == 0
        assert replay["appearances"] >= replay["cards"] > 0
        assert replay["sessions"] == report["inputs"][mode]["sessions"]
        if mode != "dev":
            write = report[mode]["arms"]["final"]["write"]
            assert replay["cards"] == write["final_cards"]
            assert replay["wire"] == write["writes"]


def test_existing_card_checks_are_separate_from_qa(report):
    checks = report["prior_checks"]
    groups = {"single_zh": 45, "single_en": 12, "update_zh": 19, "update_en": 22}
    for group, size in groups.items():
        paired = checks["paired"]
        assert sum(paired.get(f"{group}_{k}", 0) for k in ("win", "loss", "same")) == size
        old, new, replay = (checks["results"][k][group] for k in ("main", "final", "notice"))
        assert old["cases"] == new["cases"] == replay["cases"] == size
        assert new["all_ok"] - old["all_ok"] == paired.get(group + "_win", 0) - paired.get(group + "_loss", 0)
        assert new["all_ok"] == replay["all_ok"] and replay.get("new_requests", 0) == 0
        for row in (old, new):
            assert sum(n for key, n in row.items() if key.startswith("status_")) == size
            if group.startswith("single_"):
                assert 0 <= row["kept"] <= row["positive"] == 2 * size
                assert 0 <= row["false"] <= row["negative"] == 24
            else:
                assert row["overwrites"] <= row["holds"] <= size
                for view in ("current", "history", "at"):
                    assert row["all_ok"] <= row[view] <= size


def test_mixed_grade_changes_are_counted_on_the_same_answers(report):
    zh = report["zh"]
    for arm in ("main", "final"):
        initial = zh["groups"]["all"][arm]["correct"]
        again = zh["mixed"]["all"][arm]["correct"]
        flips = zh["grade_flips"][arm]
        assert abs(again - initial) <= flips <= zh["groups"]["all"]["n"]
        assert (flips - (again - initial)) % 2 == 0


def test_later_supplements_keep_their_own_denominators(report):
    life = report["inputs"]["life"]
    assert life["questions"] == life["single"] + life["multiple"] == 58
    assert life["evidence"] + life["background"] == life["sessions"] == 178
    assert report["life"]["groups"]["all"]["clusters"] == life["users"] == 9
    assert "narrow" not in report["development"]["anchors"]
    later = report["later_development"]
    assert later["anchors"]["n"] == 138 and later["literal"]["observed"] == 32
    assert later["anchors"]["passed"] < later["thresholds"]["total"]


@pytest.mark.parametrize("mode", ["zh", "en"])
def test_reference_turn_coverage_is_a_paired_source_measure(report, mode):
    data = report[mode]
    changes = data["coverage_changes"]
    old, new = (data["coverage"][arm]["all"] for arm in ("main", "final"))
    assert old["goal"] == new["goal"]
    for row in (old, new):
        assert 0 <= row["fully_delivered"] <= row["questions"] == data["groups"]["all"]["n"]
        assert 0 <= row["delivered"] <= row["retrieved"] <= row["written"] <= row["goal"]
    for stage, field in (("written", "written"), ("candidate", "retrieved"), ("final", "delivered")):
        retained = changes[stage + "_retained"]
        assert retained + changes[stage + "_lost"] == old[field]
        assert retained + changes[stage + "_new"] == new[field]
