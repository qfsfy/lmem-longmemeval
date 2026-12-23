"""Offline checks for the source-free Chinese experiment and its public aggregates."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

import pytest

from scripts.benchmark_zh_recovery import (
    TRAIN_SHA256, _check_quantities, choose_examples, paired_counts, quantity_report, sample_report, score_triples,
)

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = "docs/evidence/zh-recovery-20261223/summary.json"


def _unique(rows):
    assert len(dict(rows)) == len(rows)
    return dict(rows)


@pytest.fixture(scope="module")
def data():
    return json.loads((ROOT / PUBLIC).read_bytes(), object_pairs_hook=_unique)


def test_aggregate_contains_only_counts_and_fingerprints(data):
    def check(node):
        if isinstance(node, dict):
            for key, value in node.items():
                assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", key)
                assert key.lower() not in {"question", "expected", "prompt", "content", "quote", "raw",
                                           "api_key", "password", "authorization", "source_messages"}
                check(value)
        elif isinstance(node, list):
            assert len(node) <= 3
            for item in node:
                check(item)
        elif isinstance(node, str):
            assert re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", node)
        else:
            assert isinstance(node, (int, float)) and math.isfinite(node)

    check(data)
    assert data["pins"]["cross_train"] == TRAIN_SHA256
    assert data["versions"]["main"]["commit"].startswith("87bc1e2")
    assert data["versions"]["separate"]["flags"] == {"recover_zh_replies": True, "link_zh_states": False}
    assert data["selected_state_extension"] is False
    assert (ROOT / "docs/中文事实补抽与事件历史.md").is_file()


def test_public_sources_belong_to_both_archives():
    from scripts.build_release import source_files

    manifest = (ROOT / "MANIFEST.in").read_text("utf-8")
    files = {p.as_posix() for p in source_files(ROOT)}
    for p in [PUBLIC, "scripts/benchmark_zh_recovery.py", "docs/中文事实补抽与事件历史.md",
              "tests/test_zh_event_history.py", "tests/test_zh_recovery.py", "tests/test_zh_recovery_report.py"]:
        assert p in manifest.split() and p in files
    assert {f for f in files if f.startswith("docs/evidence/zh-recovery-")} == {PUBLIC}


def _dialogue():
    def pair(domain, name, value):
        return [dict(role="usr", content="请介绍一下。", dialog_act=[]),
                dict(role="sys", content="查到的是" + value, dialog_act=[["Inform", domain, name, value]])]

    return dict(messages=pair("酒店", "价格", "209元") + pair("景点", "名称", "云杉园")
                + pair("酒店", "酒店类型", "经济型"))


def test_sampler_is_order_independent_and_splits_on_dialogues():
    population = {str(n): _dialogue() for n in range(8)}
    population["0"]["messages"][1]["content"] = "1209元"
    population["1"]["messages"][2]["content"] = "123456789"
    population["2"]["messages"][3]["dialog_act"].append(["Recommend", "景点", "名称", "云杉园"])
    first = choose_examples(population, 3)
    assert first == choose_examples(dict(reversed(list(population.items()))), 3)
    count, inputs, questions, labels = first
    assert count == 5 and len(inputs) == 3
    assert inputs.keys() == questions.keys() == labels.keys()
    other = choose_examples(population, 2, offset=3)[1]
    assert len(other) == 2 and not inputs.keys() & other.keys()
    assert all(set(t) == {"content", "role"} for w in inputs.values() for t in w[0]["turns"])
    assert all(len(questions[k]) == len(labels[k]["y"]) == 3 for k in inputs)
    assert not any("209" in q for qs in questions.values() for q in qs)
    with pytest.raises(ValueError):
        choose_examples(population, offset=-1)


def test_unrecognized_archive_rejected_before_unpacking(tmp_path):
    path = tmp_path / "input.zip"
    path.write_bytes(b"unreviewed")
    with pytest.raises(ValueError, match="Unexpected CrossWOZ"):
        sample_report(path)
    with pytest.raises(ValueError, match="Unexpected CrossWOZ"):
        quantity_report(path)


def test_unit_controls_pair_each_reference_with_both_incompatible_candidates():
    _, block, _, targets = choose_examples({"one": _dialogue(), "two": _dialogue()})
    report = _check_quantities(block, targets)
    assert report["count"] == 2
    assert report["after"] == {"reference": {"n": 2, "accepted": 2},
                               "label": {"n": 2, "accepted": 0}, "unit": {"n": 2, "accepted": 0}}
    assert "209元" not in str(report)
    uid = next(iter(block))
    block[uid][0]["turns"][1]["content"] = "尚未定价"
    with pytest.raises(ValueError, match="Reference is missing"):
        _check_quantities(block, targets)


def test_scoring_preserves_every_answer_and_bootstraps_whole_dialogues():
    ref = {"key": {"y": [["19.0", "19"], ["花坛"], ["?"]]}}
    assert score_triples({"key": ["１９", "花坛。", "?"]}, ref) == [[1, 1, 1]]
    assert score_triples({"key": ["219", "", "花坛"]}, ref) == [[0, 0, 0]]
    for bad in [{}, {"key": ["19"]}, {"other": ["19", "花坛", "?"]}]:
        with pytest.raises(ValueError):
            score_triples(bad, ref)
    with pytest.raises(ValueError):
        paired_counts([[1, 0, 2]], [[0, 0, 1]])
    assert paired_counts([[1, 1, 0]], [[1, 0, 1]]) == {
        "wins": 1, "losses": 1, "paired_pp": 0, "interval": [0, 0]}


def test_independent_arms_and_event_gate(data):
    for block, n in [("initial", 48), ("transfer", 16)]:
        x = data["crosswoz"][block]
        assert (x["sampled"], x["tasks"]) == (n, 3 * n)
    for name, total in [("cross", 144), ("unseen", 72)]:
        rows = data["independent"][name]
        for arm in rows.values():
            s = arm["score"]
            assert total == s["total"] == sum(x["total"] for x in s["strata"].values())
            assert s["correct"] == sum(x["correct"] for x in s["strata"].values())
            assert s["correct"] == rows["main"]["score"]["correct"] + s["paired"]["wins"] - s["paired"]["losses"]
            assert arm["audit"]["history_altered"] == 0
        assert rows["main"]["answers_sha"] == rows["statesOnly"]["answers_sha"]
        assert rows["repairOnly"]["answers_sha"] == rows["jointA"]["answers_sha"]
    transfer = data["transfer"]
    assert transfer["separate"]["correct"] == transfer["main"]["correct"] == 39
    assert transfer["separate"]["audit"]["shown"] == 0
    a, b = [data["transitions"][k]["all"] for k in ("zhfinal", "followup")]
    diff = data["binding"]
    assert a["questions"] == b["questions"] == 144
    assert b["links"] - a["links"] == diff["new_links"]
    assert b["wrong_active"] - a["wrong_active"] == diff["new_wrong"] - diff["old_wrong_fixed"]
    assert diff["new_wrong"] > 0


@pytest.mark.parametrize("lang,n", [("zh", 330), ("en", 500)])
@pytest.mark.parametrize("arm", ["zhfinal", "separate", "strict"])
def test_full_paired_grades_and_source_removal(data, lang, n, arm):
    row = data[lang][arm]
    x, categories = row["paired"], row["by_group"]
    a, b = ("strictmain", "strictnext") if arm == "strict" else ("main", arm)
    assert x["n"] == n == categories["all"]["n"]
    for k in ("n", a, b):
        assert categories["all"][k] == sum(y[k] for g, y in categories.items() if g != "all")
    for k in (a, b):
        assert x[k]["correct"] == categories["all"][k]
    assert x[b]["correct"] == x[a]["correct"] + x["wins"] - x["losses"]
    assert x["pp"] == round(100 * (x["wins"] - x["losses"]) / n, 2)
    assert x["wins"] + x["losses"] <= x["changed_answers"] <= x["changed_requests"] <= n
    if lang == "en":
        assert x["changed_requests"] == 0 and x[b]["correct"] == 424
    if arm == "strict":
        for k in (a, b):
            t = row["summary"][k]["exclusions"]
            assert t["questions"] == n and t["original"] - t["kept"] == t["excluded"]
            assert t["raw_remaining"] == t["empty"] == 0 and t["affected"] > 0
        assert row["summary"][a]["exclusions"]["excluded"] == row["summary"][b]["exclusions"]["excluded"]
    else:
        for k in (a, b):
            s = data[lang][k]["summary"]
            assert s["write"]["source_remaining"] == s["write"]["guard_flags"] == 0
            assert s["voters"]["correct"] == x[k]["correct"]
            assert s["answer"]["questions"] == n
        if lang == "zh":
            swap = row["swap"]
            assert swap["calibrated"] == swap["controls"] == 32
            assert swap["summary"]["unique_pairs"] == x["changed_answers"]
    if arm != "zhfinal":
        norm = row["normalized"] if arm == "strict" else data[lang]["normalized"]
        assert all(norm[k] == n for k in ("cards", "candidates", "lexical", "normal_final", "rrf", "dense_order"))
        assert norm["wire"] == n - x["changed_requests"]


def test_usage_reconciles_new_calls_with_replay(data):
    for phase in ("development", "formal", "stress"):
        cost = data["cost"][phase]
        assert cost["write"] + cost["read"] == cost["tokens"]
    totals = {"write": 0, "read": 0, "stress": 0}
    for lang in ("zh", "en"):
        replay = data["capacity_check"]["replay"][lang]
        s = data[lang]["separate"]["summary"]
        assert replay["write_requests"] == s["write"]["writes"]
        assert replay["writes"] == s["write"]["sessions"]
        assert replay["same_packets"] == s["answer"]["questions"]
        assert replay["source_remaining"] == replay["uncached"] == 0
        for a in ("separate", "zhfinal"):
            s = data[lang][a]["summary"]
            totals["write"] += s["write"]["actual_write_tokens"]
            totals["read"] += s["answer"]["actual_tokens"]
        for s in data[lang]["strict"]["summary"].values():
            totals["stress"] += s["answers"]["actual_tokens"]
    assert data["cost"]["formal"]["write"] == totals["write"]
    assert data["cost"]["formal"]["read"] == totals["read"]
    assert data["cost"]["stress"]["tokens"] == totals["stress"]
    assert totals["stress"] < 350000 and data["cost"]["development"]["tokens"] < 785000


def test_after_conflict_check_only_disputed_lookups_are_withheld(data):
    history = data["history_check"]
    assert not history["signed"]["accepted"] and history["uncertain"]["accepted"]
    fixed = 0
    for part, n in [("check", 144), ("post", 36)]:
        trial = history["uncertain"][part]
        delta = trial["comparison"]
        base, current = [trial["summary"][k] for k in ("capfix", "conflictCheck")]
        assert base == history["signed"][part]["summary"]["capfix"]
        assert n == current["questions"] == base["questions"] == delta["n"]
        assert n == 9 * delta["controls"]
        assert not any(delta[k] for k in ("new_wrong", "lost_correct", "conflictCheck_false",
                                          "changed", "control_changes", "wins", "losses"))
        assert all(base[k] == current[k] for k in ("links", "correct", "correct_active", "seen"))
        assert base["wrong_active"] - current["wrong_active"] == delta["fixed"]
        fixed += delta["fixed"]
    assert fixed == 1


def test_runtime_replay_compares_each_configuration_to_its_own_reference(data):
    checks = data["runtime_replay"]["checks"]
    assert not checks["defaultverify"]["flags"]
    assert checks["jointverify"]["flags"] == {"recover_zh_replies": True, "link_zh_states": True}
    for mode in ("strictverify", "finalarm"):
        assert checks[mode]["flags"] == data["versions"]["separate"]["flags"]
    for name, check in checks.items():
        for lang, n in [("zh", 330), ("en", 500)]:
            result = check["matching"][lang]
            assert result["same_packets"] == n and result["uncached"] == 0
            if name == "strictverify":
                assert result["kept"] == data[lang]["strict"]["summary"]["strictnext"]["exclusions"]["kept"]
                continue
            version = "main" if name == "defaultverify" else "separate"
            write = data[lang][version]["summary"]["write"]
            assert write["card_appearances"] == result["card_appearances"]
            assert write["writes"] == result["write_requests"]
            assert result["source_remaining"] == 0


def test_amount_guard_counts_reference_losses_as_well_as_wrong_admissions(data):
    x = data["quantity_check"]
    assert x["accepted"] and x["calls_before_acceptance"] == 0
    assert x["post_tokens"] == 506
    for key in ("before", "after"):
        trial = x[key]
        assert trial["positive"] == 1200 and trial["count"] == 2540
        assert trial["ok"] + trial["false"] == trial["count"]
    assert x["after"]["false"] == 0
    assert x["natural"]["count"] + 48 + 16 == data["crosswoz"]["eligible"]
    for name, handle, n in (("natural", "reference", 545), ("mixed", "valid", 192)):
        group = x[name]
        a, b = group["before"], group["after"]
        assert set(a) == set(b) and all(r["n"] == n for r in [*a.values(), *b.values()])
        assert b[handle]["accepted"] == a[handle]["accepted"] + group["gained"] - group["lost"]
        assert group["new_errors"] == 0 and group["lost"] <= 0.05 * a[handle]["accepted"]
        misplaced = sum(v["accepted"] for k, v in a.items() if k != handle)
        remaining = sum(v["accepted"] for k, v in b.items() if k != handle)
        assert group["removed"] == misplaced - remaining and remaining <= misplaced * .1


def test_amount_guard_replay_retains_scores_on_independent_and_bilingual_sets(data):
    x = data["quantity_check"]
    assert x["qa"]["check"] + x["qa"]["post"] == 180
    for key in ("cross", "unseen"):
        current = x["qa"][key]
        old = data["independent"][key]["repairOnly"]["score"]
        assert current["same_votes"] and current["correct"] == old["correct"]
        assert current["total"] == old["total"] and current["paired"] == old["paired"]
    assert x["qa"]["transfer"]["correct"] == data["transfer"]["separate"]["correct"]
    assert set(x["offline"]) == set(data["runtime_replay"]["checks"])
    for group in x["offline"].values():
        assert group == {"zh": 330, "en": 500, "new_requests": 0}


def test_parallel_history_distinguishes_simulation_from_the_unchanged_model_replay(data):
    experiment = data["parallel_history"]
    before, after = experiment["before"], experiment["after"]
    for group in (before, after):
        assert group["change"] + group["correction"] == 288
        assert group["views"] == 1440 and group["parallel_views"] == 576
        assert group["controls"] == 360
        assert not any(group[key] for key in ("unexpected", "false_links", "single_marked"))
    assert before["matched"] == 1008 and after["matched"] == after["views"]
    assert after["all_views_matched"] == 288 and after["marked"] == after["parallel_views"]
    assert experiment["unchanged_views"] == 180
    assert experiment["replay"] == data["runtime_replay"]["checks"]["jointverify"]["matching"]


def test_name_resolution_keeps_independently_mentioned_names_and_bilingual_requests(data):
    check = data["name_check"]
    before, after = check["before"], check["after"]
    for row in (before, after):
        kinds = ("single", "both", "cross", "missing")
        assert sum(row[k] for k in kinds) == row["cases"] == 2160
        assert sum(row[k + "_pass"] for k in kinds) == row["exact"]
        assert not row["missing_wanted"]
    assert before["exact"] + before["unrelated"] == after["exact"] == after["cases"]
    assert before["unrelated"] > 0 and not after["unrelated"]
    assert check["replay"] == {k: v["matching"] for k, v in data["runtime_replay"]["checks"].items()}


def test_literal_coverage_uses_only_answerable_questions_and_reports_dropped_matches(data):
    groups = data["name_check"]["delivery"]
    for name in ("cross", "unseen"):
        g = groups[name]
        assert g["questions"] == g["same_normal"] == g["same_candidates"] == 3 * g["worlds"]
        assert g["questions"] == g["valid"] + g.get("unanswerable", 0)
        assert g["gain"] <= g["extra_hit"] <= g["visible"] <= g["has_extra"] == g["with_data"] * 3
        assert g["mentioned"] + g["gain"] - g["lost"] == g["after"]
        assert g["after"] <= g["with_all_extras"] <= g["all_stored"] <= g["valid"]
    totals = {k: sum(g[k] for g in groups.values()) for k in ("valid", "mentioned", "after", "lost")}
    assert totals == {"valid": 206, "mentioned": 167, "after": 170, "lost": 0}
