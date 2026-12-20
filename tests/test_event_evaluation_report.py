"""Audit only the public aggregates. No model, evaluation corpus or local receipts required."""

import json
import math
from pathlib import Path
import re

import pytest

REPORT = Path(__file__).resolve().parents[1] / "docs/evidence/event-frames-20261220/summary.json"


def unique_fields(rows):
    obj = dict(rows)
    assert len(rows) == len(obj), "Duplicate field in the evaluation report"
    return obj


@pytest.fixture(scope="module")
def metrics():
    return json.loads(REPORT.read_bytes(), object_pairs_hook=unique_fields)


def test_only_aggregate_values_and_digests_are_published(metrics):
    def check(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                assert re.fullmatch(r"[A-Za-z0-9_./-]{1,68}", key)
                assert key.lower() not in {"question", "prompt", "content", "raw", "hypothesis", "api_key",
                                           "authorization", "password", "source_messages", "transcript"}
                check(value)
        elif isinstance(obj, list):
            for value in obj:
                check(value)
        elif isinstance(obj, str):
            assert re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", obj)
        elif isinstance(obj, float):
            assert math.isfinite(obj)
        else:
            assert obj is None or isinstance(obj, int)

    check(metrics)


@pytest.mark.parametrize("name,parts", [
    ("oracle", ["single-session-user", "single-session-assistant", "single-session-preference",
                "temporal-reasoning", "knowledge-update", "multi-session"]),
    ("convomem", ["user", "assistant_facts", "implicit_connection", "changing"]),
])
def test_category_totals_and_paired_scores_agree(metrics, name, parts):
    corpus = metrics[name]
    rows = corpus["correct"]
    assert rows["all"]["n"] == corpus["questions"]
    for variant, total in rows["all"].items():
        assert total == sum(rows[k][variant] for k in parts)
    for pair, groups in corpus["changes"].items():
        old, new = pair.split("_to_")
        for subset, result in groups.items():
            before, after = rows[subset][old], rows[subset][new]
            assert (result["before"], result["after"]) == (before, after)
            n, wins, losses = result["n"], result["gains"], result["losses"]
            assert n == rows[subset]["n"]
            assert 0 <= wins <= min(n - before, after)
            assert 0 <= losses <= min(before, n - after)
            assert after == before + wins - losses
            exact = 2 * sum(math.comb(wins + losses, i) for i in range(min(wins, losses) + 1)) / 2 ** (wins + losses)
            assert result["p_exact"] == pytest.approx(min(1.0, exact), abs=0.00000051)


def test_holdouts_and_request_replays_are_separate(metrics):
    for sample in metrics["session_disjoint"].values():
        if isinstance(sample, dict):
            assert sample["direct"] + sample["shared"] + sample["retained"] == metrics["oracle"]["questions"]
            assert sample["retained"] == sample["before_to_verified"]["all"]["n"]
    post = metrics["post_release_checks"]
    assert post["frozen"]["tree"] == metrics["rumba"]["writer"] == metrics["release"]["tree"]
    for name in ("oracle", "convomem"):
        assert post["use_facts"][name] == post["verify_selection"][name] == post["frozen"][name]
        assert post["frozen"][name]["projected"] == metrics[name]["questions"]
    for name, results in [("rumba", "by_group"), ("timlmembench", "groups")]:
        aggregate = metrics[name][results]["all"]
        for display in metrics[name]["displayed_cards"].values():
            assert display["requests"] == aggregate["n"] and display["failed"] == 0
        for arm, usage in metrics[name]["effective_coding_plan"].items():
            assert aggregate["read_tokens"][arm] == usage["answer"]


def test_chinese_qa_judgments_reconcile_with_both_first_rounds(metrics):
    corpus = metrics["timlmembench"]
    audit = corpus["judgment_audit"]
    assert audit["answer_disagreements"] + audit["control_disagreements"] == corpus["disagreements"]
    for group, result in corpus["groups"].items():
        assert audit["rounds"]["final"][group] == {"n": result["n"], **result["scores"]}
        assert result["scores"]["release"] - result["scores"]["before"] == result["win"] - result["loss"]
    for groups in audit["rounds"].values():
        for field, total in groups["all"].items():
            assert total == sum(row[field] for name, row in groups.items() if name != "all")
    for side, changed in audit["changed_by_arm"].items():
        counts = [groups["all"][side] for groups in audit["rounds"].values()]
        assert max(counts) - min(counts) <= changed


def test_posthoc_coverage_counts_the_same_questions_as_the_grader(metrics):
    dataset = metrics["timlmembench"]
    source = dataset["turn_coverage"]
    for group, scores in dataset["groups"].items():
        before, after = source["before"][group], source["release"][group]
        assert before["expected_turns"] == after["expected_turns"]
        for row in (before, after):
            assert row["questions"] == scores["n"]
            assert 0 <= row["shown_turns"] <= row["written_turns"] <= row["expected_turns"]
            assert 0 <= row["shown_all"] <= row["reached_all"] <= row["reached_any"] <= row["questions"]
        subsets = dataset["paired_coverage"]["subsets"][group]
        assert sum(s["n"] for s in subsets.values()) == scores["n"]
        assert (subsets["loss"]["n"], subsets["gain"]["n"]) == (scores["loss"], scores["win"])
        for stage in ("written", "shown"):
            changes = source["differences"][group]
            delta = after[f"{stage}_turns"] - before[f"{stage}_turns"]
            assert delta == changes[f"{stage}_gained"] - changes[f"{stage}_lost"]


def test_numbered_evidence_uses_separate_synthetic_and_replayed_totals(metrics):
    report = metrics["ordered_read_checks"]
    before, after = report["v25"], report["v25_read_v3"]
    for experiment in (before, after):
        grid = experiment["ordinal"]
        for field in ("n", "correct", "wrong", "missing", "safe_if_too_large"):
            assert grid["total"].get(field, 0) == sum(row.get(field, 0) for row in grid["groups"].values())
        for row in grid["groups"].values():
            assert row["n"] == sum(row.get(k, 0) for k in ("correct", "wrong", "missing"))
            assert 0 <= row["safe_if_too_large"] <= row["n"]
    for name in ("oracle", "convomem"):
        assert before[name] == after[name]
        assert after[name]["answers"] == metrics[name]["questions"]
        assert after[name]["labels_used"] == 0
        assert after[name]["first_proof"] == metrics["post_release_checks"]["frozen"][name]["write_proof"]


def test_recorded_script_versions_match_the_published_newline_variants(metrics):
    scripts = metrics["script_digests"]["files"]
    assert len(scripts) == 9
    for versions in scripts.values():
        assert set(versions) == {"lf", "crlf"} and versions["lf"] != versions["crlf"]
    probe = scripts["benchmark_numbered_evidence.py"]
    assert metrics["ordered_read_checks"]["ordinal_program"] == probe["lf"]
    assert metrics["ordered_read_checks"]["ordinal_program_as_run"] in probe.values()
    assert metrics["release"]["numbered_probe"] in scripts["benchmark_numbered_followups.py"].values()
    assert metrics["session_disjoint"]["program"] in scripts["compare_event_snapshots.py"].values()
    assert metrics["post_release_checks"]["probe"] in scripts["benchmark_choice_publication.py"].values()


def test_token_ledger_has_no_unassigned_embedding_responses(metrics):
    totals = metrics["all_experiments"]
    cp = totals["coding_plan"]
    assert cp["extract"] + cp["generate"] == cp["responses"]
    assert cp["total_tokens"] == cp["prompt_tokens"] + cp["completion_tokens"]
    assert not totals["unassigned_embedding"]
