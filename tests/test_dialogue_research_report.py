"""Consistency checks for the public report, independent of private model logs."""
import json
from pathlib import Path
import re

import pytest

from scripts import build_release


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = "docs/evidence/zh-architecture-20261223/summary.json"
REPORT = "docs/中文记忆架构调研.md"


def _unique(pairs):
    data = dict(pairs)
    assert len(data) == len(pairs)
    return data


@pytest.fixture(scope="module")
def results():
    return json.loads((ROOT / SUMMARY).read_bytes(), object_pairs_hook=_unique)


def test_publish_counts_and_hashes_only(results):
    def check(v):
        if isinstance(v, dict):
            for key, value in v.items():
                assert re.fullmatch(r"[A-Za-z0-9_./-]{1,68}", key)
                assert key.lower() not in {"question", "prompt", "content", "raw", "hypothesis", "api_key",
                                           "authorization", "password", "source_messages", "transcript",
                                           "quote", "messages", "turns", "reference", "response"}
                check(value)
        elif isinstance(v, list):
            assert len(v) == 2 and all(isinstance(x, (int, float)) for x in v)
        elif isinstance(v, str):
            assert re.fullmatch(r"[0-9a-f]{64}|[0-9a-f]{40}|5a2dec2|glm-5\.3-flash|dialogue", v)
        else:
            assert isinstance(v, (int, float))

    check(results)
    meta = results["meta"]
    assert meta["raw_retention_minutes"] == meta["embedding_requests"] == 0
    assert meta["coding_plan_only"] and not meta["source_lookup"]
    account = meta["account"]
    assert account["tokens"] <= account["token_limit"]
    for key in ("requests", "tokens"):
        assert sum(v[key] for v in account["by_phase"].values()) == account[key]


def test_official_dialogue_act_partitions_have_separate_denominators(results):
    assert set(results["crosswoz"]) == {"val", "test"}
    for data in results["crosswoz"].values():
        assert data["slots"] == data["retained"] + data["introduced_or_replaced"]
        assert data["introduced_or_replaced"] == sum(data[k] for k in (
            "current_user_literal", "previous_user", "previous_system_only", "unmatched"))
        s = data["selection"]
        cells = s["user_to_both"]
        assert sum(cells.values()) == s["labeled"] == s["select"] - s["no_target"]
        assert s["user_only"] == sum(n for k, n in cells.items() if k.startswith("match/"))
        assert s["either"] == sum(n for k, n in cells.items() if k.endswith("/match"))


def test_frozen_counts_are_by_question_and_include_all_missing_turns(results):
    frozen = results["frozen_zh"]
    for key, gaps in frozen["copy_gaps"].items():
        first = frozen["first_gap"][key]
        assert first["n"] == gaps["n"] == frozen["opportunity"]["questions"][key]["n"]
        assert first["n"] == sum(first.get(i, 0) for i in (
            "a_write", "b_visible", "c_recall", "d_cut", "e_full"))
        assert first["gold"] - first["stored"] == gaps["missing_slots"]
        assert first["a_write"] == gaps["any_gap"]
        assert gaps["missing_blocked_assistant_slots"] <= gaps["missing_assistant_slots"]
        assert gaps["missing_assistant_slots"] <= gaps["missing_slots"]
    assert frozen["first_gap"]["all"]["n"] == 330
    assert results["copy_replay"]["zh"]["sessions"] == frozen["snapshots"]["main"]["sessions"]
    assert results["copy_replay"]["en"]["sessions"] == frozen["opportunity"]["english"]["sessions"]


def test_paired_scores_and_workloads_do_not_pool_the_different_splits(results):
    assert {k: v["questions"] for k, v in results["first"].items()} == {"zh": 96, "stress": 24, "en": 24}
    for data in [*results["first"].values(), results["followup"]]:
        scores = data["answers"]
        n = data["questions"]
        assert n == data["dialogues"] * 3 == sum(data["groups"].values())
        assert scores.keys() == data["reading"].keys()
        for v in scores.values():
            assert v["correct"] == sum(v["groups"].values())
            assert all(0 <= v["groups"][k] <= m for k, m in data["groups"].items())
            delta = v["correct"] - scores["main-full"]["correct"]
            assert delta == v["paired"]["wins"] - v["paired"]["losses"]
            assert round(delta * 100 / n, 2) == v["paired"]["paired_pp"]
            assert 0 <= v["unknown_correct"] + v["unknown_asserted"] <= data["expected_unknown"]
            assert 0 <= v["all3"] <= v["correct"] // 3
        for run in [*data["writing"].values(), *data["reading"].values()]:
            assert run["tokens"] == run["prompt_tokens"] + run["completion_tokens"]
            assert run["calls"] == sum(run["finish"].values())
    for data in results["first"].values():
        assert data["reading"]["main-full"] == data["reading"]["p6-plain"]
    en = results["first"]["en"]
    assert en["reading"]["p6-linked"] == en["reading"]["main-full"]
    assert en["writing"]["p6"]["calls"] == en["writing"]["main"]["calls"]


def test_followup_and_post_hoc_projection_are_distinct(results):
    subject = results["followup"]
    assert subject["questions"] == 60
    assert subject["answers"]["main-full"]["correct"] == 54
    assert subject["answers"]["joint-extra"]["correct"] == 58
    assert subject["answers"]["joint-only"]["correct"] == 49
    joint = subject["writing"]["joint"]
    assert joint["rows"] - sum(joint["excluded"]["only"].values()) == subject["cross_field_audit"]["entries"]
    assert joint["excluded"]["base"] == subject["writing"]["main"]["excluded"]
    route = results["exploratory_filter"]
    assert route["selected"] == results["copy_replay"]["relay"]["sessions_with_assistant_drops"]
    assert route["selector"] == route["main"] + route["selected_wins"] - route["selected_losses"]
    assert route["selected_wins"] != subject["answers"]["joint-extra"]["paired"]["wins"]
    assert subject["writing"]["main"]["tokens"] < route["write"] < joint["tokens"]


def test_release_lists_and_report_links_are_self_contained():
    files = {REPORT, SUMMARY, "tests/test_dialogue_research_report.py"}
    assert files <= build_release.REQUIRED_FILES
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert files <= set(manifest.split())
    assert "tests/test_dialogue_research_report.py" in manifest.rsplit("prune tests", 1)[-1].split()
    prefix = str(Path(SUMMARY).parent.as_posix()) + "/"
    assert {p for p in build_release.PUBLIC_EVIDENCE if p.startswith(prefix)} == {SUMMARY}
    assert not build_release.allowed_source(Path(prefix + "responses.json"))
    doc = ROOT / REPORT
    for link in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
        if not link.startswith("https://"):
            assert (doc.parent / link.split("#")[0]).is_file()
