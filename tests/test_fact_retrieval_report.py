"""Check aggregate evidence without downloading corpora or running a model."""
import json
import math
from pathlib import Path, PurePosixPath
import re

import pytest

from scripts.benchmark_fact_retrieval import ARCHIVES, paired_summary
from scripts.benchmark_structured_paths import TEST_SHA256, make_pool, measure, read_test
from scripts.build_release import allowed_source, source_files


ROOT = Path(__file__).resolve().parents[1]
PUBLIC = "docs/evidence/fact-retrieval-20261225/summary.json"


def unique(items):
    assert len(items) == len(dict(items))
    return dict(items)


@pytest.fixture(scope="module")
def report():
    return json.loads((ROOT / PUBLIC).read_bytes(), object_pairs_hook=unique)


def test_only_aggregate_counts_and_fingerprints(report):
    def check(value):
        if isinstance(value, dict):
            for k, v in value.items():
                assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", k)
                assert k.lower() not in {
                    "question", "answer", "expected", "prompt", "content", "quote", "raw", "text",
                    "api_key", "password", "authorization", "source_messages", "hypothesis", "user_id",
                }
                check(v)
        elif isinstance(value, list):
            assert len(value) <= 20
            for part in value:
                check(part)
        elif isinstance(value, str):
            assert re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", value)
        else:
            assert isinstance(value, (int, float)) and math.isfinite(value)

    check(report)


def test_frozen_comparison_is_separate_from_development(report):
    assert report["base"] == report["pins"]["anchor"]["commit"] == "c642b8d01d944e0f66719d657faa1f46891cf4f5"
    assert report["pins"]["linked"]["commit"] == "dd89db0487fc65af28e6e42eba6bc05d609213b3"
    assert report["pins"]["anchor"]["flags"] == {}
    assert report["pins"]["linked"]["flags"] == {"structured_retrieval": True}
    assert report["protocol"] == "9d23ea05086fcc8324727b969a3e851cfb540b8e"
    assert report["dev_overlap"] == {
        "train": 5012, "dev": 12, "test": 48, "test_dev": 0, "test_train": 0, "dev_train": 0,
    }
    dev = report["development"]["candidate"]
    assert not dev["summary"]["pass_primary"] and dev["summary"]["packs"] == 4
    for stage, record in (("val", dev), ("test", report["test"])):
        assert record["commit"] == [report["pins"][arm]["commit"] for arm in ("anchor", "linked")]
        assert record["projection"] == report["inventories"][stage]["proof"]
        assert record["summary"] == paired_summary(record["pairs"])
        assert record["protocol"] == report["code"]["scores_py"]
        assert report["independent_archives"][stage] == ARCHIVES[stage]


def check_pair(row):
    assert row["gained"] - row["lost"] == row["new_ok"] - row["base_ok"]
    assert 0 <= row["gained"] <= min(row["new_ok"], row["n"] - row["base_ok"])
    assert 0 <= row["lost"] <= min(row["base_ok"], row["n"] - row["new_ok"])


def test_primary_and_transfer_gates_use_the_full_denominator(report):
    first = report["test"]
    assert first["summary"]["pass_primary"]
    rows = first["groups"]
    assert [rows[k]["n"] for k in ("association", "composition", "primary", "direct", "absent", "all")] == [
        48, 16, 64, 16, 16, 96,
    ]
    for k, row in rows.items():
        check_pair(row)
        for arm in ("base", "new"):
            assert row[arm + "_first6"] <= row[arm + "_final"] <= row[arm + "_extracted"] <= row["n"]
    for key in rows["all"]:
        assert rows["all"][key] == sum(rows[k][key] for k in ("primary", "direct", "absent"))
        assert rows["primary"][key] == rows["association"][key] + rows["composition"][key]
    deltas = [v for pack, _, _ in first["pairs"] for v in pack]
    assert (deltas.count(1), deltas.count(-1)) == (rows["primary"]["gained"], rows["primary"]["lost"])
    assert rows["direct"]["new_ok"] - rows["direct"]["base_ok"] == first["summary"]["direct_net"]
    assert rows["absent"]["new_ok"] - rows["absent"]["base_ok"] == first["summary"]["absent_net"]

    transfer = report["transfer"]
    summary, groups = transfer["summary"], transfer["groups"]
    assert summary["controls"] == 16 and summary["pass_transfer"]
    assert len(summary["clustered"]) == 10 and all(n == 8 for _, n in summary["clustered"])
    assert sum(change for change, _ in summary["clustered"]) == summary["net"] >= -2
    assert groups["all"]["new_ok"] - groups["all"]["base_ok"] == summary["net"]
    kinds = ("multi-hop", "temporal", "single-hop")
    assert [groups[k]["n"] for k in kinds] == [30, 30, 20]
    for row in groups.values():
        check_pair(row)
    for key in groups["all"]:
        assert groups["all"][key] == sum(groups[k][key] for k in kinds)


@pytest.mark.parametrize("lang,n", [("zh", 330), ("en", 500)])
def test_bilingual_replay_accounts_for_every_question(report, lang, n):
    case = report["formal"][lang]
    rows = case["groups"]
    overall = rows["all"]
    assert overall["n"] == n
    categories = set(rows) - {"all", "changed", "unchanged"}
    for k in ("n", "base_ok", "new_ok", "lost", "gained", "same_prompt", "same_answer"):
        assert sum(rows[g][k] for g in categories) == overall[k]
        assert sum(rows[g][k] for g in ("unchanged", "changed") if g in rows) == overall[k]
    for name, row in rows.items():
        check_pair(row)
        paired = case["paired"][name]
        assert paired["delta_pp"] == round((row["gained"] - row["lost"]) * 100 / row["n"], 4)
        assert row["same_prompt"] <= row["same_answer"] <= row["n"]
        for arm in ("base", "new"):
            cov = case["coverage"][name]
            assert cov[arm + "_first6"] <= cov[arm + "_final"] <= cov[arm + "_visible"] <= cov["labeled"]
            assert cov[arm + "_final_refs"] <= cov[arm + "_visible_refs"] <= cov["refs"]
    for arm, alias in (("base", "anchor"), ("new", "linked")):
        totals = report["read_totals"][lang][alias]
        voters = case["reports"][alias]["voters"]
        assert voters["calibrated"] == voters["controls"] in (0, 16)
        assert overall[arm + "_ok"] == voters["correct"]
        assert overall[arm + "_disputes"] == voters["disputes"]
        assert overall[arm + "_tokens"] == totals["tokens"]
        assert overall[arm + "_paid"] == totals["actual_tokens"]
    if lang == "en":
        assert overall["same_prompt"] == overall["same_answer"] == n
        assert overall["base_ok"] == overall["new_ok"] == 424
        assert not (overall["base_paid"] or overall["new_paid"] or overall["new_linked"])
        assert case["independence"]["id_groups"] == 495
        assert case["independence"]["content_groups"] == 453
    else:
        assert overall["base_ok"] == 166 and case["paired"]["all"]["histories"] == 71
        assert rows["changed"]["n"] == overall["new_linked"] == 157
        for stage in ("first6", "final"):
            parts = [case["breakdown"][stage + "_" + k] for k in ("more", "less", "same")]
            for key in ("n", "gained", "lost"):
                assert sum(p[key] for p in parts) == rows["changed"][key]


def test_no_text_or_discarded_questions_in_the_budget_accounting(report):
    writers = []
    reads = list(report["development"]["extra_runs"].values())
    for mode, count in {"val": 24, "test": 96, "loco": 80, "zh": 330, "en": 500}.items():
        item = report["inventories"][mode]
        assert item["residual_text"] == 0
        projection = item["projection"]
        writer = item["writer"]
        assert projection["original"] - projection["excluded"] == projection["kept"]
        assert projection["questions"] == count
        assert writer["sessions"] == writer["write_ok"] + writer.get("write_partial", 0)
        if mode in {"zh", "en", "loco"}:
            assert writer["hit"] == writer["calls"] and writer["new_tokens"] == 0
        writers.append(writer)
        for entry in report["read_totals"][mode].values():
            assert entry["questions"] == count
            reads.append(entry)

    costs = report["cost"]
    assert costs["write_n"] == sum(w["calls"] - w["hit"] for w in writers)
    assert costs["write"] == sum(w["new_tokens"] for w in writers)
    assert costs["read_n"] == sum(r["generated"] - r["reused"] for r in reads)
    assert costs["read"] == sum(r["actual_tokens"] for r in reads)
    assert costs["write"] + costs["read"] == costs["total"] <= costs["limit"] == 1_800_000
    assert costs["vector_tokens"] <= costs["vector_limit"] == 30_000
    assert costs["vector_inputs"] == 80


def test_source_archives_allow_only_the_aggregate_and_its_reproduction_code():
    files = {p.as_posix() for p in source_files(ROOT)}
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    for path in (PUBLIC, "tests/test_fact_links.py", "tests/test_fact_retrieval_report.py",
                 "tests/test_fact_retrieval_benchmark.py", "scripts/benchmark_fact_retrieval.py",
                 "scripts/benchmark_structured_paths.py"):
        assert path in files and "include " + path in manifest
    assert "docs/结构化事实检索与组合推理.md" in files
    for name in ("grade.json", "sessions.jsonl", "facts.json", "questions.jsonl", "trace.json", "answers.json"):
        private = PurePosixPath(PUBLIC).with_name(name)
        assert not allowed_source(private)
        assert not allowed_source(PurePosixPath("runs", name))


def test_diagnostic_grades_only_different_answers_with_both_orders(report):
    audit = report["audit"]
    assert audit["controls"] == audit["calibrated"] == 16
    groups = audit["groups"]
    whole = report["formal"]["zh"]["groups"]["all"]
    assert groups["all"]["n"] == whole["n"] - whole["same_answer"]
    for group in groups.values():
        check_pair(group)
    for key in groups["all"]:
        assert groups["anchor_first"][key] + groups["linked_first"][key] == groups["all"][key]


def test_graph_input_contains_only_individual_anonymous_facts(tmp_path):
    row = dict(q="海角社的联络员在哪个校区办公？",
               path=[("海角社 ||| 1234", "联络员", "柳禾 ||| 5678"),
                     ("柳禾 ||| 5678", "办公校区", "北校区 ||| 0")])
    cards, tasks = make_pool([row, row])
    assert len(cards) == 2 and cards[0].session_id != cards[1].session_id
    assert {c.id for c in cards} == tasks[0][2] == tasks[1][2]
    for c in cards:
        assert not any(k in c.content for k in (row["q"], "|||", "1234", "5678"))
    sample = tmp_path / "test.json"
    sample.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        read_test(sample)

    def fake_reader(facts, questions, active):
        assert [row["q"]] == questions
        yield [c.id for c in facts[:2 if active else 1]], "ordinary"

    metrics = measure([row], reader=fake_reader)["groups"]["total"]
    assert metrics["base_all"] == 0 and metrics["gain_all"] == metrics["new_all"] == 1


def test_path_coverage_counts_all_hops_and_reports_losses(report):
    probe = report["paths"]
    assert probe["sha"] == TEST_SHA256
    assert len(probe["pools"]) == 10 and max(probe["pools"]) <= 300
    groups = probe["groups"]
    assert groups["total"]["n"] == groups["total"]["available"] == 1000
    routes = [k for k in groups if k.startswith("route_")]
    for key, total in groups["total"].items():
        assert groups["hop2"][key] + groups["hop3"][key] == total
        assert sum(groups[k][key] for k in routes) == total
    for row in groups.values():
        for stage in ("first3", "first6", "first12", "all"):
            assert row["new_" + stage] - row["base_" + stage] == row["gain_" + stage] - row["lost_" + stage]
        for arm in ("base_", "new_"):
            assert row[arm + "first3"] <= row[arm + "first6"] <= row[arm + "first12"] <= row[arm + "all"]
    assert probe["limits"]["missed"] == groups["route_relation"]["lost_all"] == 1
    assert probe["limits"]["missed_hops"] == 3
