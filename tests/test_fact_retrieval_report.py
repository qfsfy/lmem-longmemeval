"""Check aggregate evidence without downloading corpora or running a model."""
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re

import pytest

from scripts.benchmark_fact_retrieval import ARCHIVES, paired_summary
from scripts.benchmark_structured_paths import (
    TEST_SHA256, TRAIN_SHA256, disjoint_rows, make_pool, measure, read_test,
)
from scripts.build_release import allowed_source, source_files


ROOT = Path(__file__).resolve().parents[1]
PUBLIC = "docs/evidence/fact-retrieval-20261225/summary.json"
FOLLOWUP = "docs/evidence/fact-retrieval-20261225/followup.json"
AUDIT = "docs/evidence/fact-retrieval-20261225/audit.json"


def unique(items):
    assert len(items) == len(dict(items))
    return dict(items)


@pytest.fixture(scope="module")
def report():
    return json.loads((ROOT / PUBLIC).read_bytes(), object_pairs_hook=unique)


@pytest.fixture(scope="module")
def followup():
    return json.loads((ROOT / FOLLOWUP).read_bytes(), object_pairs_hook=unique)


@pytest.fixture(scope="module")
def screening():
    return json.loads((ROOT / AUDIT).read_bytes(), object_pairs_hook=unique)


def test_only_aggregate_counts_and_fingerprints(report, followup, screening):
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
    check(followup)
    check(screening)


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


def test_posthoc_screening_matches_frozen_archives_and_scores(report, screening):
    assert screening["posthoc"] is True
    assert screening["original"] == hashlib.sha256((ROOT / PUBLIC).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert screening["frozen"] == report["protocol"]
    assert screening["candidate"] == report["pins"]["linked"]["commit"]
    assert screening["overlap"]["selected"] == report["dev_overlap"]
    assert screening["overlap"]["complete"] == dict(train=5012, dev=500, test=500,
                                                    test_dev=0, test_train=0, dev_train=0)
    assert not any(screening["overlap"][k] for k in ("test_full_dev", "dev_full_test", "shared_questions"))
    for split, reference in (("val", report["development"]["candidate"]), ("test", report["test"])):
        record = screening[split]
        assert record["receipts"] == record["booleans"] == 2 * record["questions"]
        assert record["changed"] == 0
        assert record["eligible"] >= record["dialogs"] == 3 * record["packs"] == record["checks"]["associations"]
        assert record["questions"] == record["packs"] * 6
        assert sum(record["distinct_by_task"].values()) == record["unique_questions"]
        for group in ("association", "composition"):
            assert reference["groups"][group]["n"] == record["distinct_by_task"][group]
        checks = record["checks"]
        assert checks["absent_hits"] == checks["composition_echo"] == 0
        assert checks["counts"]["collision"] == checks["counts"]["echo"] == 0
        assert 0 < checks["distinct_absent"] <= record["packs"]
        assert 0 < checks["max_absent_frequency"] <= record["packs"]
        assert checks["counts"]["subject_in_reply"] <= checks["counts"]["turn"] <= checks["counts"]["exchange"]
        family = record["sensitivity"]
        for name, row in family["all"].items():
            for k in ("n", "base_ok", "new_ok", "gained", "lost"):
                assert row[k] == reference["groups"][name][k]
                for screen in ("turn", "exchange"):
                    assert row[k] == family["no_" + screen][name][k] + family["omitted_" + screen][name][k]
        for k in ("interval_pp", "delta_pp"):
            assert family["all"]["primary"][k] == reference["summary"][k]
        for screen in ("turn", "exchange"):
            assert family["omitted_" + screen]["association"]["n"] == checks["counts"][screen]
        for part in family.values():
            for row in part.values():
                check_pair(row)
                if row["n"]:
                    assert row["delta_pp"] == round((row["new_ok"] - row["base_ok"]) * 100 / row["n"], 3)
                    assert 0 < row["draws"] <= 20_000
                else:
                    assert "interval_pp" not in row
            for k in ("n", "base_ok", "new_ok", "gained", "lost"):
                assert part["primary"][k] == part["association"][k] + part["composition"][k]
    assert screening["test"]["checks"]["distinct_absent"] == 2
    assert screening["test"]["checks"]["max_absent_frequency"] == 14
    conservative = screening["test"]["sensitivity"]["no_exchange"]["primary"]
    assert (conservative["n"], conservative["base_ok"], conservative["new_ok"]) == (50, 28, 34)
    assert conservative["interval_pp"][0] == 0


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
    for path in (PUBLIC, FOLLOWUP, AUDIT, "tests/test_fact_links.py", "tests/test_fact_retrieval_report.py",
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


def test_training_probe_rejects_shared_questions_and_edges_before_pooling():
    test = dict(q="谁在 A 园工作？", path=[("A园 ||| 7", "联络员", "柳禾 ||| 8"), ("柳禾", "单位", "北馆")])
    left = dict(q="谁在B园工作？", path=[("B园", "联络员", "袁朋"), ("袁朋", "单位", "北馆")])
    right = dict(q="柳禾的家乡在哪里", path=[("柳禾", "家乡", "北镇"), ("北镇", "所在省", "甲省")])
    rows = [dict(left, q="谁在ａ园 工作!"), dict(left, q="另一个问句",
            path=[left["path"][0], ("ａ 园|||new", "联络 员", "柳禾|||other")]),
            left, dict(left, q="谁在 b 园工作"), right]
    assert disjoint_rows([test], rows) == [left, right]


def test_compact_probe_removes_only_the_typed_frame():
    row = dict(q="松雅社的负责人在哪个城区办公？",
               path=[("松雅社", "负责人", "周鸣"), ("周鸣", "办公城区", "南区")])
    original, _ = make_pool([row])

    def probe(facts, questions, active):
        assert questions == [row["q"]]
        for card, src in zip(facts, original, strict=True):
            assert card.atom_kind == "other" and card.event is None and src.event is not None
            assert (card.id, card.content, card.value) == (src.id, src.content, src.value)
        yield [c.id for c in facts], "ordinary"

    metrics = measure([row], reader=probe, compact=True)["groups"]["total"]
    assert metrics["base_all"] == metrics["new_all"] == 1


@pytest.mark.parametrize("mode,start,end", [("fields", "frozen", "terminal"), ("compact", "terminal", "compact")])
def test_followup_records_incremental_changes_separately_from_switch_comparison(followup, mode, start, end):
    path = followup["paths"][mode]
    assert (path["start"], path["end"]) == (followup[start], followup[end])
    before, after, cli = (path[k] for k in ("previous", "updated", "off_vs_on"))
    assert before["data"] == after["data"] == cli["selected"] == followup["paths"]["fields"]["updated"]["data"]
    assert (cli["sha"], cli["training"]) == (TEST_SHA256, TRAIN_SHA256)
    assert bool(cli.get("compact")) == (mode == "compact")
    assert len(cli["pools"]) == 20
    for group, n in (("all", 1984), ("hop2", 1734), ("hop3", 250)):
        prev, new = (entry["groups"][group] for entry in (before, after))
        row = cli["groups"]["total" if group == "all" else group]
        assert prev["n"] == new["n"] == row["n"] == row["available"] == n
        for key in ("first3", "first6", "first12", "all"):
            stage = "full" if key == "all" else key
            assert new[stage] == row["new_" + key]
            assert new[stage] - prev[stage] == new["gained_" + stage] - new["lost_" + stage]
            assert row["new_" + key] - row["base_" + key] == row["gain_" + key] - row["lost_" + key]
    selected = cli["groups"]["route_relation"]
    assert selected["n"] == selected["new_all"] == after["groups"]["all"]["active"] == 244
    assert sum(path["stress"].values()) == 11232


def test_followup_replays_preserve_original_scores_and_charge_only_new_writes(report, followup):
    assert followup["base"] == report["base"] and followup["frozen"] == report["pins"]["linked"]["commit"]
    assert hashlib.sha256((ROOT / PUBLIC).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == followup["frozen_summary"]
    for stage in ("terminal", "compact"):
        for arm in ("anchor", "linked"):
            groups = followup["traces"][stage][arm]
            assert sum(g["n"] for g in groups.values()) == 1030
            for name, g in groups.items():
                assert g["n"] == report["inventories"][name]["projection"]["questions"]
                assert g["same_request"] == g["same_facts"] == g["same_candidates"] == g["same_final"] == g["n"]
    trials = followup["trials"]
    assert trials["compact"]["streams"] == trials["detail"]["streams"] != trials["terminal"]["streams"]
    for name, trial in trials.items():
        data, check = trial["inventory"], trial["diagnostic"]
        assert data["proof"] == check["proof"] and trial["residual_text"] == 0
        assert data["writer"]["write_ok"] == data["writer"]["sessions"]
        assert trial["flags"]["anchor"] == ({"detailed_events": True} if name == "detail" else {})
        for row in check["groups"].values():
            assert row["n"] == data["projection"]["questions"] == 48
            assert row["changed_base"] == row["changed_linked"] == row["routed"] == 0
        coverage = trial["coverage"]
        if name == "terminal":
            assert coverage["all"]["field_mention_complete"] == 18
            assert coverage["all"]["exact_complete"] == 0
        else:
            for key, total in coverage["all"].items():
                assert key in {"n", "mentioned", "candidate_first3", "candidate_final", "candidate_active"}
                assert sum(group[key] for kind, group in coverage.items() if kind != "all") == total
    cost = followup["cost"]
    assert cost["new_writes"] == sum(t["inventory"]["writer"]["calls"] for t in trials.values())
    assert cost["write"] == sum(t["inventory"]["writer"]["new_tokens"] for t in trials.values())
    assert report["cost"]["total"] + cost["write"] == cost["total"] <= report["cost"]["limit"]
