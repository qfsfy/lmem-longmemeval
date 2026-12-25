from __future__ import annotations

from itertools import chain
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.benchmark_fact_retrieval import (
    _contains, _difference, _read, assemble, describe, exact_score, paired_summary, sensitivity, transcript,
)


def sample(n):
    def episode(i):
        turns = []
        for domain, slot, value in (("餐馆", "名称", "香樟" + str(i) + "楼"),
                                    ("酒店", "名称", "秋桐" + str(i) + "院"),
                                    ("酒店", "价格", str(170 + i) + "元")):
            turns.append(dict(role="usr", content="请提供一些介绍。", dialog_act=[]))
            turns.append(dict(role="sys", content="建议看看" + value + "。",
                              dialog_act=[["Inform", domain, slot, value]]))
        return {"messages": turns}
    return {f"source{n}": episode(n) for n in range(n)}


def test_held_out_views_do_not_publish_dialogue_annotations_to_models():
    data = sample(8)
    count, inputs, questions, answers = result = assemble(data, 2)
    assert result == assemble(dict(reversed(list(data.items()))), 2)
    assert count == 8
    assert len(inputs) == 2 and inputs.keys() == questions.keys() == answers.keys()
    sessions = set()
    for key, group in inputs.items():
        assert len(group) == 3 and len({v["day"] for v in group}) == 3
        for record in group:
            assert set(record) == {"turns", "day"}
            assert all(set(v) == {"role", "content"} for v in record["turns"])
            sessions.add(tuple(turn["content"] for turn in record["turns"]))
        assert sorted(a["kind"] for a in answers[key]) == ["absent"] + ["association"] * 3 + [
            "composition", "direct"]
        for q, a in zip(questions[key], answers[key], strict=True):
            assert isinstance(q, str)
            if a["kind"] == "absent":
                assert a["answer"] == "" and not a["refs"]
            elif a["kind"] == "association":
                assert len(a["refs"]) == 2 and len(set(a["refs"])) == 2
                assert len({i for i, _ in a["refs"]}) == 1
                assert a["answer"] not in q
            elif a["kind"] == "composition":
                assert len({i for i, _ in a["refs"]}) == 2 and len(a["refs"]) == 4
            for i, j in a["refs"]:
                assert group[i]["turns"][j]["role"] == "assistant"
    assert len(sessions) == 6


def test_deduplicate_episodes_and_exclude_phones_before_sampling():
    data = sample(7)
    data["another"] = data["source1"]
    data["source3"]["messages"][0]["content"] = "手机号12345678900"
    n, dialogs, *_ = assemble(data, 20)
    assert n == 6 and len(dialogs) == 2
    assert not any("手机号" in t["content"] for s in chain.from_iterable(dialogs.values()) for t in s["turns"])


def test_do_not_guess_archive_type_or_read_from_surprise_path(tmp_path):
    p = tmp_path / "anything.zip"
    p.write_bytes(b"bad header")
    with pytest.raises(ValueError):
        _read(p, "test")
    with pytest.raises(ValueError):
        assemble({}, 0)


def test_no_partial_or_order_free_scoring():
    assert exact_score(" ０９．００ 。", "9")
    assert exact_score(".5", "0.5")
    assert not exact_score(".5", "5")
    assert not exact_score("9元", "9")
    assert not exact_score("西园、枫苑", "枫苑、西园")
    assert not exact_score("9", "9", abstained=True)
    assert not exact_score("", "")
    assert exact_score("not known", "", abstained=True)


@pytest.mark.parametrize("flag", ["false", "true", "0", 1, 0, None, [], {}])
def test_malformed_abstentions_cannot_earn_points(flag):
    assert not exact_score("", "", abstained=flag)
    assert not exact_score("9", "9", abstained=flag)
    assert not exact_score(None, "", abstained=True)
    assert not exact_score("", None, abstained=True)


def test_exact_comparison_and_difference_do_not_round_or_drop_integer_zeroes():
    large = "100000000000000000000000000001"
    assert not exact_score(large, large[:-1] + "2")
    assert exact_score(large + ".000000000", large)
    assert not exact_score(large + ".000000001", large)
    assert _difference(large + ".000000001", large) == "0.000000001"
    assert _difference("0", "100.00") == "100"
    assert _contains("人均 ０５．００ 元", "5", True)
    assert not _contains("150箱和5.5元", "5", True)
    assert not exact_score("！", "。")


def measurements(names):
    data = sample(len(names))
    for row, name in zip(data.values(), names, strict=True):
        messages = row["messages"]
        messages[1].update(content=name, dialog_act=[["Inform", "餐馆", "名称", name]])
        messages[3].update(content="继续介绍。", dialog_act=[])
    return data


def test_normalized_aliases_cannot_compete_or_create_a_false_absence():
    names = ["CoolCafe", "coOL cafe", "ＣＯＯＬｃａｆｅ", "星河", "香亭", "熙园", "初望", "春日", "妙竹"]
    data = measurements(names)
    strict = describe(data, 3)
    # Hash order is fixed. Prefer a smaller sample to reusing a name.
    assert 2 <= strict["packs"] <= 3
    assert strict["checks"]["absent_hits"] == 0
    assert not any(strict["checks"]["counts"].values())
    assert strict["checks"]["distinct_absent"] == strict["packs"]
    bad = describe(measurements(names[:4]), 1, frozen=True)
    assert bad["checks"]["absent_hits"] and bad["checks"]["counts"]["collision"]
    assert describe(measurements(names[:3]), 1)["packs"] == 0
    assert describe(measurements(names[:4]), 1)["packs"] == 0


@pytest.mark.parametrize("turn", [1, 3, 4, 5])
def test_reject_shortcuts_in_any_turn_or_in_adjacent_question_and_reply(turn):
    data = measurements([f"Café-{i:02d}厅" for i in range(48)])
    for i, row in enumerate(data.values()):
        messages = row["messages"]
        subject, price = messages[1]["content"].upper(), str(i + 170) + ".0元"
        messages[turn]["content"] += (" " + (subject if turn != 1 else "")
                                      + (" " + price if turn in (1, 3) else ""))
    original = describe(data, 16, frozen=True)
    assert original["packs"] == 16
    assert original["checks"]["counts"]["exchange"] == 48
    assert original["checks"]["counts"].get("turn", 0) == (0 if turn == 4 else 48)
    assert describe(data, 16)["eligible"] == 0


def test_distribute_negative_controls_and_exclude_earlier_split_by_role_and_text():
    data = sample(48)
    strict = describe(data, 16)
    old = describe(data, 16, frozen=True)
    assert old["checks"]["max_absent_frequency"] > 1
    assert strict["packs"] == strict["checks"]["distinct_absent"] == 16
    assert strict["checks"]["max_absent_frequency"] == 1
    first = data["source1"]["messages"]
    public = [dict(role="user" if t["role"] == "usr" else "assistant", content=" " + t["content"] + "！")
              for t in first]
    assert transcript(first) == transcript(public)
    assert transcript(first) != transcript(list(reversed(public)))
    assert describe(data, 16, excluded={transcript(public)})["eligible"] == 47
    with pytest.raises(ValueError):
        describe(data, 16, frozen=True, excluded={transcript(public)})


def test_measurement_aliases_are_not_valid_comparison_pairs():
    data = measurements(["星河", "香亭", "熙园", "初望"])
    for row, price in zip(data.values(), ("9元", "０９元", "09.00元", "9.0元"), strict=True):
        row["messages"][5].update(content=price, dialog_act=[["Inform", "酒店", "价格", price]])
    assert describe(data, 1)["packs"] == 0


def test_sensitivity_preserves_pack_weights_and_requires_both_composition_links():
    audit = {}
    assemble(sample(9), 3, audit=audit)
    a, b, c = audit.values()
    a["edges"][0].update(turn=True, exchange=True)
    b["edges"][1].update(exchange=True)
    b["edges"][2].update(collision=True)
    c["composition_echo"] = True
    scores = {k: [(1, 1), (0, 1), (0, 0), (1, 0)] for k in audit}
    result = sensitivity(audit, scores)
    assert result["all"]["primary"]["n"] == 12
    assert result["all"]["primary"]["interval_pp"] == [0, 0]
    assert result["no_turn"]["primary"]["n"] == 8
    assert result["no_turn"]["composition"]["lost"] == 1
    assert result["no_turn"]["composition"]["interval_pp"] == [-100, -100]
    assert 0 < result["no_turn"]["composition"]["draws"] < 20000
    assert result["no_exchange"]["primary"]["n"] == 6
    assert result["no_exchange"]["composition"]["n"] == 0
    assert "delta_pp" not in result["no_exchange"]["composition"]
    assert result["omitted_exchange"]["association"]["gained"] == 1
    with pytest.raises(ValueError):
        sensitivity(audit, {})
    with pytest.raises(ValueError):
        sensitivity(audit, {k: [(0, 2)] * 4 for k in audit})


@pytest.mark.parametrize("module", [True, False])
def test_offline_cli_resolves_sibling_script_without_ambient_import_paths(tmp_path, module):
    root = Path(__file__).resolve().parents[1]
    args = ["-m", "scripts.benchmark_fact_retrieval"] if module else [str(root / "scripts/benchmark_fact_retrieval.py")]
    env = dict(os.environ, PYTHONUTF8="1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONSAFEPATH", None)
    proc = subprocess.run([sys.executable, *args, "--help"], capture_output=True, timeout=30,
                          cwd=root if module else tmp_path, env=env)
    assert proc.returncode == 0, proc.stderr
    assert b"--frozen-20261225" in proc.stdout


def test_predeclared_pack_gate_needs_size_magnitude_interval_and_controls():
    gain = ([1, 0, 0, 0], 0, 0)
    tie = ([0, 0, 0, 0], 0, 0)
    assert paired_summary([gain] * 10)["pass_primary"]
    assert not paired_summary([gain] * 9)["pass_primary"]
    assert not paired_summary([gain] * 3 + [tie] * 7)["pass_primary"]
    high_variance = [([1] * 4, 0, 0)] + [tie] * 9
    assert not paired_summary(high_variance)["pass_primary"]
    assert not paired_summary([gain] * 8 + [([0] * 4, -1, 0), ([0] * 4, 0, -1)])["pass_primary"]
    for invalid in ([], [([1, 0], 0, 0)], [([0, 1, 0, -2], 0, 0)]):
        with pytest.raises(ValueError):
            paired_summary(invalid)
