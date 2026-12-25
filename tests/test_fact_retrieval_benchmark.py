from __future__ import annotations

from itertools import chain

import pytest

from scripts.benchmark_fact_retrieval import _read, assemble, exact_score, paired_summary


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
