"""No live model, corpus, keys or actual user data."""
from copy import deepcopy
import json
import pytest

from scripts.benchmark_private_dialogues import dialogues, evaluation_plan, reader_task, freeze


def _session(world, day, index, **overrides):
    stamp = f"2028-01-{day:02d}T09:17:00+08:00"
    row = dict(world_id=world, session_id=f"talk{index}", started_at=stamp, ended_at=stamp,
               surface="private_chat", notes="withheld", turns=[
                   dict(speaker_id="A", speaker_role="contact", text="我给你带了早餐。", tags=["do not copy"]),
                   dict(speaker_id="B", speaker_role="user", text="谢谢，我喜欢。"),
               ])
    return {**row, **overrides}


def _question(qid="q", world="room", stop=1, kind="knowledge_update"):
    return dict(question_id=qid, question_type=kind, world_id=world,
                source_session_window=dict(start_session_id="talk1", end_session_id=f"talk{stop}"),
                question="A 带了什么？", expected_answer="held-out", memory_items=["leak"],
                evidence_session_ids=["talk99"], notes="hidden")


def test_only_dialogue_and_dates_reach_writer():
    rows = [_session("room", 2, 2), _session("room", 1, 1), _session("room", 2, 3)]
    orig = deepcopy(rows)
    streams = dialogues(rows)
    assert rows == orig and len(streams) == 1
    thread, = streams.values()
    assert [s["date"] for s in thread] == ["2028-01-01", "2028-01-02", "2028-01-02"]
    assert thread[0]["turns"] == [
        {"role": "assistant", "content": "我给你带了早餐。"},
        {"role": "user", "content": "谢谢，我喜欢。"},
    ]
    assert all(set(s) == {"session_id", "date", "turns"} for s in thread)
    assert len({s["session_id"] for s in thread}) == 3
    assert not any(x in json.dumps(streams) for x in ["room", "talk", "withheld", "copy"])


def test_prefix_never_contains_later_messages_or_scoring_material():
    streams = dialogues([_session("room", 2, 2), _session("room", 1, 1), _session("room", 2, 3)])
    questions = [_question(stop=2), _question("y", kind="temporal_reasoning"), _question("z", kind="abstention")]
    plan = evaluation_plan(streams, questions)
    assert plan["dialogues"] == 1 and plan["sessions"] == 3 and plan["turns"] == 6
    assert plan["selected"] == {"knowledge_update": 1, "temporal_reasoning": 1}
    assert len({r["qid"] for r in plan["records"]}) == 2
    assert all(x not in json.dumps(plan, ensure_ascii=False) for x in [
        "held-out", "talk", "room", "早餐", "A 带", "leak", "hidden",
    ])
    for r in plan["records"]:
        q = questions[r["ordinal"]]
        assert r["count"] == (2 if r["group"] == "knowledge_update" else 1)
        task = reader_task(q, r, streams)
        assert set(task) == {"question_id", "question", "question_date"}
        assert task["question_date"] == ("2028-01-01" if r["count"] == 1 else "2028-01-02")
        assert q["question"] in task["question"]
        assert "B" in task["question"] and "用户" in task["question"] and "助手" in task["question"]
        assert not any(x in json.dumps(task, ensure_ascii=False) for x in ["held-out", "早餐", "leak"])
        with pytest.raises(ValueError):
            reader_task(q, dict(r, count=3), streams)
    assert not evaluation_plan(streams, [_question(world="other")])["records"]


def test_repeated_world_local_names_are_isolated_and_future_evidence_has_no_influence():
    a, b = _session("first", 1, 1), _session("other", 1, 1)
    small = dialogues([b, a])
    assert len(small) == 2
    assert len({s["session_id"] for x in small.values() for s in x}) == 2
    q = _question(world="first")
    altered = dict(q, expected_answer="WRONG", evidence_session_ids=[], notes="NEW",
                   question="question hidden from selection", memory_items=[])
    assert evaluation_plan(small, [q]) == evaluation_plan(small, [altered])


def test_union_of_roles_and_surfaces_is_checked_over_all_sessions():
    a = _session("room", 1, 1)
    b = _session("room", 2, 2)
    assert not dialogues([a, dict(b, surface="group_chat")])
    b["turns"][0]["speaker_id"] = "C"
    assert not dialogues([a, b])
    b["turns"][0]["speaker_id"] = "B"
    assert not dialogues([a, b])
    assert not dialogues([dict(a, turns=a["turns"][:1])])


def test_range_uses_first_day_and_preserves_release_order_on_ties():
    a = _session("room", 1, 1)
    a["started_at"] += " -> 2028-01-02T00:07:00+08:00"
    b = _session("room", 1, 2)
    streams = dialogues([a, b])
    record, = evaluation_plan(streams, [_question()])["records"]
    assert record["count"] == 1
    assert reader_task(_question(), record, streams)["question_date"] == "2028-01-01"


def test_reject_invalid_cutoffs_duplicates_or_bad_source_files(tmp_path):
    a = _session("room", 1, 1)
    with pytest.raises(ValueError):
        dialogues([a, a])
    with pytest.raises(ValueError):
        dialogues([dict(a, started_at="2027-02-29")])
    streams = dialogues([a])
    with pytest.raises(ValueError):
        evaluation_plan(streams, [_question(stop=99)])
    with pytest.raises(ValueError):
        evaluation_plan(streams, [_question(), _question()])
    for name in ["sessions.jsonl", "questions.jsonl"]:
        (tmp_path / name).write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pinned"):
        freeze(tmp_path)
