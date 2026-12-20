"""The independent transfer plan must not disclose text or select on correctness."""
import json

import pytest

from scripts.benchmark_event_holdout import evidence_sessions, freeze, select


def _session(index, date, name):
    return dict(session_idx=index, session_datetime=date + "T09:30:10Z",
                conversation=[dict(role="user", message="When was " + name + "?"),
                              dict(role="assistant", message=name + " was yesterday.")])


def _row(index, category, name):
    return dict(id=f"{index}|q0", conversation_idx=index, category=category,
                question="Question " + str(index), answer="reference " + name,
                question_date="2026-03-05T01:12:00Z", evidence=[1],
                conversation=[_session(1, "2026-02-28", name)])


def test_only_complete_evidence_in_chronological_order():
    row = _row(3, "Ordering, multi, temporal", "launch")
    row["conversation"].extend([_session(2, "2026-02-14", "handoff"),
                                _session(3, "2026-02-11", "unselected")])
    row["evidence"] = [1, 2]
    selected = evidence_sessions(row)
    assert [s["session_idx"] for s in selected] == [2, 1]
    assert all(len(s["conversation"]) == 2 for s in selected)
    row["evidence"].append(4)
    assert not evidence_sessions(row)
    row["conversation"].append(_session(4, "2026-03-06", "future"))
    assert not evidence_sessions(row)


def test_holdout_is_balanced_independent_of_answer_text_and_disjoint():
    rows = [
        _row(0, "DateExtraction, single, temporal", "preview"),
        _row(1, "AsstQuery, single, atemporal", "delivery"),
        _row(2, "Ordering, multi, temporal", "delivery"),
        _row(3, "DateExtraction, single, temporal", "completion"),
        _row(4, "StaticUser, single, atemporal", "hometown"),
        _row(5, "Abstention, single, temporal", "unknown"),
        _row(6, "TemporalCommonsense, single, temporal", "arrival"),
    ]
    result = select(rows)
    assert result["selected"] == {"assistant": 1, "date": 1, "other_temporal": 1}
    assert result["skipped"] == {"repeated_question_or_session": 1}
    assert result["turns"] == 6 and result["sessions"] == 3
    for row in rows:
        row["answer"] = "Completely different answer"
    assert select(rows) == result
    assert select(rows, max_sessions=1)["sessions"] == 1
    assert select(rows, max_questions=2)["selected"] == {"assistant": 1, "date": 1}
    assert not any(term in json.dumps(result) for term in ("delivery", "Question", "reference", "yesterday"))


def test_reject_other_versions_before_selection(tmp_path):
    source = tmp_path / "unrelated.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pinned"):
        freeze(source)
