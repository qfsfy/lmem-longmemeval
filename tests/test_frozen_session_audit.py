"""The published question split stays intact when we audit shared conversations."""
import json
import sys
from copy import deepcopy

from scripts import benchmark_frozen_types as frozen


def packet(key, session, text, role="user"):
    row = dict(question_id=key, question_type="single-session-user", question="Same prompt",
               answer="Hidden label", haystack_session_ids=[session],
               haystack_sessions=[[dict(role=role, content=text, has_answer=True)]])
    return row, [], []


def test_audit_removes_whole_components_and_accounts_for_prompt_tuning():
    dev = [packet("dev", "shared-id", "Old history")]
    holdout = [
        packet("q0", "shared-id", "Ａlias   history"),
        packet("q1", "other", "alias history"),
        packet("q2", "pilot", "Seen in pilot"),
        *[packet(f"q{i}", f"s{i}", f"History {i}") for i in range(3, 8)],
        packet("q8", "external", "seen in pilot"),
        packet("q9", "new", "Fresh"),
        packet("q10", "alias", "fresh"),
        packet("q11", "different-role", "Alias history", role="assistant"),
    ]
    scores = [dict(id=row["question_id"], typed={"first": 1}, off={"first": None},
                   legacy={"first": 1 if row["question_id"] in {"q0", "q8", "q9"} else 2})
              for row, _, _ in reversed(holdout)]
    original = deepcopy((dev, holdout, scores))
    audit = frozen.session_audit(dev, holdout, scores)
    assert (dev, holdout, scores) == original
    assert audit["holdout"] == dict(excluded_questions=2, excluded_clusters=1,
                                    retained_questions=10, retained_clusters=8,
                                    first_hits=dict(off=0, legacy=2, typed=10))
    assert audit["remaining"] == dict(excluded_questions=1, excluded_clusters=1,
                                      retained_questions=3, retained_clusters=2,
                                      first_hits=dict(off=0, legacy=1, typed=3))


def test_empty_isolated_subset_preserves_legacy_results_and_exports_only_counts(tmp_path, monkeypatch):
    packets = [packet(f"private-{i}", f"source-{i}", "Sensitive turn") for i in range(15)]
    data = tmp_path / "dataset.json"
    data.write_text("[]", encoding="utf-8")
    out = tmp_path / "out"
    monkeypatch.setattr(frozen, "load_packets", lambda *_: packets)
    monkeypatch.setattr(sys, "argv", ["bench", "--data", str(data), "--run", "unused", "--out", str(out)])
    frozen.main()
    report = json.loads((out / "summary.json").read_bytes())
    assert report["facts"]["holdout"]["questions"] == 12
    assert len(json.loads((out / "facts.json").read_bytes())) == 15
    audit = report["facts_session_audit"]
    for group, excluded in (("holdout", 12), ("remaining", 4)):
        assert audit[group] == dict(excluded_questions=excluded, excluded_clusters=1,
                                    retained_questions=0, retained_clusters=0,
                                    first_hits=dict(off=0, legacy=0, typed=0))
    assert all(value not in json.dumps(report) for value in
               ("private-", "source-", "Sensitive turn", "Same prompt", "Hidden label"))
