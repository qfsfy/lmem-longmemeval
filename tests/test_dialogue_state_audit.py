"""Offline checks for the counts and the controlled update comparison."""
import hashlib
import json
from pathlib import Path

import pytest

from scripts import audit_dialogue_state as audit
from scripts import build_release


def _packet(folder, batches):
    folder.mkdir()
    pins = []
    for i, cards in enumerate(batches, 1):
        data = json.dumps({"cards": cards}).encode()
        (folder / f"{i}.json").write_bytes(data)
        pins.append(hashlib.sha256(data).hexdigest())
    (folder / "complete.json").write_text(json.dumps(pins), encoding="utf-8")


def _row(cid, **changes):
    return dict({"id": cid, "subject": "user", "scope": "personal", "predicate": "works_as",
                 "assertion_type": "fact", "condition": "", "value": "private",
                 "superseded_by": "", "corrected_by": "", "valid_to": "",
                 "event": None}, **changes)


def test_snapshot_links_survive_eviction_and_are_counted_once_per_dialogue(tmp_path):
    changed = _row("a", superseded_by="b", valid_to="2026-04-01")
    fact = _row("b")
    _packet(tmp_path / "one", [[changed, fact], [changed, fact], [fact]])
    _packet(tmp_path / "two", [[changed, _row("b", condition="if available")]])
    result = audit.audit_snapshots(tmp_path)
    assert result == {"dialogues": 2, "sessions": 4, "distinct_cards": 4, "final_cards": 3,
                      "final_frames": 0, "final_frames_with_arguments": 0, "final_in_scope": 2,
                      "superseded_by": 2, "valid_to": 2, "corrected_by": 0}
    assert "private" not in json.dumps(result)


@pytest.mark.parametrize("changes", [dict(subject="assistant"), dict(scope="project:study"),
                                     dict(assertion_type="conditional"), dict(value=""),
                                     dict(predicate="project_time")])
def test_personal_scope_is_only_a_precondition(tmp_path, changes):
    _packet(tmp_path / "one", [[_row("a", **changes)]])
    assert audit.audit_snapshots(tmp_path)["final_in_scope"] == 0


def test_snapshots_require_nonempty_intact_checkpoints(tmp_path):
    with pytest.raises(ValueError, match="No completed"):
        audit.audit_snapshots(tmp_path)
    folder = tmp_path / "one"
    _packet(folder, [[_row("a"), _row("a")]])
    with pytest.raises(ValueError, match="duplicate identifier"):
        audit.audit_snapshots(tmp_path)
    (folder / "1.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Checksum"):
        audit.audit_snapshots(tmp_path)


def test_operator_choices_are_not_user_revisions():
    def pair(user, system, initial, actual):
        return [{"role": "usr", "content": user},
                {"role": "sys", "content": system, "sys_state_init": {"hotel": initial},
                 "sys_state": {"hotel": actual}}]

    request = {"city": "a7", "selectedResults": ["ignored"]}
    revised = {"city": "b5", "tag": "book", "ticket": "H3", "place": "Q"}
    messages = (pair("Ａ ７ book", "Try B5", request, {}) +
                pair("Ok H3", "booked", revised, revised) +
                pair("more", "none", revised, {**revised, "selectedResults": []}))
    result = audit.audit_crosswoz([{"messages": messages}])
    assert result["slots"] == 9
    assert result["replaced"] == result["no_change"] == result["query_differs"] == 1
    assert result["query_drops_constraint"] == 1
    assert result["introduced_or_replaced"] == 5
    assert result["current_user_literal"] == 2
    assert result["previous_user"] == result["previous_system_only"] == result["unmatched"] == 1


def _mention_pair(user=(), reply=(), *, select=False, target="", other=()):
    def mention(name):
        return ("Inform", "甲", "名称", name)

    return [
        {"role": "usr", "dialog_act": [*map(mention, user)] + (
            [("Select", "乙", "源领域", "甲")] if select else [])},
        {"role": "sys", "dialog_act": [*(("Recommend", "甲", "名称", n) for n in reply),
                                       *(("Inform", "丙", "名称", n) for n in other)],
         "sys_state_init": {"乙": {"周边甲": target}}, "sys_state": {"乙": {"周边甲": "discard"}}},
    ]


def test_select_uses_only_earlier_act_values_in_the_referenced_domain():
    first = _mention_pair(["东桥"], ["南亭"], other=["白河"])
    second = _mention_pair(["东桥"], ["西巷"], select=True, target="南亭")
    third = _mention_pair(select=True, target="东桥")
    last = _mention_pair(select=True)
    records = [{"messages": first + second + third + last}, {"messages": third}]
    result = audit.select_probe(records)
    assert result == {"select": 4, "labeled": 3, "no_target": 1,
                      "user_to_both": {"different/match": 1, "match/different": 1, "absent/absent": 1}}
    assert "东桥" not in str(result)


@pytest.mark.parametrize("alternatives,expected", [
    (["Ａ", "a"], "match"), (["Ａ", "b"], "absent"), (["b", "Ａ"], "absent"),
])
def test_select_does_not_reuse_an_older_name_on_ambiguity(alternatives, expected):
    messages = _mention_pair(["a"], alternatives) + _mention_pair(select=True, target="A")
    assert audit.select_probe([{"messages": messages}])["user_to_both"] == {"match/" + expected: 1}


def test_rejects_unknown_archives_and_bad_turns(tmp_path):
    path = tmp_path / "val.zip"
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match="archive"):
        audit.crosswoz(path)
    with pytest.raises(ValueError, match="Unpaired"):
        audit.audit_crosswoz([{"messages": [{}]}])
    with pytest.raises(ValueError, match="Invalid pair"):
        audit.audit_crosswoz([{"messages": [{"role": "sys"}, {"role": "usr"}]}])


@pytest.mark.parametrize("case", audit.SCENARIOS)
def test_scripted_controls_are_local_and_identify_the_kind_of_transition(case, monkeypatch):
    import socket

    def no_network(*args, **kwargs):
        pytest.fail("The scripted comparison must not open a connection")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    empty, retained = (audit.control(case, n) for n in (0, 30))
    assert empty["priors"] == 0
    for result in (empty, retained):
        assert result["calls"] >= 2
        assert len(bytes.fromhex(result["evidence_sha256"])) == 32
        assert "测绘师" not in str(result) and "晨光" not in str(result)
        if case in ("explicit", "change"):
            assert result["new_active"] and not result["old_active"]
            assert result["corrected" if case == "explicit" else "superseded"] == 1
        if case.startswith("project"):
            assert result["new_active"]
    if case in ("missed", "implicit"):
        assert retained["priors"] == 1 and retained["corrected"] == 1
        assert not retained["old_active"] and retained["new_active"]


def test_control_fingerprints_reader_evidence_instead_of_current_values_only():
    corrected = audit.control("explicit", 0)
    changed = audit.control("change", 0)
    assert corrected["new_active"] == changed["new_active"]
    assert corrected["old_active"] == changed["old_active"]
    assert corrected["evidence_sha256"] != changed["evidence_sha256"]
    assert corrected["evidence_sha256"] == audit.control("explicit", 0)["evidence_sha256"]


def test_full_sentence_across_items_is_excluded_without_disabling_copy_checks(monkeypatch):
    import socket

    def reject_network(*args, **kwargs):
        pytest.fail("Unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", reject_network)
    assert audit.reply_control() == {
        "near_copy": {"atoms_extracted": 1, "cards_added": 0, "atoms_skipped_source_copy": 1},
        "fields": {"atoms_extracted": 1, "cards_added": 1, "atoms_skipped_source_copy": 0},
    }


def test_release_includes_only_public_state_tools():
    root = Path(__file__).resolve().parents[1]
    required = {"scripts/audit_dialogue_state.py", "tests/test_dialogue_state_audit.py"}
    assert required <= build_release.REQUIRED_FILES
    manifest = (root / "MANIFEST.in").read_text(encoding="utf-8")
    assert required <= set(manifest.split())
    assert "tests/test_dialogue_state_audit.py" in manifest.rsplit("prune tests", 1)[-1].split()
    assert all(build_release.allowed_source(Path(x)) for x in required)
    assert not build_release.allowed_source(Path("runs/zh/private/write/sessions/1.json"))
    assert not build_release.allowed_source(Path("scripts/val.json.zip"))
