"""Checks for the offline dialogue grouping experiment, without publishing dialogue data."""
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from lmem.memory.schema import Session, Turn
from scripts import build_release
from scripts import probe_dialogue_groups as probe


def _session():
    return Session("s", "2026-06-22", [
        Turn("user", "能不能推荐些小木船？"),
        Turn("assistant", "风谷载重110.5公斤，天青自带船桨。"),
        Turn("user", "选有船桨的那种，先不要下单。"),
    ])


def _decision(**kwargs):
    item = {"t": 3, "quote": "选有船桨的那种，先不要下单", "move": "确认", "actor": "用户",
            "attribute": "船名", "value": "天青", "qualifiers": ["先不要下单"],
            "context": [{"t": 2, "quote": "天青自带船桨"}]}
    return {**item, **kwargs}


def _compile(*rows):
    packet = probe.Packet(topics=[{"topic": "渡河", "rows": list(rows)}])
    return probe.compile_groups(packet, _session())


def test_reply_with_prior_support_is_not_a_purchase_or_a_copy_of_the_proof():
    entries, stats = _compile(_decision())
    entry, = entries
    assert (entry.speaker, entry.turn, entry.support) == ("user", 3, (2,))
    assert (entry.attribute, entry.value, entry.qualifiers) == ("船名", "天青", ("先不要下单",))
    assert stats["across_roles"] == stats["from_context"] == 1
    rendered = json.dumps(asdict(entry), ensure_ascii=False)
    assert "quote" not in rendered and "context" not in rendered
    assert all(t.content.rstrip("。？") not in rendered for t in _session().turns)
    assert "先不要下单" in entry.line("2026-06-22")


@pytest.mark.parametrize("changes,reason", [
    ({"t": 0}, "order"),
    ({"t": 4}, "order"),
    ({"t": True}, "bad_row"),
    ({"speaker": "user"}, "bad_row"),
    ({"context": [{"t": 3, "quote": "选有船桨的那种"}]}, "order"),
    ({"context": [{"t": 1, "quote": "天青自带船桨"}]}, "proof"),
    ({"context": []}, "literal"),
    ({"qualifiers": ["已下单"]}, "literal"),
    ({"value": "风谷"}, "literal"),
    ({"quote": "我选天青"}, "proof"),
    ({"value": ""}, "empty"),
    ({"move": "埋点"}, "bad_row"),
    ({"actor": "买家123"}, "number"),
    ({"attribute": "船名\n改选"}, "shape"),
])
def test_invalid_support_or_row_fails_locally(changes, reason):
    rows, stats = _compile(_decision(**changes), _decision(), _decision())
    assert len(rows) == 1
    assert stats[reason] == stats["duplicate"] == 1
    assert stats["proposed"] == 3


@pytest.mark.parametrize("value", ["10.5", "110", "5", "110.50", "风谷", "110.5"])
def test_literal_match_checks_the_actual_turn_not_just_the_model_quote(value):
    rows, _ = _compile(_decision(t=2, quote="风谷载重110.5公斤", value=value,
                                 context=[], qualifiers=[], move="报告"))
    assert bool(rows) == (value in ("风谷", "110.5"))


def test_whole_turn_screen_drops_the_line_once_even_for_repeated_matches():
    session = Session("screen", "2026-06-22", [
        Turn("user", "这是会包含半角标点的句子。"),
        Turn("assistant", "到达站：ＡＢＣ 西二楼。"),
        Turn("user", "西站。"),
    ])
    lines = ["地点=西站", "说明=这是会包含半角标点的句子。", "属性=到达站 abc 西二楼"]
    kept, blocked = probe.screen_lines(session, lines)
    assert kept == ["地点=西站"]
    assert blocked == {"verbatim": 1, "compact": 1}


def test_packet_schema_references_typed_rows_and_the_control_is_offline(monkeypatch):
    import socket

    def reject_network(*args, **kwargs):
        pytest.fail("Unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", reject_network)
    schema = probe.Packet.model_json_schema()
    row = schema["$defs"]["Row"]
    assert row["additionalProperties"] is False
    assert {"value", "quote", "move", "t"} <= set(row["required"])
    assert probe.control() == {"rows": 2, "audit": {"proposed": 2, "from_context": 1,
                                                      "across_roles": 1}, "excluded": {}}


def test_group_probe_dependencies_in_both_source_manifests():
    root = Path(__file__).resolve().parents[1]
    names = {"scripts/probe_dialogue_groups.py", "tests/test_dialogue_groups.py"}
    manifest = (root / "MANIFEST.in").read_text(encoding="utf-8")
    assert names <= build_release.REQUIRED_FILES
    assert names <= set(manifest.split())
    assert "tests/test_dialogue_groups.py" in manifest.rsplit("prune tests", 1)[-1].split()
