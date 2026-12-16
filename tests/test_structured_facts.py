"""The compact extraction schema must preserve both semantic and storage safeguards."""
import json

import pytest
from pydantic import BaseModel, ValidationError

from lmem.llm.client import Completion, MockBackend
from lmem.memory.schema import Session, Turn
from systems.interactive import InteractiveMemory, LLMChoice
from systems.write import AtomOut, CompactAtomOut


@pytest.mark.parametrize("text,zh", [
    ("新设备叫 Sky，周三到货。", True),
    ("We meet at 东门 every Friday.", False),
    ("明日の会議は午後です。", False),
    ("회의는 金曜日입니다.", False),
    ("12345", False),
])
def test_prompt_uses_content_without_role_or_dataset_metadata(text, zh):
    import systems.write as writer

    turn = {"role": "user", "content": text, "session_id": "元数据不能决定语言"}
    expected = writer.EXTRACT_SYSTEM_ZH if zh else writer.EXTRACT_SYSTEM
    assert writer._extraction_prompt([turn]) == expected
    assert writer._extraction_prompt([dict(turn, role="assistant", session_id="other")]) == expected


def test_chinese_prompt_participates_in_cache_identity(monkeypatch):
    import systems.write as writer

    group = {"sessions": [Session("s", "2026-05-10", [Turn("user", "我很喜欢手工纸。")])]}
    original = writer._group_cache_key(group)
    monkeypatch.setattr(writer, "EXTRACT_SYSTEM_ZH", writer.EXTRACT_SYSTEM_ZH + " changed")
    assert writer._group_cache_key(group) != original


def test_compact_contract_only_removes_help_text():
    original = BaseModel.model_json_schema.__func__(AtomOut)
    compact = AtomOut.model_json_schema()
    assert len(json.dumps(compact)) < len(json.dumps(original))
    for definition in [original, *original["$defs"].values()]:
        definition.pop("title", None)
        for prop in definition.get("properties", {}).values():
            prop.pop("title", None)
            prop.pop("description", None)
    assert compact == original
    with pytest.raises(ValidationError):
        AtomOut.model_validate({"atoms": [{"predicate": "event", "object": "missing evidence"}]})


class StructuredWriter(MockBackend):
    def __init__(self, atoms):
        self.atoms = atoms
        self.calls = 0

    def complete(self, *, task, schema, **kwargs):
        self.calls += 1
        assert task == "extract" and schema is CompactAtomOut
        result = schema.model_validate({"atoms": self.atoms})
        return Completion(data=result, text=result.model_dump_json(), finish_reason="stop")


def test_structured_fields_and_offsets_survive_removal_of_sources():
    session = Session("pottery", "2026-03-11", [
        Turn("user", "上个月我参加了陶艺体验课，花了190元，课程持续75分钟。"),
        Turn("assistant", "我查到两个工作室供你参考。苇岸在南门外，枫亭在河边。"),
    ])
    writer = StructuredWriter([
        dict(predicate="attended", object="陶艺体验课 | 费用=190元 | 时长=75分钟",
             kind="event", quote="陶艺体验课，花了190元", date="2026-02", importance=0.8),
        dict(predicate="suggested_studios", object="工作室 | 1 苇岸=南门外 | 2 枫亭=河边",
             kind="other", quote="苇岸在南门外", date="", importance=0.6),
    ])
    with InteractiveMemory(LLMChoice("openai", "test", api_key="placeholder"), backend=writer,
                           source_retention_minutes=0) as m:
        assert m.ingest_session(session)["extract_status"] == "ok"
        assert writer.calls == 1
        cards = {c.predicate: c for c in m.store.all_cards()}
        event = cards["attended"]
        assert (event.event_time, event.time_precision, event.subject) == ("2026-02", "month", "user")
        assert "190元" in event.value and "75分钟" in event.value
        advice = cards["suggested_studios"]
        assert (advice.subject, advice.assertion_type) == ("assistant", "assistant_statement")
        assert "苇岸=南门外" in advice.value and "枫亭=河边" in advice.value
        for card, atom in zip((event, advice), writer.atoms):
            loc, = m.sources.reference_locations(card.id)
            assert loc["role"] == card.subject
            assert session.turns[loc["turn_index"]].content[loc["start"]:loc["end"]] == atom["quote"]
            assert atom["quote"] not in card.content
            assert not m.sources.evidence_for(card.id)
        assert m.store.conn.execute("SELECT count(*) FROM source_messages WHERE content<>''").fetchone() == (0,)


def test_grouped_object_does_not_bypass_existing_copy_and_anchor_guards():
    text = "The maple leaf is on the west wall and the other decorations are opposite the main gate."
    rows = [dict(predicate="decoration", object="maple | location=" + text, kind="other",
                 quote="maple leaf", importance=.7, date=""),
            dict(predicate="fee", object="tour | cost=80", kind="event",
                 quote="costs eighty dollars", importance=.6, date="")]
    writer = StructuredWriter(rows)
    with InteractiveMemory(LLMChoice("openai", "test", api_key="placeholder"), backend=writer,
                           source_retention_minutes=0) as m:
        result = m.ingest_session(Session("gallery", "2026-04-02", [Turn("assistant", text)]))
        assert result["atoms_skipped_source_copy"] == 1
        assert not m.store.all_cards()
