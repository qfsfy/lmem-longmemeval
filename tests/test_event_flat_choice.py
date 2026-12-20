"""Numbered assistant entries may be reordered, combined or withheld by extraction."""

from dataclasses import replace
import json

import pytest

from lmem.llm.client import Completion, MockBackend
from lmem.memory.events import EventFrame
from lmem.memory.fact_context import followup_facts, recent_facts
from lmem.memory.schema import Session, Turn
from systems.interactive import InteractiveMemory, LLMChoice
from systems.reply_repair import index_sections

LIST = """候选菜单
1. **Pine Cove** — near the pier
2. **Lakewood** — by the station
3. **雾林** — 需提前约席
4. **枫湾** — 日落前抵达"""
ITEMS = ("枫湾、雾林 / 提前预订", "Lakewood, Pine Cove")
PRIOR = Session("places", "2028-02-26", [Turn("assistant", LIST)], conversation_id="plan")


class Digest(MockBackend):
    def __init__(self, items=ITEMS):
        self.items = items
        self.prompts = []

    def complete(self, *, task, schema, user, **kwargs):
        assert task == "extract"
        self.prompts.append(user)
        reply = dict(turn=0, topic="venues", items=list(self.items), quote="Pine Cove")
        data = schema(atoms=[], replies=[reply] if len(self.prompts) == 1 else [])
        return Completion(data=data, text=data.model_dump_json())


def follow(text, *, other=False):
    return Session("order", "2028-03-01", [Turn("user", text)], conversation_id="other" if other else "plan")


def memory(db=":memory:", *, items=ITEMS, **options):
    return InteractiveMemory(LLMChoice("mock"), backend=Digest(items), store_path=str(db),
                             source_retention_minutes=0, source_excerpts=False, source_recall=False, **options)


@pytest.mark.parametrize("text,selected,day", [
    ("我昨天预订了第二个。", "Lakewood", "2028-02-29"),
    ("前天我选了第一项。", "Pine Cove", "2028-02-28"),
    ("I chose the 3rd option two days ago.", "雾林", "2028-02-28"),
    ("I reserved the first one.", "Pine Cove", ""),
    ("I chose the last one yesterday.", "枫湾", "2028-02-29"),
    ("I chose the FIRST one.", "Pine Cove", ""),
    ("I chose the ２nd choice.", "Lakewood", ""),
    ("我预订了最后一项。", "枫湾", ""),
    ("我买了第３个。", "雾林", ""),
    ("I booked the second option on 2028-02-27.", "Lakewood", "2028-02-27"),
])
def test_flat_position_survives_reopen_and_erases_with_the_source(tmp_path, text, selected, day):
    db = tmp_path / "plan.db"
    with memory(db) as m:
        m.ingest_session(PRIOR)
        card, = m.store.all_cards()
        assert card.event.section_labels == (("Pine Cove", "Lakewood", "雾林", "枫湾"),)
        assert card.event.items == ITEMS and LIST not in card.content
        assert not m.store.conn.execute("SELECT 1 FROM source_messages WHERE content <> ''").fetchone()
    with memory(db) as m:
        m.backend.prompts.append(None)
        session = follow(text)
        (cid, hint), = followup_facts(m.store, session)
        assert cid == card.id and json.loads(hint)["mentioned_item"]["label"] == selected
        m.ingest_session(session)
        assert len(m.backend.prompts) == 2
        assert "by the station" not in m.backend.prompts[-1]
        later, = [c for c in m.store.all_cards() if c.session_id == "order"]
        assert later.kind == "fact" and later.value == selected and later.event_time == day
        assert m.store.fact_dependents([card.id]) == {later.id: [card.id]}
        assert {r["session_id"] for r in m.sources.reference_locations(later.id)} == {"order", "places"}
        m.sources.purge_session("places", preview=False)
        assert not m.store.all_cards()


def test_non_positional_turn_keeps_details_and_no_order_hint():
    with memory() as m:
        m.ingest_session(PRIOR)
        _, raw = followup_facts(m.store, follow("I have been there."))[0]
        hint = json.loads(raw)
        assert tuple(hint["items"]) == ITEMS
        assert not {"mentioned_item", "group"}.intersection(hint)


@pytest.mark.parametrize("turns", [
    [],
    [Turn("assistant", "I chose the first one.")],
    [Turn("user", "我选了第一个。"), Turn("user", "不，第二个。")],
])
def test_explicit_reserve_does_not_authorize_a_non_user_or_ambiguous_turn(turns):
    with memory() as m:
        m.ingest_session(PRIOR)
        session = replace(follow(""), turns=turns)
        hints = recent_facts(m.store, session, max_tokens=640, reply_reserve=280)
        assert not any("mentioned_item" in json.loads(raw) for _, raw in hints)


@pytest.mark.parametrize("text", [
    "She chose the second one.", "I considered the second option.", "We chose the third one.",
    "我选了第二个或第三个。", "我可能会预订第二项。", "I chose the 2st option.",
    "I chose the second option in group 1.", "I chose the fourth choice of group 2.",
    "I chose the sixth one.", "I chose the 0th one.", "I reserved the first one for Ben.",
    "I picked the first one and the second one.", "I chose the 2nd one instead of the 1st.",
])
def test_unverified_event_cannot_be_assigned_a_name(text):
    with memory() as m:
        m.ingest_session(PRIOR)
        prior, = m.store.all_cards()
        m.ingest_session(follow(text))
        assert not m.store.fact_dependents([prior.id])
        assert not any(c.value in prior.event.section_labels[0] for c in m.store.all_cards() if c.id != prior.id)


@pytest.mark.parametrize("mode", ["other", "newer", "purged", "missing", "question"])
def test_require_a_visible_immediately_preceding_numbered_turn(mode):
    items = (ITEMS[0], "Pine Cove") if mode == "missing" else ITEMS
    with memory(items=items) as m:
        m.ingest_session(PRIOR)
        prior, = m.store.all_cards()
        if mode == "newer":
            m.ingest_session(replace(PRIOR, session_id="new", turns=[Turn("user", "Next topic.")]))
        if mode == "purged":
            m.sources.purge_session(PRIOR.session_id, preview=False)
        text = "Should I book the second one?" if mode == "question" else "I booked the second one."
        session = follow(text, other=mode == "other")
        if mode != "question":
            assert not [r for _, r in followup_facts(m.store, session) if "mentioned_item" in r]
        m.ingest_session(session)
        assert not m.store.fact_dependents([prior.id])


@pytest.mark.parametrize("altered", [
    LIST.replace("2. ", "5. "), LIST.replace("2. ", "- "), LIST.replace("1. ", "2. "),
    LIST.replace("**雾林**", "**枫湾**"), LIST.replace("3. ", "  3. "), LIST + "\nPassword: 1214",
    LIST.replace("1. ", "1. - ").replace("2. ", "2. - "),
    LIST + "\n5、骤雨", LIST + "\n5.**Cloud** — $19", LIST + "\n（５）云间",
    LIST + "\n五、南岸", LIST + "\n⑤ 北巷", LIST + "\n  - 备选：南亭",
])
def test_do_not_manufacture_an_order_for_mixed_or_ambiguous_lists(altered):
    assert not index_sections(EventFrame("venues", items=ITEMS), altered).layout


@pytest.mark.parametrize("extra", [
    "5: **Rivergate** — bring lunch", "５：新桥", "5 - Meadow", "5 **Rockpool**",
    "5。静湖", "  A) **South Hill**", "**5.** Riverside",
])
def test_unparsed_tail_cannot_turn_the_penultimate_entry_into_the_last(extra):
    with memory() as m:
        m.ingest_session(replace(PRIOR, turns=[Turn("assistant", LIST + "\n" + extra)]))
        prior, = m.store.all_cards()
        assert prior.event.items == ITEMS and not prior.event.layout
        assert not m.store.conn.execute("SELECT 1 FROM source_messages WHERE content <> ''").fetchone()
        session = follow("I chose the last one.")
        assert not any("mentioned_item" in json.loads(raw) for _, raw in followup_facts(m.store, session))
        m.ingest_session(session)
        assert not m.store.fact_dependents([prior.id])
        assert not any(c.value == "枫湾" for c in m.store.all_cards())


def test_only_numbered_rows_define_the_order_even_with_blank_lines_and_gaps():
    frame = EventFrame("venues", items=(ITEMS[0], "Pine Cove"))
    assert index_sections(frame, LIST.replace("\n", "\r\n\r\n")).section_labels == (
        ("Pine Cove", None, "雾林", "枫湾"),)
    for mixed in ("1: Extra\n" + LIST, "A) Extra\n" + LIST, LIST.replace("2. ", "2: Extra\n2. ")):
        assert index_sections(frame, mixed) == frame


@pytest.mark.parametrize("text", [
    "I chose the fırst one.", "I booked the fıfth option.",
    "I chose the second option in the fırst group.", "I chose the 2st option.",
    "I chose the first option from the last group.", "我选了第十一组的第二项。",
])
def test_unrecognized_ordinals_leave_no_position_hint_or_binding(text):
    with memory() as m:
        m.ingest_session(PRIOR)
        prior, = m.store.all_cards()
        session = follow(text)
        assert not any("mentioned_item" in json.loads(raw) for _, raw in followup_facts(m.store, session))
        m.ingest_session(session)
        assert "mentioned_item" not in m.backend.prompts[-1]
        assert not m.store.fact_dependents([prior.id])
        assert not any(c.value in prior.event.section_labels[0] for c in m.store.all_cards() if c.id != prior.id)


def test_no_unsupported_extra_item_or_label_after_filtering():
    valid = index_sections(EventFrame("venues", items=ITEMS), LIST)
    partial = valid.with_items((None, ITEMS[1]))
    assert partial.section_labels == (("Pine Cove", "Lakewood", None, None),)
    assert EventFrame.restore(partial.serialize(partial.render()), partial.render()) == partial
    appended = EventFrame("venues", items=(*ITEMS, "Rivergate"))
    assert not index_sections(appended, LIST).layout
    with pytest.raises(ValueError):
        EventFrame.restore(dict(appended.as_dict(), layout=valid.layout), appended.render())
