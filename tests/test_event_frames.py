"""Extraction contracts. These examples do not require a model service or a corpus."""
from dataclasses import asdict, replace
import json
import sqlite3

import pytest

from lmem.config import ModelConfig
from lmem.llm.client import Completion, MockBackend, _schema_instructions
from lmem.memory.events import EventFrame, anchored_time, event_time
from lmem.memory.fact_context import followup_facts, recent_facts
from lmem.memory.input_pipeline import estimate_tokens
from lmem.memory.schema import MemoryCard, Session, Turn, CARD_COLUMNS
from lmem.memory.source_copy import SourceCopyGuard
from lmem.memory.store import MemoryStore
from systems.interactive import InteractiveMemory, LLMChoice
from systems.write import (AtomOut, CompactAtomOut, CompactReferencedAtomOut, ReferencedAtomOut,
                           _complete_prefix, _lenient_atoms, atom_to_card,
                           extract_atoms_with_status)


def _event(**overrides):
    return dict(dict(predicate="lent", object="North crane", kind="event", date="",
                     quote="lent the North crane", importance=0.65, subject="Lise",
                     fields=["to=Kai", "when=yesterday", "daily cost=about €40",
                             "duration=3 days", "operator=Jo", "operator=Sam"]), **overrides)


def _reply(**overrides):
    return dict(dict(topic="Possible pickup sites", turn=1, quote="Brighton",
                     items=["Brighton | open 07:30", "Hove | only after 11:00"]), **overrides)


def _history(text="Yesterday Lise lent the North crane to Kai for 3 days, at about €40 a day. Operators Jo and Sam."):
    return Session("story", "2024-03-01", [
        Turn("user", text),
        Turn("assistant", "You could collect it in Brighton at 07:30, or in Hove only after 11:00.")])


class _Backend(MockBackend):
    def __init__(self, data):
        self.payload = data

    def complete(self, *, task, schema, **kw):
        assert task == "extract"
        return Completion(data=schema.model_validate(self.payload), text=json.dumps(self.payload))


def _extract(atoms=(), replies=(), session=None):
    backend = _Backend(dict(atoms=atoms, replies=replies))
    return extract_atoms_with_status(backend, ModelConfig(), session or _history())


def test_frame_roundtrip_from_structured_extraction_to_reopened_file_without_sources(tmp_path):
    history = _history()
    result = _extract([_event()], [_reply()])
    assert result.detail["model_calls"] == 1
    path = tmp_path / "frame.sqlite3"
    with MemoryStore(path) as store:
        for atom in result.atoms:
            card = atom_to_card(atom, history)
            assert store.add_card(card) == "inserted"
            assert len(card.to_row()) == len(CARD_COLUMNS)
        # This isolated store never initialized a source repository at all.
        assert not store.conn.execute("SELECT 1 FROM sqlite_master WHERE name='source_messages'").fetchone()
    with MemoryStore(path) as reopened:
        user, assistant = sorted(reopened.all_cards(), key=lambda c: c.turn_start)
        assert user.subject == "Lise" and user.event.focus == "North crane"
        assert user.observed_at == "2024-03-01" and user.event_time == "2024-02-29"
        assert user.time_precision == "day"
        assert [arg.value for arg in user.event.arguments if arg.role == "operator"] == ["Jo", "Sam"]
        assert user.event.arguments[2].value == "about €40"
        assert "when=yesterday" in user.value and "duration=3 days" in user.content
        assert assistant.assertion_type == "assistant_statement"
        assert assistant.subject == "assistant" and assistant.event_time == ""
        assert list(assistant.event.items) == _reply()["items"]
        assert not assistant.event.arguments
        for card in (user, assistant):
            data = json.dumps(asdict(card))
            assert MemoryCard(**json.loads(data)) == card
            assert card.event.render() == card.value
            assert card.brief()["event"] == card.event.as_dict()
            assert "quote" not in data and "source_ids" not in data and "source_refs" not in data
            assert all(t.content not in data for t in history.turns)


def test_ingestion_leaves_arguments_but_neither_messages_nor_evidence_text():
    backend = _Backend(dict(atoms=[_event()], replies=[_reply(turn="T1")]))
    with InteractiveMemory(LLMChoice("mock"), backend=backend, source_retention_minutes=0,
                           store_path=":memory:", source_recall=False, source_excerpts=False) as m:
        assert m.ingest_session(_history())["extract_status"] == "ok"
        assert not m.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()
        events = [c for c in m.store.all_cards() if c.event]
        assert len(events) == 2
        for c in events:
            refs = m.sources.reference_locations(c.id)
            assert refs and refs[0]["role"] == ("assistant" if c.event.items else "user")
            assert "quote" not in refs[0]
        m.sources.purge_session("story", preview=False)
        assert not m.store.conn.execute("SELECT 1 FROM cards WHERE event_data<>''").fetchone()


def test_fresh_reader_can_answer_after_source_expiry_and_restart(tmp_path):
    # Unlike constructing an empty store by hand, this exercises the real
    # writer, source expiry, database migration checks and product read path.
    messages = []

    class Reader(MockBackend):
        def complete(self, *, task, schema, user, **kwargs):
            assert task == "generate"
            messages.append(user)
            answer = schema(answer="Hove, after 11:00.", citations=[1])
            return Completion(data=answer, text=answer.model_dump_json(), finish_reason="stop")

    opts = dict(llm=LLMChoice("openai", "test", api_key="placeholder"),
                store_path=str(tmp_path / "chat.db"), verify=False, source_retention_minutes=0,
                source_excerpts=False, source_recall=False)
    with InteractiveMemory(backend=_Backend(dict(atoms=[_event()], replies=[_reply()])), **opts) as writer:
        assert writer.ingest_session(_history())["extract_status"] == "ok"
    with InteractiveMemory(backend=Reader(), **opts) as reader:
        assert not reader.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()
        assert all(not reader.sources.evidence_for(c.id) for c in reader.store.all_cards())
        reader.answer("Which pickup site did you suggest after Brighton?", "2024-03-02")
    prompt, = messages
    assert "[assistant statement]" in prompt and "Hove | only after 11:00" in prompt
    assert all(t.content not in prompt for t in _history().turns)
    assert "You could collect" not in prompt and "lent the North crane" not in prompt


def _pickup_options(count):
    h = _history()
    choices = [f"Pier {i} | opens 09:{i:02} | limit {i*3} kg | fee £{i+5}"
               for i in range(1, count + 1)]
    names = " ".join(f"Pier {i} opens at 09:{i:02} for parcels up to {i*3} kilograms and costs £{i+5}."
                     for i in range(1, count + 1))
    first = replace(h, conversation_id="desk", turns=[
        h.turns[0], Turn("assistant", h.turns[1].content + " " + names)])
    follow = Session("arrival", "2024-03-02", [Turn("user", "We tried the second site today.")],
                     conversation_id="desk")
    return first, _reply(items=_reply()["items"] + choices), follow


@pytest.mark.parametrize("count", [0, 16])
def test_followup_preserves_reply_boundaries_and_links_a_named_choice_after_erasure(count):
    first, offer, follow = _pickup_options(count)
    data = dict(atoms=[_event()], replies=[offer])
    backend = _Backend(data)
    with InteractiveMemory(LLMChoice("mock"), backend=backend, source_retention_minutes=0,
                           store_path=":memory:", source_recall=False, source_excerpts=False) as m:
        assert m.ingest_session(first)["extract_status"] == "ok"
        hints = followup_facts(m.store, follow)
        assert sum(estimate_tokens(line + "\n") for _, line in hints) <= 640
        facts = {cid: json.loads(line) for cid, line in hints}
        offer_id, = [cid for cid, obj in facts.items() if obj.get("items")]
        event, = [obj for obj in facts.values() if obj.get("fields")]
        assert event["value"] == "North crane" and "duration=3 days" in event["fields"]
        assert facts[offer_id]["speaker"] == "assistant"
        assert facts[offer_id]["items"] == offer["items"]
        if count:
            assert estimate_tokens(dict(hints)[offer_id]) > 360
            assert offer_id not in dict(recent_facts(m.store, follow))
            for other in (replace(follow, conversation_id="other"),
                          replace(follow, turns=[Turn("user", "An unrelated long message. " * 60)]),
                          replace(follow, turns=[Turn("assistant", "More options?")]),
                          replace(follow, turns=follow.turns * 2)):
                assert offer_id not in dict(followup_facts(m.store, other))
        assert m.store.conn.execute("SELECT count(*) FROM source_messages WHERE content<>''").fetchone()[0] == 0
        # The model carried the complete option name but omitted its F label.
        data.update(atoms=[_event(subject="user", predicate="visited", object="Hove",
                                  quote="second site", fields=["when=today"])], replies=[])
        assert m.ingest_session(follow)["extract_status"] == "ok"
        child, = [x for x in m.store.all_cards() if x.session_id == "arrival" and x.event]
        assert child.event_time == "2024-03-02"
        assert m.store.fact_dependents([offer_id]) == {child.id: [offer_id]}
        m.store.apply_forget("remove-offer", [offer_id], [], "2024-03-03")
        assert m.store.get(child.id).forgotten


@pytest.mark.parametrize("multiple", [False, True])
def test_oversize_or_ambiguous_lists_do_not_get_replaced_by_stale_options(multiple):
    first, offer, follow = _pickup_options(0 if multiple else 26)
    data = dict(atoms=[], replies=[_reply(turn=0, quote="Rye", items=["Rye", "York"])])
    with InteractiveMemory(LLMChoice("mock"), backend=_Backend(data), source_retention_minutes=0,
                           store_path=":memory:", source_recall=False, source_excerpts=False) as m:
        m.ingest_session(Session("older", "2024-02-19", [Turn("assistant", "I suggest Rye or York.")],
                                 conversation_id="desk"))
        assert len(followup_facts(m.store, follow)) == 1
        replies = [offer]
        if multiple:
            replies.append(_reply(topic="Opening hours", quote="Hove", items=["07:30", "after 11:00"]))
        data.update(atoms=[_event()], replies=replies)
        assert m.ingest_session(first)["extract_status"] == "ok"
        assert len(recent_facts(m.store, follow, max_tokens=2000)) == len(replies) + 2
        (_, line), = followup_facts(m.store, follow)
        assert json.loads(line)["speaker"] == "user"


def test_empty_intervening_turn_does_not_unlock_the_budget_for_an_older_reply():
    first, offer, follow = _pickup_options(16)
    data = dict(atoms=[_event()], replies=[offer])
    with InteractiveMemory(LLMChoice("mock"), backend=_Backend(data), source_retention_minutes=0,
                           store_path=":memory:", source_recall=False, source_excerpts=False) as m:
        m.ingest_session(first)
        assert len(followup_facts(m.store, follow)) == 2
        data.update(atoms=[], replies=[])
        m.ingest_session(Session("next", first.date, [Turn("user", "Thanks!")], conversation_id="desk"))
        assert followup_facts(m.store, follow) == recent_facts(m.store, follow)


def test_old_table_and_snapshot_remain_readable(tmp_path):
    path = tmp_path / "old.db"
    old = MemoryCard("atom", "old compact record", value="old compact record")
    with MemoryStore(path) as store:
        assert store.add_card(old) == "inserted"
    con = sqlite3.connect(path)
    try:
        con.execute("ALTER TABLE cards DROP COLUMN event_data")
        con.commit()
    finally:
        con.close()
    with MemoryStore(path) as upgraded:
        assert upgraded.get(old.id) == old == MemoryCard.from_row(old.to_row()[:-1])
        assert "event" not in old.brief()
        assert upgraded.add_card(atom_to_card(_extract([_event()]).atoms[0], _history())) == "inserted"
    with MemoryStore(path) as reopened:
        assert len(reopened.all_cards()) == 2


def test_no_second_hidden_payload_or_arbitrary_metadata():
    card = atom_to_card(_extract([_event()]).atoms[0], _history())
    with pytest.raises(ValueError):
        replace(card, value="other").to_row()
    with pytest.raises(ValueError):
        EventFrame.restore({"focus": "other", "arguments": [], "items": []}, card.value)
    frame = EventFrame.restore(dict(card.event.as_dict(), quote="untrusted"), card.value)
    assert "untrusted" not in frame.serialize(card.value)


@pytest.mark.parametrize("reply,reason", [
    (_reply(turn=0, quote="North crane"), "wrong_reply_speaker"),
    (_reply(turn=9), "unknown_source"),
    (_reply(quote="unmentioned place"), "unsupported_quote"),
    (_reply(items=[]), "empty_object"),
    (_reply(items=["A" * 2100]), "object_too_long"),
])
def test_reply_needs_real_assistant_turn_and_exact_anchor(reply, reason):
    result = _extract([_event()], [reply])
    assert len(result.atoms) == 1 and result.atoms[0]["subject"] == "Lise"
    assert result.detail["rejection_reasons"] == {reason: 1}


def test_legacy_atom_cannot_claim_assistant_spoke_in_a_user_turn():
    result = _extract([_event(subject="assistant", assertion_type="assistant_statement")], [_reply()])
    assert len(result.atoms) == 1 and result.atoms[0]["quote"] == "Brighton"
    assert result.detail["rejection_reasons"] == {"wrong_reply_speaker": 1}


def test_truncated_response_does_not_launder_an_unquoted_event_argument():
    def recover(fields):
        return _complete_prefix('{"atoms":[' + json.dumps(_event(fields=fields)) + ',{"predicate":"')

    assert recover([])[0]["object"] == "North crane"
    assert not recover(["cost=€91"])


def test_optional_occurrence_field_is_projected_once_and_survives_relaxed_decoding():
    item = _event(when="yesterday", fields=["duration=3 days"])
    atom, = _extract([item]).atoms
    card = atom_to_card(atom, _history())
    assert card.event.when == "yesterday" and card.event_time == "2024-02-29"
    assert card.value == "North crane | when=yesterday | duration=3 days"
    assert _extract([dict(item, fields=["when=yesterday", "duration=3 days"])]).atoms == [atom]
    parsed, = _lenient_atoms(json.dumps(dict(atoms=[item])))
    assert parsed["_event"] == atom["_event"]
    assert EventFrame.from_fields("小船", ["时长=2小时"], "昨天").render() == "小船 | 时间=昨天 | 时长=2小时"
    assert not EventFrame.from_fields("show", ["when=tomorrow"], "today").when


def test_blank_items_preserve_positions_without_creating_an_empty_reply():
    item = _reply(items=["Brighton", " ", "Hove"])
    atom, = _extract([], [item]).atoms
    assert atom_to_card(atom, _history()).event.items == ("Brighton", None, "Hove")
    assert not _extract([], [_reply(items=["", " "])]).atoms


def test_lenient_schema_keeps_the_valid_parts_but_never_stringifies_a_record():
    parts = _lenient_atoms(json.dumps(dict(
        atoms=[_event(), _event(object={"quote": "must not be stored"}), _event(fields=[{}])],
        replies=[_reply(turn="T1"), _reply(turn=False), _reply(items=[{}])])))
    assert len(parts) == 4
    assert not parts[1]["object"] and not parts[2]["object"]
    assert parts[0]["_event"]["arguments"][2] == {"role": "daily cost", "value": "about €40"}
    assert parts[-1]["_event"]["items"] == _reply()["items"]
    assert parts[-1]["source_ids"] == ["T1"]


def test_extraction_language_suffix_leaves_reader_protocol_unchanged():
    wire = _schema_instructions(AtomOut, "extract", "Read each turn")
    assert "source languages" in wire
    assert _schema_instructions(AtomOut, "generate", "English") == _schema_instructions(AtomOut)
    assert _schema_instructions(AtomOut, "extract", "请抽取") == _schema_instructions(AtomOut)


@pytest.mark.parametrize("prior", [True, False])
@pytest.mark.parametrize("detailed", [True, False])
def test_one_request_with_compact_and_detailed_protocols_and_the_same_event_projection(detailed, prior):
    requests = []
    user = _event() if detailed else _event(object="North crane | " + " | ".join(_event()["fields"]), fields=[])

    class Backend(_Backend):
        def complete(self, *, schema, system, **kwargs):
            requests.append((schema, system))
            return super().complete(schema=schema, **kwargs)

    context = [("hint", json.dumps(dict(value="Harbour", subject="Lee")))] if prior else []
    result = extract_atoms_with_status(Backend(dict(atoms=[user])), ModelConfig(), _history(),
                                       fact_context=context, detailed_events=detailed)
    schema, prompt = requests[0]
    assert len(requests) == result.detail["model_calls"] == 1
    expected = (ReferencedAtomOut if prior else AtomOut) if detailed else (
        CompactReferencedAtomOut if prior else CompactAtomOut)
    assert schema is expected
    wire = _schema_instructions(schema, "extract", prompt)
    assert ("antecedents" in wire) == prior
    assert ('"replies"' in prompt) == ('"replies"' in wire) == detailed
    assert ('"fields"' in wire) == ('"when"' in wire) == detailed
    assert ("source languages" in wire) == detailed
    card = atom_to_card(result.atoms[0], _history())
    assert card.event.when == "yesterday" and card.event.focus == "North crane"
    assert card.event.render() == "North crane | " + " | ".join(_event()["fields"])
    assert card.event_time == "2024-02-29"
    assert [arg.value for arg in card.event.arguments if arg.role == "operator"] == ["Jo", "Sam"]


def test_compact_projection_retains_unknown_attributes_and_only_decodes_explicit_lists():
    value = "灯 | 高度=12 cm | 型号 = Z | 另配底座 | http://x.test?q=abc"
    frame = EventFrame.from_compact(value)
    assert frame.render() == value
    assert [a.role for a in frame.arguments] == ["高度", "", "", ""]
    for detail in ("1 red | 3 blue", "length=3m | color=green", "1.5 | 2.6", "2024 event | 2025 event"):
        assert EventFrame.from_compact("topic | " + detail, assistant=True) is None
    assert EventFrame.from_compact("choices |   | yellow") is None
    value = "Sites | 1 Brighton = opens 07:30 | 2 Hove = after 11:00"
    item = _event(kind="other", object=value, assertion_type="assistant_statement",
                  quote="Brighton", fields=[], predicate="pickup_sites")
    event, = _extract([item]).atoms
    card = atom_to_card(event, _history())
    assert card.event.render() == value and card.event.items[1] == "2 Hove = after 11:00"
    assert card.subject == "assistant"
    user, = _extract([dict(item, quote="North crane", assertion_type="fact")]).atoms
    assert not user.get("_event")


def test_no_embedded_source_clause_survives_inside_an_argument_or_reply():
    history = _history("I bought the car.")
    guard = SourceCopyGuard(history)
    for frame in (EventFrame.from_fields("asset", ["reason=I bought the car."]),
                  EventFrame("offer", items=("I bought the car.",))):
        assert guard.matches(dict(object=frame.render(), _event=frame.as_dict()))


@pytest.mark.parametrize("text,parts", [
    ("The revised entry permits are valid for three days after registration.",
     ("The revised entry", "permits are valid", "for three days", "after registration")),
    ("路口临时调整通行方向，靠近车站的车辆需要从南门出发。",
     ("路口临时调整", "通行方向", "靠近车站的车辆", "需要从南门出发")),
    ("Keep in mind that the ferry service will not run on Mondays and bookings are void on national holidays.",
     ("Keep in mind that", "the ferry service will not", "run on Mondays and", "bookings are void on national holidays")),
])
def test_attribute_labels_cannot_hide_a_split_transcript(text, parts):
    guard = SourceCopyGuard(_history(text))
    assert all(not guard.matches({"object": part}) for part in parts)
    topic, *values = parts
    event = EventFrame.from_fields(topic, [f"item={v}" for v in values])
    reply = EventFrame("options", items=(f"{topic} / feature={values[0]}",
                                         f"{values[1]} / condition={values[2]}"), group=(1, 1))
    for frame in (event, reply):
        raw = dict(object=frame.render(), _event=frame.as_dict(),
                   quote=topic, assertion_type="assistant_statement")
        assert guard.matches(raw)
        assert guard.admissible_reply(raw) is None


def test_short_names_in_real_argument_slots_remain_publishable():
    guard = SourceCopyGuard(_history("For this project Mae will give two spare tickets to Eli on Friday."))
    event = EventFrame.from_fields("tickets", ["giver=Mae", "recipient=Eli", "quantity=2", "day=Friday"])
    assert not guard.matches(dict(object=event.render(), _event=event.as_dict()))


@pytest.mark.parametrize("anchor,expect_kept", [("Brighton", True), ("personal account", False)])
def test_reply_copy_filter_rechecks_the_whole_result_and_anchor(anchor, expect_kept):
    copied = "Always put the date and fare on your personal account statement."
    text = copied + " Brighton opens at seven, and Hove reopens after lunch."
    session = Session("boxes", "2026-06-01", [Turn("assistant", text)])
    reply = _reply(turn=0, quote=anchor, items=[copied, "Brighton | 7 am", "Hove | afternoon"])
    with InteractiveMemory(LLMChoice("mock"), backend=_Backend(dict(atoms=[], replies=[reply])),
                           source_retention_minutes=0, store_path=":memory:") as m:
        info = m.ingest_session(session)
        cards = [c for c in m.store.all_cards() if c.event]
        assert len(cards) == int(expect_kept)
        assert info["reply_items_withheld"] == int(expect_kept)
        assert info["atoms_skipped_source_copy"] == int(not expect_kept)
        if expect_kept:
            card, = cards
            assert copied not in str(asdict(card))
            assert card.event.items == (None, "Brighton | 7 am", "Hove | afternoon")
            assert "[item omitted]" in card.content
            assert MemoryCard.from_row(card.to_row()) == card
        assert not m.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()


def test_copy_check_never_removes_an_event_condition_or_a_copied_reply_topic():
    text = "Conditions are subject to change without any advance notice."
    guard = SourceCopyGuard(_history(text))
    for frame in [EventFrame.from_fields("offer", ["if=" + text, "count=4"]),
                  EventFrame(text, items=("safe", text))]:
        atom = dict(object=frame.render(), _event=frame.as_dict(), quote="safe",
                    assertion_type="assistant_statement")
        assert guard.matches(atom)
        assert guard.admissible_reply(atom) is None


@pytest.mark.parametrize("when,expected", [
    ("yesterday", "2024-02-29"), ("明天", "2024-03-02"),
    ("two weeks ago", "2024-02-16"), ("in 2 days", "2024-03-03"),
    ("前天", "2024-02-28"), ("三周前", "2024-02-09"),
    ("last month", "2024-02"), ("上个月", "2024-02"), ("明年", "2025"),
    ("2020年2月29日", "2020-02-29"), ("February 28th, 2025", "2025-02-28"),
    ("2024/02/28", "2024-02-28"), ("2025-02-29", ""),
    ("2 days after graduation", ""), ("大约四天前", ""), ("每周二", ""),
    ("two weeks", ""), ("1 month ago", "2024-02"), ("7:30", ""),
])
def test_direct_relative_dates_only(when, expected):
    frame = EventFrame.from_fields("show", [f"when={when}"])
    assert anchored_time(frame, "2024-03-01", "Time: " + when) == expected
    assert not anchored_time(frame, "", when)
    assert not anchored_time(frame, "2024-03-01", "no reference")


@pytest.mark.parametrize("time,text", [
    ("2 days ago", "12 days ago"), ("yesterday", "the day before yesterday"),
    ("昨天", "不是昨天"), ("2 days ago", "about 2 days ago"),
    ("三天前", "十三天前"), ("today", "today and earlier today"),
    ("前天", "大前天"), ("2 weeks ago", "less than 2 weeks ago"),
])
def test_no_clipped_or_ambiguous_temporal_anchor(time, text):
    frame = EventFrame.from_fields("show", [f"时间={time}"])
    assert not anchored_time(frame, "2024-03-01", text)


def test_no_borrowed_temporal_anchor_from_neighboring_sentence():
    event = EventFrame.from_fields("day trip", ["when=yesterday"])
    assert not anchored_time(event, "2024-03-01", "A day trip. Yesterday there was rain.", "day trip")
    month = EventFrame.from_fields("concert", ["when=last month"])
    assert anchored_time(month, "2025-01-09", "A concert last month", "concert") == "2024-12"


@pytest.mark.parametrize("when,text,quote,proposed,expected", [
    ("last six weeks", "I read books over the last six weeks.", "books", "2024-03-01", ""),
    ("three days ago", "About three days ago I paid.", "paid", "2024-02-27", ""),
    ("yesterday", "I paid. Yesterday I went out.", "paid", "2024-02-29", ""),
    ("三天后", "交货三天后我付款了", "付款", "2024-03-04", ""),
    ("三天后", "从今天起三天后我付款", "付款", "", "2024-03-04"),
    ("", "I paid. Today I went out.", "paid", "2024-03-01", ""),
    ("", "I paid on March 1st, 2024.", "paid", "2024-03-01", "2024-03-01"),
    ("", "我在2024年3月1日付款", "付款", "2024-03-01", "2024-03-01"),
    ("", "Paid in full on 2024/03/01", "Paid", "2024-03-01", "2024-03-01"),
])
def test_proposed_date_cannot_bypass_local_evidence(when, text, quote, proposed, expected):
    frame = EventFrame.from_fields("invoice", ["when=" + when] if when else [])
    assert event_time(frame, "2024-03-01", text, quote, proposed) == expected


def test_missing_week_recovers_a_qualifier_without_inventing_a_day_or_copying_prose():
    history = Session("week", "2026-01-01", [
        Turn("user", "Last week, I rented a wagon with my sister.")])
    raw = dict(predicate="rented", object="wagon | companion=sister", kind="event",
               importance=0.7, date="2025-12-27", quote="rented a wagon")
    item, = _extract([raw], session=history).atoms
    card = atom_to_card(item, history)
    assert not card.event_time and card.time_precision == "unknown"
    assert card.event.when == "last week" and card.event.focus == "wagon"
    assert card.value == card.event.render() == "wagon | companion=sister | when=last week"
    assert "I rented" not in json.dumps(asdict(card))
    assert card.valid_from == card.observed_at == "2026-01-01"


def test_event_date_is_not_implied_by_duration_and_observation_date():
    instant = "2024-04-03"
    frame = EventFrame.from_fields("rehearsal", ["duration=90 minutes"])
    assert not event_time(frame, instant, "The rehearsal took 90 minutes.", "rehearsal", instant)
    assert event_time(frame, instant, "Rehearsal was today.", "Rehearsal", instant) == instant
    month = EventFrame.from_fields("visit", ["when=last month"])
    assert event_time(month, instant, "I paid a visit last month.", "visit", "2024-03-01") == "2024-03"
    history = _history("Lise lent the North crane to Kai for 3 days.")
    result = _extract([_event(date=history.date, fields=["duration=3 days"])], session=history)
    card = atom_to_card(result.atoms[0], history)
    assert not card.event_time and card.time_precision == "unknown"
    assert card.observed_at == history.date and "time=unknown" in card.content


def test_cannot_augment_single_valued_profile_or_rewrite_static_state():
    result = _extract([_event(predicate="job", kind="profile", object="driver",
                              fields=["when=yesterday", "office=North"])])
    assert result.atoms[0]["object"] == "driver"
    assert "_event" not in result.atoms[0]
