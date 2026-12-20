"""Structured evidence stays aligned with the prompt, including under tight limits."""

from dataclasses import replace

import pytest

from lmem.memory.events import Argument, EventFrame
from lmem.memory.input_pipeline import estimate_tokens
from lmem.memory.schema import MemoryCard, Session, Turn
from lmem.memory.grounding import contextual_episodes
from systems.evidence import budget_evidence
from systems.prompts import evidence_lines
from systems.write import _ground_event, atom_to_card


def test_reporting_day_remains_distinct_from_validity_and_occurrence_in_evidence():
    frame = EventFrame.from_fields("rental", ["duration=3 days"], when="yesterday")
    card = MemoryCard(
        kind="atom", predicate="rented", value=frame.render(), event=frame,
        valid_from="2024-02-29", observed_at="2024-03-01",
        event_time="2024-02-29", time_precision="day",
        content=f"rented: {frame.render()} [time=2024-02-29]",
    )
    line, = evidence_lines([card])
    assert "(2024-02-29)" in line and "[reported=2024-03-01]" in line
    assert "when=yesterday" in line and "time=2024-02-29" in line
    assert "reported=" not in card.content


def test_source_role_is_not_the_person_a_claim_is_about():
    history = Session(
        "same-subject",
        "2026-02-01",
        [
            Turn("user", "I heard the assistant recommended a green bicycle."),
            Turn("assistant", "I recommend the silver tricycle."),
        ],
    )
    (episode,) = contextual_episodes(history)
    cards = []
    for quote in ("green bicycle", "silver tricycle"):
        item = dict(
            predicate="recommended",
            object=quote,
            kind="other",
            subject="assistant",
            date="",
            quote=quote,
            importance=0.7,
        )
        atom, _ = _ground_event(item, episode)
        cards.append(atom_to_card(atom, history))
    report, direct = [MemoryCard.from_row(c.to_row()) for c in cards]
    assert report.subject == direct.subject == "assistant"
    assert not report.is_assistant_statement and direct.is_assistant_statement
    lines = evidence_lines([report, direct])
    assert "[report about assistant]" in lines[0] and "[assistant statement]" not in lines[0]
    assert "[assistant statement]" in lines[1]
    assert MemoryCard("note", "venue list", subject="assistant").is_assistant_statement


def _card(frame):
    return MemoryCard(
        "atom",
        "pickup: " + frame.render() + " [subject=assistant; time=unknown]",
        value=frame.render(),
        event=frame,
        subject="assistant",
        assertion_type="assistant_statement",
        valid_from="2026-01-01",
    )


@pytest.mark.parametrize("focus", ["Delivery options", "配送选项"])
def test_budgeted_list_does_not_lose_position_qualifiers_or_leak_omitted_items(focus):
    frame = EventFrame(
        focus,
        items=(
            "North quay " + "N" * 95,
            None,
            "Cedar Hill after 11:20 only " + "C" * 90,
            "Late delivery " + "L" * 100,
        ),
    )
    card = _card(frame)
    wanted = replace(frame, items=(None, None, frame.items[2], None))
    cost = estimate_tokens(card.content.replace(card.value, wanted.render()))
    result, stats = budget_evidence([card], "When is Cedar available?", per_card_tokens=cost)
    (view,) = result
    assert stats["evidence_clipped_cards"] == 1
    assert view.event == wanted and view.value == wanted.render() and view.value in view.content
    assert "after 11:20 only" in view.content and view.content.endswith("time=unknown]")
    assert "North quay" not in str(view.brief()) and "Late delivery" not in str(view.brief())
    assert MemoryCard(**view.brief()).event == wanted
    assert card.event == frame and card.value == frame.render() and card.id == view.id
    assert "North quay" in card.content and "Late delivery" in card.value


def test_long_event_never_loses_its_condition_or_date_to_fit_the_prompt():
    frame = EventFrame.from_fields("appointment", ["place=" + "南区" * 70, "fee=39"], "tomorrow")
    conditional = MemoryCard(
        "atom",
        "booking: " + frame.render() + " [condition=only if open]",
        event=frame,
        value=frame.render(),
        condition="only if open",
        assertion_type="conditional",
    )
    other = MemoryCard("atom", "shorter evidence")
    selected, stats = budget_evidence([conditional, other], "appointment", per_card_tokens=100)
    assert selected == [other] and stats["evidence_omitted_cards"] == 1
    assert stats["evidence_clipped_cards"] == 0


def test_whole_reply_can_be_skipped_but_not_fragmented():
    oversized = _card(EventFrame("list", items=("a" * 750, "b" * 750)))
    assert budget_evidence([oversized], max_tokens=150)[0] == []
    short = _card(EventFrame("labels", items=("A", "Q", "V")))
    assert budget_evidence([short], per_card_tokens=10)[0] == []


def test_invalid_frame_shapes_never_make_an_unreadable_row():
    invalid = EventFrame("trip", arguments=(Argument("by", "bike"),), items=("east", "west"))
    with pytest.raises(ValueError):
        _card(invalid).to_row()
    with pytest.raises(ValueError):
        EventFrame.restore(dict(focus="sites", arguments=[], items="AB"), "sites | A | B")
    with pytest.raises(ValueError):
        EventFrame.restore(dict(focus="sites", arguments={}, items=[]), "sites")
    with pytest.raises(ValueError):
        EventFrame("sites", items="AB").serialize("sites | A | B")


@pytest.mark.parametrize(
    "question,index",
    [
        ("第三条建议是什么？", 2),
        ("What was your 3rd option?", 2),
        ("What did the second one cost?", 1),
        ("最后一项要去哪？", 3),
        ("Which was the last suggestion?", 3),
        ("码头那一项有什么要求？", 1),
        ("What was the date of the third quarter?", 0),
    ],
)
def test_bounded_reply_keeps_explicit_positions_and_chinese_labels(question, index):
    labels = ("山脚", "码头", "乡间", "池塘")
    frame = EventFrame("地点", items=tuple(label + "远" * 46 for label in labels))
    original = _card(frame)
    partial = replace(frame, items=tuple(x if i == index else None for i, x in enumerate(frame.items)))
    cost = estimate_tokens(original.content.replace(frame.render(), partial.render()))
    kept, _ = budget_evidence([original], question, per_card_tokens=cost)
    assert kept[0].event == partial


@pytest.mark.parametrize("kind", ["event", "other"])
def test_real_speaker_disambiguates_an_ordered_reply_from_an_event(kind):
    from systems.write import _event_fields

    history = Session(
        "offer",
        "2026-03-07",
        [
            Turn("user", "My colleague says the assistant listed Cedar Bay and Fern Farm."),
            Turn("assistant", "I offered Cedar Bay for €6, then Fern Farm for €4."),
        ],
    )
    (episode,) = contextual_episodes(history)
    value = "venues | 1 Cedar Bay = €6 | 2 Fern Farm = €4"
    for number, quote in enumerate(("listed Cedar Bay", "offered Cedar Bay")):
        data = dict(
            kind=kind,
            subject="assistant",
            predicate="proposed",
            object=value,
            source_ids=[f"T{number}"],
            date="",
            quote=quote,
            importance=0.6,
        )
        atom, _ = _ground_event(_event_fields(data), episode)
        card = atom_to_card(atom, history)
        assert card.value == value
        if number:
            assert card.is_assistant_statement and card.event
            assert card.event.items == ("1 Cedar Bay = €6", "2 Fern Farm = €4")
            assert not card.event.arguments
        else:
            assert not card.is_assistant_statement
            assert not card.event or not card.event.items


@pytest.mark.parametrize(
    "fields",
    [
        "1.8 kg | 2.5 kg",
        "1 € | 2 €",
        "1 USD | 2 USD",
        "1 元 | 2 元",
        "2020 春 | 2021 夏",
        "1 000 | 2 000",
        "1. 09:00 | 2. 11:30",
        "1.  25 | 2.  50",
        "1 East | 3 South",
        "1 week | 2 weeks",
    ],
)
def test_matching_prefix_numbers_alone_do_not_make_options(fields):
    assert not EventFrame.from_compact("values | " + fields, assistant=True)


@pytest.mark.parametrize("names", [("杉港", "石岛"), ("石岛", "杉港")])
def test_compact_assistant_selection_after_reopen(tmp_path, names):
    import json
    from lmem.llm.client import Completion, MockBackend
    from systems.interactive import InteractiveMemory, LLMChoice

    first, second = names
    suggestion = f"可以考虑{first}码头，次日九点再去{second}码头，有一班慢船。"
    request = "我预订了你说的第二个。"
    calls = []

    class Capture(MockBackend):
        def complete(self, *, task, schema, user, **kw):
            calls.append(user)
            assert task == "extract"
            if len(calls) == 1:
                atom = dict(
                    kind="event",
                    predicate="suggested",
                    date="",
                    importance=0.6,
                    object=f"码头 | 1 {first} | 2 {second}",
                    quote=first,
                )
            else:
                assert suggestion not in user
                assert '"items"' in user and user.index(first) < user.index(second)
                atom = dict(
                    kind="event",
                    predicate="reserved",
                    date="",
                    importance=0.6,
                    object=second,
                    quote="预订了你说的第二个",
                )
            payload = {"atoms": [atom]}
            return Completion(data=schema.model_validate(payload), text=json.dumps(payload))

    settings = dict(
        llm=LLMChoice("mock"),
        backend=Capture(),
        store_path=str(tmp_path / "ports.db"),
        source_retention_minutes=0,
        source_recall=False,
        source_excerpts=False,
    )
    with InteractiveMemory(**settings) as m:
        m.ingest_session(
            Session("choices", "2026-01-04", [Turn("assistant", suggestion)], conversation_id="trip")
        )
        (parent,) = [c for c in m.store.all_cards() if c.is_assistant_statement]
        assert parent.event.items == (f"1 {first}", f"2 {second}")
    with InteractiveMemory(**settings) as m:
        assert not m.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()
        assert (
            m.ingest_session(Session("buy", "2026-01-05", [Turn("user", request)], conversation_id="trip"))[
                "extract_status"
            ]
            == "ok"
        )
        (child,) = [c for c in m.store.all_cards() if c.session_id == "buy" and c.event]
        assert child.value == second
        assert m.store.fact_dependents([parent.id]) == {child.id: [parent.id]}
    assert len(calls) == 2
