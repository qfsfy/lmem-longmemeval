"""Evidence locations must not splice a new quantity out of the middle of a number."""
from dataclasses import replace

import pytest

from lmem.memory.grounding import contextual_episodes, ground_atom
from lmem.memory.input_pipeline import source_span
from lmem.memory.schema import Session, Turn


def _episode(text, speaker="user", context=()):
    return contextual_episodes(Session("now", "2026-02-21", [Turn(speaker, text)], context=list(context)))[0]


def _item(quote, **other):
    return dict(kind="event", predicate="booking", quote=quote, object="tickets", source_ids=["T0"], **other)


@pytest.mark.parametrize("speaker", ["user", "assistant"])
@pytest.mark.parametrize("text,quote", [
    ("I paid €240.", "paid €24"),
    ("我买了12 张票。", "2 张票"),
    ("總共買了３２張。", "２張"),
    ("The trip was 10.75 km.", "75 km"),
    ("They spent 1,900 yen.", "900 yen"),
    ("My session starts at 09:45.", "at 09"),
    ("我下午１４：５０开会。", "５０开会"),
    ("共计１２．５０元。", "共计１２"),
])
def test_number_fragment_does_not_support_a_different_quantity(text, quote, speaker):
    assert ground_atom(_item(quote), _episode(text, speaker))[0] is None


@pytest.mark.parametrize("text,quote", [
    ("买了12 张票，给了妹妹2 张票。", "2 张票"),
    ("The route was 12.5 km. We walked another 5 km.", "5 km"),
    ("Started at 09:45, ended at 09 the following day.", "at 09"),
])
def test_first_valid_literal_keeps_its_exact_character_position(text, quote):
    grounded, _ = ground_atom(_item(quote), _episode(text))
    ref, = grounded["source_refs"]
    assert ref["start"] == text.rindex(quote)
    assert text[ref["start"]:ref["end"]] == quote


@pytest.mark.parametrize("text,quote", [
    ("我买了12 张票。", "2 张票"),
    ("I paid €24.50 per week", "paid €24"),
])
def test_an_episode_cut_cannot_create_a_numeric_boundary(text, quote):
    episode = _episode(text)
    pos = text.index(quote)
    fragment = source_span(episode.source_session, 0, pos, pos + len(quote))
    assert ground_atom(_item(quote), replace(episode, spans=[fragment]))[0] is None


def test_antecedents_and_update_intents_also_require_whole_numbers():
    previous = Session("old", "2026-02-20", [Turn("user", "I had 12 tickets.")])
    episode = _episode("I booked 35 seats.", context=[previous])
    source_id = episode.context_spans[0].source_id
    item = _item("35 seats", supporting_quotes=[dict(source_id=source_id, quote="2 tickets")])
    assert ground_atom(item, episode) == (None, "unsupported_context_quote")
    item = _item("35 seats", update_intent="change", intent_quote="5 seats")
    accepted, _ = ground_atom(item, episode)
    assert accepted["intent_grounded"] is False
    assert accepted["update_intent"] == "uncertain"


@pytest.mark.parametrize("phrase", ["12.5", "1,200", "12", "３２", "07:35", "08", "2026-02-20"])
def test_preserves_whole_numbers_next_to_punctuation(phrase):
    text = f"Ticket {phrase}, paid."
    claim, _ = ground_atom(_item(phrase), _episode(text))
    assert claim["quote"] == phrase
