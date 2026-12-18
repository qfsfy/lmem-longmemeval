"""Bounded packing must not discard, duplicate, misattribute or renumber dialogue."""

import random
import pytest

from lmem.memory.input_pipeline import (
    build_episodes,
    InputConfig,
    episode_token_count,
    source_span,
    format_episode,
    estimate_tokens,
)
from lmem.memory.schema import Session, Turn
from systems.write import _ground_event, _reply_atom, AnswerDigest


def _check(session, budget):
    episodes = build_episodes(session, budget)
    assert len({ep.episode_id for ep in episodes}) == len(episodes)
    assert [ep.episode_id for ep in episodes] == [ep.episode_id for ep in build_episodes(session, budget)]
    all_active = [span for ep in episodes for span in ep.spans]
    assert [s.turn_index for s in all_active] == sorted(s.turn_index for s in all_active)
    for pos, turn in enumerate(session.turns):
        selected = [span for span in all_active if span.turn_index == pos]
        assert "".join(span.text for span in selected) == turn.content
        offset = 0
        for span in selected:
            assert span.start == offset
            offset = span.end
        assert offset == len(turn.content)
    for ep in episodes:
        assert ep.spans and episode_token_count(ep) <= budget.max_input_tokens
        assert estimate_tokens(format_episode(ep, turn_handles=True)) <= budget.max_input_tokens
        for span in [*ep.spans, *ep.context_spans]:
            assert span == source_span(session, span.turn_index, span.start, span.end)
        if ep.context_spans:
            assert budget.overlap_tokens
            last = ep.context_spans[-1]
            first = ep.spans[0]
            assert last.turn_index < first.turn_index or (
                last.turn_index == first.turn_index and last.end <= first.start
            )
    return episodes


@pytest.mark.parametrize("overlap", [0, 96])
def test_carry_the_request_and_the_entire_list_forward_without_an_extra_call(overlap):
    session = Session(
        "r",
        "2025-03-14",
        [
            Turn("user", "I work in a lab. " * 42),
            Turn("user", "Which buildings?"),
            Turn("assistant", "\n".join(f"{i}. Pier {i} opens at 10:20 on Tuesday." for i in range(1, 9))),
        ],
    )
    eps = _check(session, InputConfig(420, overlap))
    assert len(eps) == 2
    assert [[s.turn_index for s in e.spans] for e in eps] == [[0], [1, 2]]
    assert all(s.turn_index == 0 for s in eps[1].context_spans)


def test_preserve_a_whole_chinese_statement_through_an_explicit_topic_boundary():
    s = Session(
        "zh",
        "2025-04-05",
        [
            Turn("assistant", "早上八点有车。" * 15),
            Turn("user", "我在港口找到了包裹。" * 7),
            Turn("user", "换个话题，我这周末想去看花。"),
        ],
    )
    eps = _check(s, InputConfig(380, 72))
    assert len(eps) == 3
    assert eps[1].boundary_reason == "explicit_topic_change"
    assert [z.text for z in eps[1].spans] == [s.turns[1].content]


def test_an_unavoidable_suffix_is_not_a_new_ordered_reply():
    text = "\n".join(
        f"{i}. City {i} costs {i + 8} euro and has room for two bicycles." for i in range(1, 80)
    )
    history = Session("long", "2026-03-07", [Turn("assistant", text)])
    episodes = _check(history, InputConfig(250, 48))
    assert len(episodes) > 2
    ep = next(e for e in episodes if "City 20 " in e.spans[0].text)
    row = _reply_atom(
        AnswerDigest(turn=0, topic="routes", items=["1. City 20", "2. City 21"], quote="City 20")
    )
    atom, _ = _ground_event(row, ep)
    assert atom and not atom["_event"]["items"]
    assert "partial reply" in atom["object"]
    assert atom["object"].endswith(" | City 20 | City 21")


@pytest.mark.parametrize("seed", range(30))
def test_conservation_at_arbitrary_budget_cut_points(seed):
    rng = random.Random(seed)
    sentences = [
        "We met at 10:32. ",
        "周六下单，两天后发货。",
        "刚才又改过了！",
        "東京 → 京都\n",
        "First place. Second place.\n",
        "**One**: £15\r\n",
        " ",
        "\n",
        "🕰️",
        "X",
        "",
    ]
    turns = [
        Turn("assistant" if n % 2 else "user", rng.choice(sentences) * rng.randint(0, 20))
        for n in range(rng.randint(2, 14))
    ]
    _check(Session("case", "2025-01-01", turns), InputConfig(rng.randint(190, 710), rng.randint(0, 84)))
