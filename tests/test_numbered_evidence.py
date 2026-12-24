"""A stored summary's array order need not match the assistant's original numbering."""

from dataclasses import replace
import json

import pytest

from lmem.memory.events import EventFrame
from lmem.memory.input_pipeline import estimate_tokens
from lmem.memory.schema import MemoryCard
from scripts.compare_event_snapshots import _check_evidence
from systems.evidence import budget_evidence
from systems.prompts import build_prompt, evidence_lines
from systems.reply_repair import index_sections


def card_for(frame):
    card = MemoryCard(
        "atom", "pickup: " + frame.render() + " [subject=assistant; time=unknown]",
        value=frame.render(), event=frame, subject="assistant", assertion_type="assistant_statement",
        valid_from="2026-01-01", observed_at="2026-01-01",
    )
    card.to_row()
    return card


def reversed_list():
    text = "1. **Alfa Park** — by train\n2. **Beta Mall** — on foot"
    frame = EventFrame("Places", items=("Beta Mall / " + "B" * 160, "Alfa Park / " + "A" * 160))
    card = card_for(index_sections(frame, text))
    assert card.event.section_labels == (("Alfa Park", "Beta Mall"),)
    return card


def projection(card, *show):
    items = tuple(v if i in show else None for i, v in enumerate(card.event.items))
    view = card.event.with_items(items)
    return replace(card, event=view, value=view.render(), content=card.content.replace(card.value, view.render()))


@pytest.mark.parametrize("question,slot", [
    ("What was your first option?", 1),
    ("What was the 2nd suggestion?", 0),
    ("What was your １ｓｔ option?", 1),
    ("最后一项是什么？", 0),
    ("第一项要多少钱？", 1),
    ("第 １ 项能用多久？", 1),
])
def test_original_numbering_beats_summary_order(question, slot):
    card = reversed_list()
    before = card.brief()
    kept, stats = budget_evidence([card], question, per_card_tokens=87)
    view, = kept
    assert view == projection(card, slot)
    assert view.id == card.id and view.event.items[1 - slot] is None
    assert stats["evidence_clipped_cards"] == 1
    assert estimate_tokens(view.content) <= 87
    assert MemoryCard(**view.brief()).event == view.event
    _check_evidence([card], [view.brief(1)], stats["evidence_budget_version"])
    assert before == card.brief()


@pytest.mark.parametrize("question", [
    "第十二个月你推荐了什么？", "第一个星期有哪几家？", "最后一个周末的价格呢？",
    "第十二个自然月能用吗？", "第一和第二个自然周呢？",
    "离开后的第 3 个工作日还有座位吗？", "第二个小时的价格呢？", "What was the price in the first month?",
])
def test_time_units_do_not_refer_to_list_positions(question):
    card = reversed_list()
    assert budget_evidence([card], question)[0] == [card]
    assert evidence_lines([card], question=question) == evidence_lines([card])


def test_time_and_option_can_coexist_without_protecting_a_second_item():
    card = reversed_list()
    question = "第一个月，第二项多少钱？"
    selected, _ = budget_evidence([card], question, per_card_tokens=87)
    assert selected == [projection(card, 0)]
    line, = evidence_lines(selected, question=question)
    assert 'original option 2="Beta Mall"' in line and "Alfa Park" not in line


@pytest.mark.parametrize("question", [
    "第一项适合哪个年龄组？", "你推荐的第一项包含小组课吗？", "第一项包不包括第二个自然月？",
    "How much was the first option for a group of four?",
    "Does the first option include the group discount?",
    "Was your first option near 第一家 restaurant?",
    "Did my 第二部手机 cost more than the first option?",
])
def test_descriptive_nouns_do_not_change_the_requested_position(question):
    from systems.evidence import host_fact

    card = reversed_list()
    assert budget_evidence([card], question, per_card_tokens=87)[0] == [projection(card, 1)]
    assert host_fact(card, question).startswith('[original option 1="Alfa Park"] ')


@pytest.mark.parametrize("question", [
    "第一或第二项选哪个？", "第 １、２ 项价格呢？", "第一和最后一项哪个好？",
    "Was the first or second one cheaper?", "Compare the 1st and 2nd options.",
    "How much were the first and the last entries?",
    "Which of the first and second options works with my 第一部手机?",
])
def test_parallel_ordinals_share_the_classifier_and_keep_all_targets(question):
    card = reversed_list()
    assert not budget_evidence([card], question, per_card_tokens=87)[0]
    selected, _ = budget_evidence([card], question)
    assert selected == [card]
    line, = evidence_lines(selected, question=question)
    assert 'original option 1="Alfa Park"' in line and 'original option 2="Beta Mall"' in line


def test_overflow_never_falls_back_to_an_unrequested_sibling():
    card = reversed_list()
    want = projection(card, 1)
    limit = estimate_tokens(want.content) - 1
    frame = replace(card.event, items=("Beta Mall / inexpensive", card.event.items[1]))
    card = card_for(frame)
    assert estimate_tokens(projection(card, 0).content) <= limit
    other = MemoryCard("atom", "Independent evidence")
    selected, stats = budget_evidence([card, other], "Where was the first option?", per_card_tokens=limit)
    assert selected == [other] and stats["evidence_omitted_cards"] == 1


def test_merged_items_are_never_split_or_renumbered():
    items = ("Hill / Park / only after 19:45 " + "A" * 95, "Museum / daily " + "B" * 200)
    frame = EventFrame("Events", items=items, layout=(((1, 0, 6), (0, 7, 11), (0, 0, 4)),))
    card = card_for(frame)
    wanted = projection(card, 0)
    limit = estimate_tokens(wanted.content)
    question = "What was the second option and the last one?"
    views, _ = budget_evidence([card], question, per_card_tokens=limit)
    assert views == [wanted]
    assert views[0].event.section_labels == ((None, "Park", "Hill"),)
    prompt = build_prompt(views, question, None)
    assert "Museum" not in prompt and items[0] in prompt
    assert 'option 2="Park"' in prompt and 'option 3="Hill"' in prompt
    assert not budget_evidence([card], question, per_card_tokens=limit - 1)[0]


def test_chinese_compound_numerals_match_positions_beyond_ten():
    items = tuple(f"Park {n} / price={n}元" for n in range(12, 0, -1))
    refs = tuple((12 - n, 0, len(f"Park {n}")) for n in range(1, 13))
    card = card_for(EventFrame("Places", items=items, layout=(refs,)))
    question = "你推荐的第十一项多少钱？"
    views, _ = budget_evidence([card], question)
    assert 'original option 11="Park 11"' in evidence_lines(views, question=question)[0]


def test_two_distinct_requested_entries_cannot_be_reduced_to_one():
    card = reversed_list()
    question = "How did the first option compare with the last one?"
    assert not budget_evidence([card], question, per_card_tokens=87)[0]
    assert budget_evidence([card], question)[0] == [card]


@pytest.mark.parametrize("question", ["What was the first item?", "第三项是什么？", "What was the 4th option?",
                                      "Was your first option near 第一家 restaurant?"])
def test_missing_original_position_is_not_filled_by_the_next_name(question):
    frame = EventFrame("Places", items=("Birch", "Aspen"), layout=((None, (0, 0, 5), None, None, (1, 0, 5)),))
    card = card_for(frame)
    assert not budget_evidence([card], question)[0]
    assert budget_evidence([card], "What did you say about Birch?")[0] == [card]


def grouped():
    items = tuple(name + " / " + name[0] * 115 for name in ("Iron", "Gold", "Lead", "Zinc", "Ruby"))
    # Two unequal source sections, both scrambled by the summary.
    layout = (((2, 0, 4), (4, 0, 4)), ((1, 0, 4), (3, 0, 4), (0, 0, 4)))
    return card_for(EventFrame("Choices", items=items, layout=layout))


@pytest.mark.parametrize("question,slot", [
    ("What was the last option of group 2?", 0),
    ("What was the last option of group 2 for a group of six?", 0),
    ("第一组的最后一项适合哪个年龄组？", 4),
    ("What is the first entry in the second section?", 1),
    ("第一组的最后一个是什么？", 4),
    ("第２组第二项的条件是什么？", 3),
    ("第 2 组第 一 项的条件是什么？", 1),
])
def test_requested_group_and_ordinal_use_the_same_section(question, slot):
    card = grouped()
    expected = projection(card, slot)
    views, _ = budget_evidence([card], question, per_card_tokens=estimate_tokens(expected.content))
    assert views == [expected]
    assert not budget_evidence([card], "What is the last option in group 3?")[0]


def test_unspecified_group_does_not_silently_choose_a_section():
    card = grouped()
    both = projection(card, 0, 4)
    question = "What was your last option?"
    limit = estimate_tokens(both.content)
    assert budget_evidence([card], question, per_card_tokens=limit)[0] == [both]
    assert not budget_evidence([card], question, per_card_tokens=limit - 1)[0]


def test_budget_counts_the_order_hint_but_never_changes_an_unrelated_prompt():
    card = reversed_list()
    question = "What was your first option?"
    original = evidence_lines([card])
    assert evidence_lines([card], question="How many locations?") == original
    assert "original option" not in build_prompt([card], "What are the locations?", None)
    for budget in (96, 132, 180, 320):
        views, stats = budget_evidence([card], question, max_tokens=budget)
        lines = evidence_lines(views, question=question)
        assert estimate_tokens("\n".join(lines)) == stats["evidence_estimated_tokens"] <= budget
        if views:
            assert 'original option 1="Alfa Park"' in lines[0]
            assert card.id == views[0].id
            assert "\n".join(lines) in build_prompt(views, question, None)
            assert "original option" not in json.dumps(views[0].brief())


@pytest.mark.parametrize("leading", [0, 1, 9])
@pytest.mark.parametrize("superseded", [True, False])
def test_exact_total_includes_dates_citations_and_newlines(leading, superseded):
    previous = [MemoryCard("atom", "Event " + str(i)) for i in range(leading)]
    card = replace(reversed_list(), valid_to="2026-02-01")
    expected = previous + [projection(card, 1)]
    question = "What was your first option?"
    lines = evidence_lines(expected, superseded, question=question)
    budget = estimate_tokens("\n".join(lines))
    for limit in (budget - 1, budget):
        picked, stats = budget_evidence(previous + [card], question, max_tokens=limit,
                                        mark_superseded=superseded)
        assert picked == (expected if limit == budget else previous)
        rendered = "\n".join(evidence_lines(picked, superseded, question=question))
        assert estimate_tokens(rendered) == stats["evidence_estimated_tokens"] <= limit


@pytest.mark.parametrize("question", [
    "What was the fırst option?", "What was the first one from the thırd group?",
    "What was the first one in the 12nd group?", "What was the second one from group Z?",
    "What was the first option from group 1 or group 2?", "第十三组的第二个是什么？",
    "What was the first option from group 1 or group Z?", "第一组或第十五组的第二项是什么？",
    "第一或第二组的第一项是什么？", "第1、2组的第一项是什么？",
    "What was the first option in the first or second group?",
    "What were the first and last options in the 1st and 2nd groups?",
    "What was the first option in the eleventh group?", "第一和第十项总价多少？",
    "What about the 1st and 2st items?", "Were the first and 8th options equally expensive?",
    "What was the first option from group 1 or 2?", "第 0 项是什么？", "第十二项是什么？",
    "第 1 组第十二项是什么？",
])
def test_unresolved_group_or_ordinal_never_borrows_another_position(question):
    assert budget_evidence([reversed_list(), grouped()], question)[0] == []


def test_independently_indexed_sections_keep_original_prices_and_conditions():
    items = ("Ferry / price=€90", None, "Train / price=€39 / condition=weekdays after 18:45")
    frame = EventFrame("Routes", group=(2, 2), items=items)
    card = card_for(frame)
    other = card_for(replace(frame, group=(1, 2)))
    wanted = projection(card, 2)
    question = "What was the last option of group 2?"
    limit = estimate_tokens(wanted.content)
    kept, _ = budget_evidence([other, card], question, per_card_tokens=limit)
    assert kept == [wanted]
    prompt = build_prompt(kept, question, None)
    assert 'original group 2 option 3="Train"' in prompt and items[-1] in prompt
    assert "Ferry" not in prompt and "€90" not in prompt
    assert not budget_evidence([card], "第二组第二项的价格是多少？")[0]
    assert not budget_evidence([card], question, per_card_tokens=limit - 1)[0]
    mixed = "Did my 第一部手机 cost more than the last option of group 2?"
    assert budget_evidence([card], mixed, per_card_tokens=limit)[0] == [wanted]
    assert not budget_evidence([card], "Is the second option of group 2 near 第一家 restaurant?")[0]


def test_real_generator_receives_the_same_titles_as_the_budgeted_card():
    from lmem.config import ModelConfig
    from lmem.llm.client import MockBackend
    from lmem.pipeline.generator import build_context, generate_answer

    class Capture(MockBackend):
        def complete(self, **kwargs):
            self.request = kwargs
            return super().complete(**kwargs)

    model = Capture()
    card = reversed_list()
    question = "What was your first option?"
    selected, _ = budget_evidence([card], question, per_card_tokens=87)
    generate_answer(model, ModelConfig(name="local"), question, selected, evidence_budgeted=True)
    user = model.request["user"]
    assert build_context(selected, question=question) in user
    assert 'original option 1="Alfa Park"' in user and "Beta Mall" not in user
    assert model.request["extra"]["evidence"] == [projection(card, 1).brief(1)]
    assert "Beta Mall" in card.value


@pytest.fixture
def memory():
    from lmem.llm.client import MockBackend
    from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice

    class NoCall(MockBackend):
        def complete(self, **kwargs):
            pytest.fail("No model needed for host recall or empty evidence")

    with InteractiveMemory(LLMChoice("mock"), EmbedChoice("none"), ":memory:",
                           backend=NoCall(), source_retention_minutes=0) as mem:
        yield mem


def test_explicit_missing_position_abstains_before_generation(memory):
    from systems.v8 import answer_v8

    memory.store.add_card(replace(reversed_list(), session_id="test"))
    question = "What was your ninth option for pickup in Places?"
    result = memory.answer(question)
    assert not result["generated"] and not result["evidence"]
    assert result["meta"]["evidence_omitted_cards"] == 1
    assert result["meta"]["n_evidence"] == result["meta"]["evidence_chars"] == 0
    assert result["meta"]["abstain"] == "no_evidence"
    assert memory.recall_for_host(question) == []
    other = answer_v8(memory.store, None, memory.backend, None, None, question, None)
    assert not other.evidence and not other.citations


@pytest.mark.parametrize("width", [52, 338, 550])
def test_host_includes_complete_conditions_inside_its_character_limit(memory, width):
    original = reversed_list()
    wanted = "Alfa Park / " + "车" * width + " / condition=weekdays after 18:45"
    frame = replace(original.event, items=("Beta Mall / " + "B" * 415, wanted))
    card = replace(card_for(frame), session_id="test")
    memory.store.add_card(card)
    facts = memory.recall_for_host("What was your first option for pickup in Places?")
    expected = '[original option 1="Alfa Park"] ' + projection(card, 1).content
    assert facts == ([expected] if len(expected) <= 400 else [])
    assert all(len(f) <= 400 for f in facts)


def test_host_labels_even_a_complete_short_reverse_summary(memory):
    frame = replace(reversed_list().event, items=("Beta Mall", "Alfa Park"))
    card = replace(card_for(frame), session_id="test")
    memory.store.add_card(card)
    assert memory.recall_for_host("What was the first option for pickup in Places?") == [
        '[original option 1="Alfa Park"] ' + card.content]
    assert memory.recall_for_host("Where is the pickup in Places?") == [card.content]
