"""Chronology is an inline prompt annotation, never an identifier or event date."""
from dataclasses import replace

import pytest

from lmem.memory.input_pipeline import estimate_tokens
from lmem.memory.schema import MemoryCard
from systems.evidence import budget_evidence
from systems.prompts import build_prompt, evidence_lines, turn_tags


DAY = "2027-07-16"
QUESTION = "最后说的集合地点是哪儿？"


def fact(text, n, speaker="user", source="sensitive_session_id"):
    role = "assistant_statement" if speaker == "assistant" else "fact"
    return MemoryCard("atom", text, observed_at=DAY, valid_from=DAY, turn_start=n, turn_end=n,
                      subject=speaker, assertion_type=role, session_id=source)


@pytest.mark.parametrize("speaker", ["user", "assistant"])
def test_reversing_same_day_updates_changes_chinese_prompt_not_relevance_or_ids(speaker):
    a = fact("地点=青石桥", 1987, speaker)
    b = fact("地点=冷杉林", 25671, speaker)
    before = a.brief(), b.brief()
    old = build_prompt([b, a], QUESTION, DAY)
    new = build_prompt([replace(b, turn_start=2, turn_end=2), a], QUESTION, DAY)
    assert old != new
    assert "sensitive_session_id" not in old and "1987" not in old and "25671" not in old
    for prompt in (old, new):
        assert prompt.index("冷杉林") < prompt.index("青石桥")
        assert "发言" in prompt and "事件" in prompt
    assert (a.brief(), b.brief()) == before


def test_no_implicit_order_for_different_sessions_days_merged_turns_or_excerpts():
    c = fact("班次=七点", 82)
    for peer in (fact("a", 3, source="unrelated"), replace(c, observed_at="2027-07-15", turn_start=0, turn_end=0),
                 replace(c, turn_start=3), replace(c, turn_start=0, turn_end=0, kind="source_excerpt"),
                 fact("d", -1), fact("e", 82), fact("f", 1, source=""),
                 replace(c, observed_at="", turn_start=2, turn_end=2)):
        assert turn_tags([c, peer]) == ["", ""]
    assert turn_tags([c]) == [""]


def test_only_distinct_visible_turns_set_the_local_rank():
    cards = [fact("a", 7), fact("b", 38, "assistant", "private2"), fact("c", 3),
             fact("d", 21, "user", "private2"), fact("e", 7)]
    tags = turn_tags(cards)
    assert tags == [" [S1.2]", " [S2.2]", " [S1.1]", " [S2.1]", " [S1.2]"]
    # Removing an intermediate statement cannot leave a gap in the view.
    assert turn_tags([cards[0], cards[2]]) == [tags[0], tags[2]]
    assert not any(turn_tags([cards[0], cards[1]]))


@pytest.mark.parametrize("q", ["What time did we meet?", "What did 周阳 recommend to me?", "Who is 谷纪宁?",
                               "Where is 西北城市建设展览馆?", "What is 你吃饭了吗?",
                               "Has 北京大学第三医院 moved?", "Have I been to 中国国家博物馆中央大厅?",
                               "Does 深圳市南山区人民医院 open?", "Could 深圳市南山区人民医院 help?",
                               "どの時間ですか？", "요금은 얼마입니까?", ""])
def test_unrelated_languages_and_default_evidence_are_byte_compatible(q):
    cards = [fact("a", 20), fact("b", 3)]
    assert evidence_lines(cards, question=q) == [f"[1] ({DAY}) a", f"[2] ({DAY}) b"]
    assert build_prompt(cards, q, DAY) == (
        f"Question date: {DAY}\nQuestion: {q}\n\nMemories:\n[1] ({DAY}) a\n[2] ({DAY}) b")


def test_multidigit_ranks_group_renumbering_and_skipped_candidates_use_actual_budget():
    cards = [fact(str(i) + " 的方案", 183 - i, source="session"+str(i % 11)) for i in range(123)]
    before = [c.content for c in cards]
    for limit in (0, 65, 102, 664, 809, 1245, 2320, 3658, 6000):
        shown, stats = budget_evidence(cards, QUESTION, max_tokens=limit)
        rendered = "\n".join(evidence_lines(shown, question=QUESTION))
        assert estimate_tokens(rendered) == stats["evidence_estimated_tokens"] <= limit
        assert all(c.id in {x.id for x in cards} for c in shown)
    assert " [S10.10]" in rendered
    assert [c.content for c in cards] == before


@pytest.mark.parametrize("question", ["USB-C 的呢？", "ChatGPT Plus 多少钱？", "我后来把发布会改到几号了？",
                                      "May 的活动是什么？", "Will 的面试改到几点了？"])
def test_chinese_guide_keeps_an_existing_hint_and_only_explains_visible_tags(question):
    cards = [fact("发布会", 3), fact("开幕式", 25)]
    prompt = build_prompt(cards, question, DAY, "knowledge_update", typed_memory=True)
    assert "exact subject" in prompt
    assert "区分我、你和第三方" in prompt and "发言次序" in prompt
    assert "[S1.1]" in prompt and "[S1.2]" in prompt
    assert "发言次序" not in build_prompt(cards[:1], question, DAY)
    assert "[S" not in build_prompt([], question, DAY)


def test_omitting_a_candidate_does_not_leave_its_labels_or_count_its_tokens():
    cards = [fact("甲", 1), fact("出发" * 1100, 2), fact("丙", 3)]
    cards[1].kind = "source_excerpt"
    shown, stats = budget_evidence(cards, QUESTION, max_tokens=177, per_card_tokens=65)
    assert [c.content for c in shown] == ["甲", "丙"]
    lines = evidence_lines(shown, question=QUESTION)
    assert [line[-6:] for line in lines] == ["[S1.1]", "[S1.2]"]
    assert estimate_tokens("\n".join(lines)) == stats["evidence_estimated_tokens"]


def test_automatic_verification_densely_numbers_only_the_cited_subset():
    from lmem.llm.client import Completion, MockBackend
    from systems.interactive import InteractiveMemory, LLMChoice

    calls = []

    class Capture(MockBackend):
        def complete(self, *, task, user, extra, **kwargs):
            calls.append((task, user, [c["cite"] for c in extra["evidence"]]))
            return Completion(text="YES")

    cards = [fact("甲", 141), fact("中间没有引用的发言", 160), fact("乙", 3807)]
    with InteractiveMemory(LLMChoice("mock"), backend=Capture(), store_path=":memory:") as m:
        m._verify_quality(QUESTION, ([3, 1], "核验地点"), cards)
        m._verify_quality(QUESTION, ([3], "核验地点"), cards)
    (task, group, ids), (_, single, second_ids) = calls
    assert task == "verify" and ids == [3, 1] and second_ids == [3]
    assert "中间没有引用的发言" not in group + single
    assert f"[3] ({DAY}) 乙 [S1.2]" in group and f"[1] ({DAY}) 甲 [S1.1]" in group
    assert "发言次序" in group and "S1.3" not in group
    assert f"[3] ({DAY}) 乙" in single and "发言次序" not in single and "[S" not in single


def test_retroactive_order_labels_do_not_split_a_numbered_target():
    from lmem.memory.events import EventFrame
    from systems.reply_repair import index_sections

    question = "第二项的费用是几元？"
    first = fact("分类=展馆", 42)
    frame = EventFrame("展馆", items=("湖心亭 / 周二起免票，其余时间30元", "水月台 / 免票"))
    frame = index_sections(frame, "1. 水月台 — 免费\n2. 湖心亭 — 周二起免费")
    visit = replace(fact("visit: " + frame.render() + " [subject=assistant; time=unknown]", 61, "assistant"),
                    event=frame, value=frame.render())
    seen = set()
    for budget in range(80, 300):
        cards, stats = budget_evidence([first, visit], question, max_tokens=budget)
        seen.add(len(cards))
        prompt = "\n".join(evidence_lines(cards, question=question))
        assert estimate_tokens(prompt) == stats["evidence_estimated_tokens"] <= budget
        if len(cards) == 2:
            assert "周二起免票，其余时间30元" in prompt and "[S1.2]" in prompt
        else:
            assert "[S" not in prompt
    assert seen == {1, 2}
