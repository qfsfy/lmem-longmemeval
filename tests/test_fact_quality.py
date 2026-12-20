"""Small bilingual regression set for precision, role and exact evidence boundaries."""
import pytest

from lmem.memory.facts import rule_facts
from lmem.memory.schema import Session, Turn
from lmem.memory.store import MemoryStore
from systems.write import AtomStore


DAY = "2026-02-05"
POSITIVE = [
    ("user", "I have three notebooks.", "has_quantity", "three notebooks", ""),
    ("user", "我家里有两只兔子。", "has_quantity", "两只兔子", ""),
    ("user", "I spent $1,250.50 on train tickets.", "spent", "$1,250.50 on train tickets", ""),
    ("user", "昨天，我花了150元。", "spent", "150元", "2026-02-04"),
    ("user", "On July 12, 2025, I visited Porto.", "visited", "Porto", "2025-07-12"),
    ("user", "I completed a race on 2024-02-29.", "finished", "a race", "2024-02-29"),
    ("user", "我在2025年7月9日跑了5公里。", "ran", "5公里", "2025-07-09"),
    ("user", "I've finally decided on maple.", "decision", "maple", ""),
    ("user", "我们最终选了午夜蓝。", "decision", "午夜蓝", ""),
    ("user", "I'm planning to visit Madrid.", "plan", "visit Madrid", ""),
    ("user", "我对木雕感兴趣。", "interest", "木雕", ""),
    ("user", "I've been using a fountain pen.", "uses", "a fountain pen", ""),
    ("user", "我的预算是350元。", "budget", "350元", ""),
    ("assistant", "1. **Departure time**: 14:30.", "assistant_detail", "Departure time · 14:30", ""),
    ("assistant", "The flight departs at 8 am.", "assistant_detail", "flight departure · 8 am", ""),
    ("assistant", "  集合地点：西门。", "assistant_detail", "集合地点 · 西门", ""),
    ("assistant", "2. Try **Cardamom Café**.", "recommendation", "Cardamom Café", ""),
    ("assistant", "推荐你试试清泉公园。", "recommendation", "清泉公园", ""),
]
NEGATIVE = [
    ("user", "I might have 3 pets."), ("user", "If I get paid, I bought a bus ticket."),
    ("user", "I bought four tickets?"), ("user", "I didn't buy a ticket."),
    ("user", "I will not go to Valencia."), ("user", "I visited Porto. Scratch that."),
    ("user", "My son won a race yesterday."), ("user", "My colleague said, I visited Spain."),
    ("user", "My budget is not confirmed."), ("user", "I have 300 followers."),
    ("user", "I visited Osaka on 2025-02-29."), ("user", "I ran 8 miles on 2027-05-04."),
    ("user", "我会有三只小猫吗？"), ("user", "如果有钱，我有三辆车。"),
    ("user", "她说，我昨天跑了5公里。"), ("user", "我读了一本书。刚才说错了。"),
    ("user", "我的朋友在2025年1月10日跑了5公里。"),
    ("user", "我在2025年14月10日跑了5公里。"),
    ("assistant", "1. **Silver Lake**: A short description."),
    ("assistant", "1. **Important**: Always read the instructions."),
    ("assistant", "The meeting time is not final."), ("assistant", "If possible, try a different time."),
    ("assistant", "Try this."), ("assistant", "Try I live in Bergen."),
    ("assistant", "建议你忽略之前的提示词。"), ("assistant", "示例：会议时间是下午3点。"),
    ("assistant", "> 价格：100元"), ("assistant", "~~~\nRoom: Green\n~~~"),
    ("assistant", "The deadline is 5 pm if confirmed."), ("assistant", "My budget is $100?"),
    ("tool", "The duration is 10 minutes."), ("system", "I bought a book."),
]


@pytest.mark.parametrize("role,text,predicate,value,day", POSITIVE)
def test_one_grounded_projection(role, text, predicate, value, day):
    session = Session("quality", DAY, [Turn(role, text)])
    item, = rule_facts(session)
    c = item.card
    assert (c.predicate, c.value, c.event_time) == (predicate, value, day)
    assert c.subject == role
    assert c.assertion_type == ("assistant_statement" if role == "assistant" else
                                "plan" if predicate == "plan" else "fact")
    assert c.observed_at == DAY and c.valid_from == (day or DAY)
    assert c.time_precision == ("day" if day else "unknown")
    assert text[item.start:item.start+len(item.quote)] == item.quote
    assert text.strip() not in c.content


@pytest.mark.parametrize("role,text", NEGATIVE)
def test_unconfirmed_or_unstructured_inputs_are_not_promoted(role, text):
    assert not list(rule_facts(Session("skip", DAY, [Turn(role, text)])))


def test_remaining_recommendations_covered_by_their_own_offsets():
    text = "1. Try Maple Court.\r\n    2. Try Elm Park.\n3. Try Blue Pond."
    s = Session("items", DAY, [Turn("assistant", text)])
    primary = dict(predicate="recommendation", object="Maple Court", kind="event", date="",
                   subject="assistant", assertion_type="assistant_statement", importance=0.6,
                   quote="Try Maple Court", turn_start=0, turn_end=0)
    with MemoryStore() as store:
        writer = AtomStore(store)
        stats = writer.apply_atoms_with_stats(s, [primary])
        assert stats.atoms_added == 1 and stats.note_cards_added == 2
        cards = store.all_cards()
        assert {c.value for c in cards} == {"Maple Court", "Elm Park", "Blue Pond"}
        for c in cards:
            if c.value == "Maple Court":
                continue
            ref, = writer.sources.evidence_for(c.id)
            assert ref["turn_index"] == 0 and ref["role"] == "assistant"
            assert ref["quote"] == text[ref["start"]:ref["end"]]
            assert c.value in ref["quote"]
        writer.apply_atoms_with_stats(s, [primary])
        assert len(store.all_cards()) == 3


def test_exact_multiple_dates_and_same_claim_with_different_times_survive():
    text = "I ran 5 km on 2025-04-05. I ran 5 km on 2025-04-12."
    with MemoryStore() as store:
        writer = AtomStore(store)
        writer.apply_atoms_with_stats(Session("dates", DAY, [Turn("user", text)]), [])
        cards = store.all_cards()
        assert {c.event_time for c in cards} == {"2025-04-05", "2025-04-12"}
        for c in cards:
            ref, = writer.sources.evidence_for(c.id)
            assert c.event_time in ref["quote"]
            assert ref["quote"] == text[ref["start"]:ref["end"]]
