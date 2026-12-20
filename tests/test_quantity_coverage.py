"""Independent surface checks. No model or reference answers are needed."""

import json

import pytest

from lmem.memory.schema import MemoryCard, Session, Turn
from scripts.quantity_coverage import literal_pairs, tally


@pytest.mark.parametrize(
    "local,international",
    [
        ("下午 2:30", "14:30"),
        ("晚上八点半", "20:30"),
        ("上午九点十五分", "9:15 am"),
        ("下午两点", "2 p.m."),
        ("凌晨零点零五分", "00:05"),
        ("中午12点", "12 pm"),
        ("中午十一点", "11 am"),
        ("中午一点半", "13:30"),
        ("下午15:45", "3:45 pm"),
        ("早上 8点05分", "08:05"),
        ("下午四点二十分", "16:20"),
        ("− 5%", "-5 percent"),
    ],
)
def test_signed_amounts_and_local_clocks(local, international):
    assert literal_pairs(local) == literal_pairs(international) and len(literal_pairs(local)) == 1


def test_invalid_time_or_non_clock_cannot_contribute_an_hour():
    assert not literal_pairs("凌晨四点八十分、上午十四点、下午十点多、八点一四、上午六点一刻、版本3.1。")
    assert literal_pairs("上午十点").isdisjoint(literal_pairs("晚上十点"))


@pytest.mark.parametrize(
    "left,right",
    [
        ("€1,250.50", "1250.5 euros"),
        ("-2.5 kilograms", "−2.50 公斤"),
        ("-5%", "−5 percent"),
        ("20:30", "8:30 p.m."),
        ("4 kg", "４千克"),
        ("The train leaves at 9am", "09:00"),
        ("12 a.m.", "00:00"),
        ("12pm", "12:00"),
        ("8:15 AM", "８：１５"),
        ("3 hrs", "3 小时"),
        ("4 weeks", "4周"),
        ("£650", "650 gbp"),
        ("$-35", "-$35"),
        ("3000元", "3,000 CNY"),
    ],
)
def test_literal_equivalences(left, right):
    assert len(literal_pairs(left)) == 1
    assert literal_pairs(left) == literal_pairs(right)


@pytest.mark.parametrize(
    "left,right",
    [
        ("-$35", "$35"),
        ("$-35", "$35"),
        ("35 kg", "35 km"),
        ("£35", "$35"),
        ("5 weeks", "5 days"),
        ("20:30", "8:30 am"),
        ("-3.5%", "3.5%"),
        ("14 minutes", "14 m"),
        ("25.26 kg", "26 kg"),
    ],
)
def test_changed_values_not_counted(left, right):
    assert literal_pairs(left)
    assert literal_pairs(left).isdisjoint(literal_pairs(right))


@pytest.mark.parametrize(
    "text",
    [
        "Version V2.5; slot BX9000; 2028-04-05; order #5.",
        "2027年10月7日，型号 A27kg，序号 300。",
        "12:34:56, 25:58, 12:75, 13pm, 0:15 pm, 30:45:08",
    ],
)
def test_false_literals(text):
    assert not literal_pairs(text)


def test_keep_once_only_at_linked_turn_and_matching_speaker():
    session = Session(
        "local-id",
        "2025-05-15",
        [
            Turn("user", "4 weeks, not 3 days. 4 weeks."),
            Turn("assistant", "I offered $179 and 3 days."),
            Turn("user", "The deadline for my other job is 3 days."),
            Turn("user", "I paid $179 at 14:30."),
        ],
    )
    a = MemoryCard("atom", "nothing from display", value="4 weeks | 3 days", turn_start=0, turn_end=3)
    b = MemoryCard("atom", "", value="$179", assertion_type="assistant_statement")

    def link(i):
        return dict(session_id=session.session_id, turn_index=i, role=session.turns[i].role)

    refs = {a.id: [link(0), link(3), link(1)], b.id: [link(1), link(3)]}
    stats = tally([session], [a, b], refs)
    assert stats["user/duration"] == {"observed": 3, "kept": 2}
    assert stats["assistant/duration"] == {"observed": 1, "kept": 0}
    assert stats["user/clock"] == {"observed": 1, "kept": 0}
    assert stats["assistant/amount"] == {"observed": 1, "kept": 1}
    assert stats["user/amount"] == {"observed": 1, "kept": 0}
    assert not any(text in json.dumps(stats) for text in ("local-id", "179", "14:30", "4 weeks"))
