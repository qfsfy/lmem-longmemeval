"""A date inside a modifier does not establish when the surrounding action happened."""

import pytest

from lmem.memory.events import EventFrame, event_time, reconcile_event, retain_time_labels

DAY = "2024-03-01"
YESTERDAY = "2024-02-29"
FRAME = EventFrame("permit")


@pytest.mark.parametrize(
    "text,outer,inner",
    [
        ("I returned the permit I received yesterday.", "returned", "received"),
        ("She moved the parcel we wrapped yesterday.", "moved", "wrapped"),
        ("I edited the picture he saved yesterday.", "edited", "saved"),
        ("I visited a musician who performed yesterday.", "visited", "performed"),
        ("I sorted an invoice issued yesterday.", "sorted", "issued"),
        ("I checked the permit he filed on February 29, 2024.", "checked", "filed"),
        ("我归还了昨天打印的发票。", "归还", "打印"),
        ("我保留了昨天才收到的凭证。", "保留", "收到"),
        ("我把昨天借的伞还给朋友了。", "还给", "借"),
        ("她将昨天送达的样品打包了。", "打包", "送达"),
        ("我归还了二〇二四年二月二十九日借到的设备。", "归还", "借到"),
    ],
)
def test_implicit_time_stays_on_its_own_action(text, outer, inner):
    for proposed in ("", YESTERDAY):
        assert event_time(FRAME, DAY, text, inner, proposed) == YESTERDAY
        assert not event_time(FRAME, DAY, text, outer, proposed)
        assert reconcile_event(FRAME, DAY, text, outer, proposed, max_chars=2000) == (FRAME, "")


@pytest.mark.parametrize(
    "text,outer,inner,expected",
    [
        ("I met the riders who arrived at 8:30 am.", "met", "arrived", "8:30 am"),
        ("I called the clerk I met at 10:00.", "called", "met", "10:00"),
        ("I opened an invoice emailed at 09:20.", "opened", "emailed", "09:20"),
        ("我打印了上午九点发来的凭证。", "打印", "发来", "上午九点"),
        ("我把下午两点送来的样品封存了。", "封存", "送来", "下午两点"),
    ],
)
def test_clock_has_the_same_scope_as_the_action(text, outer, inner, expected):
    assert retain_time_labels(FRAME, text, outer, "") == FRAME
    assert expected in retain_time_labels(FRAME, text, inner, "").render()


@pytest.mark.parametrize(
    "text,anchor",
    [
        ("I sent the funds yesterday.", "sent"),
        ("I joined a meeting yesterday.", "joined"),
        ("She sold a painting yesterday.", "sold"),
        ("I upgraded the speed yesterday.", "upgraded"),
        ("I checked the line speed yesterday.", "checked"),
        ("She recorded the team meeting yesterday.", "recorded"),
        ("I published my book yesterday.", "published"),
        ("I returned the red box yesterday.", "returned"),
        ("She and I left yesterday.", "left"),
        ("Yesterday I visited the friend who invited us.", "visited"),
        ("我昨天归还了借来的设备。", "归还"),
        ("我昨天收到了期待已久的书。", "收到"),
        ("我昨天把公司的合同寄出了。", "寄出"),
        ("我昨天把他的设备还给了厂商。", "还给"),
        ("我昨天给妹妹的同事寄了东西。", "寄了"),
        ("我把报告放在昨天送到的文件夹里。", "送到"),
        ("我昨天把设备交给他的同事了。", "交给"),
    ],
)
def test_ordinary_date_with_a_possessive_or_gerund_is_preserved(text, anchor):
    assert event_time(FRAME, DAY, text, anchor, "") == YESTERDAY


def test_nested_time_of_one_report_does_not_replace_a_different_linked_occurrence():
    for text, anchor in [
        ("I edited a drawing I made yesterday.", "edited"),
        ("我把昨天借的伞还给了他。", "还给"),
    ]:
        result = reconcile_event(FRAME, DAY, text, anchor, "2024-02-20", max_chars=2000, linked=True)
        assert result == (FRAME, "2024-02-20")


@pytest.mark.parametrize(
    "date_label,stamp",
    [
        ("on February 29", YESTERDAY),
        ("on 2/29", YESTERDAY),
        ("last week", ""),
    ],
)
def test_month_day_or_week_from_a_relative_clause(date_label, stamp):
    text = f"I returned the permit I received {date_label}."
    assert reconcile_event(FRAME, DAY, text, "returned", stamp, max_chars=2000) == (FRAME, "")
    event, when = reconcile_event(FRAME, DAY, text, "received", stamp, max_chars=2000)
    assert when == stamp
    assert stamp or event.when == date_label
