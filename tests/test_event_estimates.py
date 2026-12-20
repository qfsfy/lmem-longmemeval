"""Qualified offsets retain bounds, never gain absolute dates."""

import pytest

from lmem.memory.events import EventFrame, reconcile_event


@pytest.mark.parametrize(
    "utterance,quote,label,bare,stamp",
    [
        (
            "I checked in about two days ago.",
            "checked in",
            "about two days ago",
            "two days ago",
            "2028-02-28",
        ),
        (
            "I checked in no more than 5 days ago.",
            "checked in",
            "no more than 5 days ago",
            "5 days ago",
            "2028-02-25",
        ),
        ("He visited at least a week ago.", "visited", "at least a week ago", "a week ago", "2028-02-23"),
        (
            "I left just under nine months ago.",
            "left",
            "just under nine months ago",
            "nine months ago",
            "2027-06",
        ),
        ("我大约十二天前到达。", "到达", "大约十二天前", "十二天前", "2028-02-18"),
        ("約兩週前搬家。", "搬家", "約兩週前", "兩週前", "2028-02-16"),
        ("我至少三天前离开。", "离开", "至少三天前", "三天前", "2028-02-27"),
    ],
)
@pytest.mark.parametrize("kind", ["none", "omitted-qualifier", "iso", "supplied"])
def test_estimate_on_the_same_event(utterance, quote, label, bare, stamp, kind):
    when = {"none": "", "omitted-qualifier": bare, "iso": stamp, "supplied": label}[kind]
    frame = EventFrame.from_fields("task", ["operator=Ada"], when)
    enriched, day = reconcile_event(frame, "2028-03-01", utterance, quote, stamp, max_chars=2000)
    assert day == ""
    assert enriched.when == label
    assert "operator=Ada" in enriched.render()
    assert "Ada" == enriched.arguments[-1].value


@pytest.mark.parametrize(
    "text,quote",
    [
        ("I returned the book she acquired about two days ago.", "returned"),
        ("I sold the statue acquired about two days ago.", "sold"),
        ("I remembered my visit about two days ago and filed it yesterday.", "filed"),
        ("I left neither two days ago nor approximately three days ago.", "left"),
        ("I left. He arrived about two days ago.", "left"),
        ("I saw an example of a record from about two days ago.", "saw"),
        ("我拿到了她大约十二天前写的证明。", "拿到"),
        ("我检查了大约三天前的记录。", "检查"),
        ("我记录了约2000年前的生活。", "记录"),
    ],
)
def test_no_association_with_qualifier_from_another_event(text, quote):
    frame = EventFrame("record")
    enriched, day = reconcile_event(frame, "2028-03-01", text, quote, "", max_chars=2000)
    assert "ago" not in enriched.render() and "前" not in enriched.render()
