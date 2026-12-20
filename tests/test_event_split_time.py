"""A token boundary can hide a material qualifier on either side of an action."""
from dataclasses import replace

import pytest

from lmem.memory.grounding import contextual_episodes
from lmem.memory.input_pipeline import source_span
from lmem.memory.schema import Session, Turn
from systems.write import _event_fields, _ground_event


def project(before, visible, after, action, *, fields=(), proposed=""):
    src = Session("s", "2028-03-01", [Turn("user", before + visible + after)])
    episode, = contextual_episodes(src)
    span = source_span(src, 0, len(before), len(before + visible))
    atom = _event_fields(dict(kind="event", predicate="delivered", quote=action,
                              object="box", date=proposed, fields=list(fields), importance=0.7))
    result, reason = _ground_event(atom, replace(episode, spans=[span]))
    assert result, reason
    primary, = result["source_refs"]
    offset = len(before) + visible.index(action)
    assert (primary["start"], primary["end"]) == (offset, offset + len(action))
    return result


@pytest.mark.parametrize("before,visible,after,quote", [
    ("", "I arrived at 5 pm", " or later.", "arrived"),
    ("", "I arrived at 5 p.m.", " UTC.", "arrived"),
    ("", "I arrived at 5 P.M.", " or 6 P.M.", "arrived"),
    ("", "I left at 9 am", " and returned at 10 am.", "left"),
    ("Only if ", "I arrived at 11 am.", "", "arrived"),
    ("I remember ", "yesterday at 3 pm, she arrived.", "", "arrived"),
    ("They talked about ", "tomorrow, I arrived at 3 pm", " or later.", "arrived"),
    ("", "She arrived on June 6, 2027", " or the next day.", "arrived"),
    ("如果", "我昨天15:30签收", "的是整箱货物", "签收"),
    ("", "我昨天15:30签收", "的器材破损了。", "签收"),
    ("", "我在下午三点签收", "还是下午五点签收？", "签收"),
    ("", "我在下午三点签收", "的快递上盖章。", "签收"),
    ("如果", "我们昨晚九点半出发。", "", "出发"),
    ("", "我昨天出发", "还是今天出发？", "出发"),
])
def test_no_calendar_upgrade_at_open_edges(before, visible, after, quote):
    atom = project(before, visible, after, quote)
    assert (atom["object"], atom["date"], atom["time_precision"]) == ("box", "", "unknown")


def test_keep_extracted_fields_without_upgrading_precision_on_open_edge():
    atom = project("Only if ", "I delivered by 9 pm", ", she would be there.", "delivered",
                   fields=["clock=9 pm", "size=3 kg"], proposed="2028-03-01")
    assert atom["object"] == "box | clock=9 pm | size=3 kg"
    assert not atom["date"]


@pytest.mark.parametrize("before,visible,after,quote,clock,day", [
    ("It was quiet.", " We arrived yesterday at 1:30 pm.", " We left again.",
     "arrived", "1:30 pm", "2028-02-29"),
    ("Other", " event. I arrived today at 7 am. Another", " event.", "arrived", "7 am", "2028-03-01"),
    ("之前练过。", "昨天12:08，我演示了。", "然后散场。", "演示", "12:08", "2028-02-29"),
    ("", "我昨晚九点半签收。", "其他情况。", "签收", "昨晚九点半", "2028-02-29"),
    ("我", "回到了家。我昨晚九点半签收。接着", "休息。", "签收", "昨晚九点半", "2028-02-29"),
])
def test_complete_inner_sentence_keeps_its_time(before, visible, after, quote, clock, day):
    atom = project(before, visible, after, quote)
    assert atom["date"] == day
    assert clock in atom["object"]
