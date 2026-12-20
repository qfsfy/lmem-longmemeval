"""A rollback reader must understand single lists without changing their projection."""

import json

import pytest

from lmem.memory.events import EventFrame


def test_single_layout_reopens_without_reordering_or_adding_text():
    plain = EventFrame("Places", items=("Cedar and Oak", "松林"))
    position = (((0, 10, 13), (1, 0, 2), None, (0, 0, 5)),)
    data = dict(plain.as_dict(), layout=position)
    frame = EventFrame.restore(data, plain.render())
    assert frame.section_labels == (("Oak", "松林", None, "Cedar"),)
    assert frame.render() == plain.render()
    saved = frame.serialize(plain.render())
    assert json.loads(saved)["layout"] == [[[0, 10, 13], [1, 0, 2], None, [0, 0, 5]]]
    assert EventFrame.restore(saved, plain.render()) == frame
    assert EventFrame.restore(plain.as_dict(), plain.render()).layout == ()
    reduced = frame.with_items((None, "松林"))
    assert reduced.section_labels == ((None, "松林", None, None),)
    assert EventFrame.restore(reduced.serialize(reduced.render()), reduced.render()) == reduced


@pytest.mark.parametrize("row", [
    [(0, 0, 5), None],  # no reference to the other retained entry
    [(0, 0, 5), (0, 1, 4), (1, 0, 2)],  # overlapping labels
    [(0, 0, 5), (1, 0, 3)],  # outside the item
    [(0, 0, 5), (True, 0, 2)],
    [(0, 0, 5), "text"],
    [(0, 0, 5), (1, 0, 2)] + [None] * 23,
])
def test_single_list_cannot_introduce_an_unverified_entry(row):
    frame = EventFrame("Places", items=("Cedar", "松林"))
    with pytest.raises(ValueError):
        EventFrame.restore(dict(frame.as_dict(), layout=[row]), frame.render())
