"""Indexed titles are views into derived labels. They cannot carry an extra source payload."""

from dataclasses import replace
import pytest
import json
from lmem.memory.events import EventFrame
from lmem.memory.schema import Session, Turn
from lmem.memory.fact_context import followup_facts
from lmem.llm.client import Completion, MockBackend
from systems.interactive import InteractiveMemory, LLMChoice

REPLY = """Day sessions:
1. **Indigo Room** — 09:30
2. **Copper Hall** — 12:00
3. **Jade Loft** — 17:20

Evening:
1. **Willow Booth** — 19:15
2. **Skybridge** — 22:00"""
SUMMARY = ("Day: Indigo Room @ 09:30, Jade Loft @ 17:20", "Evening: Skybridge @ 22:00; Willow Booth @ 19:15")
CN = """展览
1. 《逐浪》：周二
2. 《流萤》：周日
3. 《沉沙》：周一

课程
1. **春溪**：08:20
2. **寒鸦**：16:00"""
ZH = ("课程：寒鸦 16:00，春溪 08:20", "展览：沉沙 周一，逐浪 周二")


class Extract(MockBackend):
    def __init__(self, data):
        self.data = data

    def complete(self, *, task, schema, **kw):
        assert task == "extract"
        return Completion(data=schema.model_validate(self.data), text=json.dumps(self.data))


@pytest.mark.parametrize("zh", [False, True])
@pytest.mark.parametrize("group", [None, 1, 2, 3])
def test_fact_only_choice_views_have_local_numbers_not_summary_order(tmp_path, zh, group):
    text, items, name, focus, anchor = (
        (CN, ZH, (("逐浪", None, "沉沙"), ("春溪", "寒鸦")), "选项", "逐浪")
        if zh
        else (
            REPLY,
            SUMMARY,
            (("Indigo Room", None, "Jade Loft"), ("Willow Booth", "Skybridge")),
            "Rooms",
            "Jade Loft",
        )
    )
    data = dict(atoms=[], replies=[dict(turn=0, topic=focus, items=list(items), quote=anchor)])
    first = Session("prior", "2030-10-04", [Turn("assistant", text)], conversation_id="work")
    cfg = dict(
        llm=LLMChoice("mock"),
        backend=Extract(data),
        store_path=str(tmp_path / "old.db"),
        source_retention_minutes=0,
    )
    with InteractiveMemory(**cfg) as m:
        m.ingest_session(first)
    user = (
        (f"我选了第{group}组第一个。" if group else "我选了第一个。")
        if zh
        else (f"I chose the first one in group {group}." if group else "I chose the first one.")
    )
    with InteractiveMemory(**cfg) as m:
        assert not m.store.conn.execute("select 1 from source_messages where content<>''").fetchone()
        (c,) = m.store.all_cards()
        f = c.event
        assert f.items == items
        assert f.section_labels == name
        assert f.render() == EventFrame(focus, items=items).render() == c.value
        assert f == EventFrame.restore(f.serialize(c.value), c.value)
        assert all(type(v) is int for row in f.layout for indexes in row if indexes for v in indexes)
        follow = replace(first, session_id="later", turns=[Turn("user", user)])
        hints = followup_facts(m.store, follow)
        if group not in (1, 2):
            assert not hints
        else:
            ((cid, body),) = hints
            j = json.loads(body)
            assert cid == c.id and j["items"] == list(name[group - 1])
            assert j["group"] == dict(position=group, total=2)
            assert j["mentioned_item"] == dict(position=1, label=name[group - 1][0])
            assert all(not k or k not in body for k in name[2 - group])


@pytest.mark.parametrize(
    "bad",
    [
        "payload",
        1,
        [[]],
        [[None, None]],
        [[]] * 32,
        [[None, "source content"], [None, None]],
        [[[0, -1, 1], None], [None, None]],
        [[[0, 0, 200], None], [None, None]],
        [[[0, 1, 1], None], [None, None]],
        [[[0, False, 4], None], [None, None]],
        [[[0, 0, 2], None], [None, [0, 0, 2]]],
        [[[1, 0, 2], None], [None, None]],
        [[[4, 0, 2], None], [None, None]],
        [[[0, 0, 2], None], [None, [0, 1, 3]]],
    ],
)
def test_bad_section_metadata_never_becomes_a_reference(bad):
    f = EventFrame("Topic", items=("Salt", None))
    with pytest.raises(ValueError):
        EventFrame.restore(dict(f.as_dict(), layout=bad), f.render())


def test_clipping_and_copy_guard_cannot_leave_dangling_positions():
    from systems.reply_repair import index_sections

    f = index_sections(EventFrame("Meetings", items=SUMMARY), REPLY)
    sub = f.with_items((None, SUMMARY[1]))
    assert sub.section_labels == ((None, None, None), ("Willow Booth", "Skybridge"))
    assert EventFrame.restore(sub.serialize(sub.render()), sub.render()) == sub
    assert "Jade Loft" not in sub.render()
    assert "Indigo Room" not in sub.serialize(sub.render())


@pytest.mark.parametrize(
    "altered",
    [
        REPLY.replace("2. **Skybridge**", "3. **Skybridge**"),
        REPLY.replace("1. **Willow Booth**", "4. **Willow Booth**"),
        REPLY.replace("1. **Willow Booth**", "- **Willow Booth**"),
        REPLY + " \nPassword: 123",
    ],
)
def test_unknown_layout_does_not_create_section_labels(altered):
    from systems.reply_repair import index_sections

    frame = EventFrame("Meetings", items=SUMMARY)
    assert not index_sections(frame, altered).layout


def test_shared_words_do_not_fill_missing_names():
    from systems.reply_repair import index_sections

    text = REPLY.replace("**Copper Hall**", "**Indigo Room**")
    frame = EventFrame("Meetings", items=("Indigo Room, Jade Loftier", SUMMARY[1]))
    assert index_sections(frame, text).section_labels == ((None, None, None), ("Willow Booth", "Skybridge"))


@pytest.mark.parametrize(
    "follow,visible",
    [
        ("I chose the first one and the third one in group 1.", True),
        ("I chose the first one and the second one in group 1.", False),
        ("I chose the fifth option in group 2.", False),
        ("I chose the second option in groups 1 and 2.", False),
        ("I chose the first option in group 1 and the second one in group 2.", False),
    ],
)
def test_references_must_exist_in_one_known_section(follow, visible):
    data = dict(atoms=[], replies=[dict(turn=0, topic="Rooms", items=list(SUMMARY), quote="Jade Loft")])
    first = Session("prior", "2030-10-04", [Turn("assistant", REPLY)], conversation_id="work")
    with InteractiveMemory(
        llm=LLMChoice("mock"), backend=Extract(data), store_path=":memory:", source_retention_minutes=0
    ) as m:
        m.ingest_session(first)
        followup = replace(first, session_id="later", turns=[Turn("user", follow)])
        hints = followup_facts(m.store, followup)
        assert bool(hints) is visible
        if visible:
            assert "mentioned_item" not in json.loads(hints[0][1])


def test_erasing_the_reply_invalidates_the_reference():
    data = dict(atoms=[], replies=[dict(turn=0, topic="Rooms", items=list(SUMMARY), quote="Jade Loft")])
    first = Session("prior", "2030-10-04", [Turn("assistant", REPLY)], conversation_id="work")
    with InteractiveMemory(
        llm=LLMChoice("mock"), backend=Extract(data), store_path=":memory:", source_retention_minutes=0
    ) as m:
        m.ingest_session(first)
        followup = replace(
            first, session_id="later", turns=[Turn("user", "I chose the third option in group 1.")]
        )
        cid, _ = followup_facts(m.store, followup)[0]
        m.store.apply_forget("hide", [cid], [], first.date)
        assert not followup_facts(m.store, followup)
