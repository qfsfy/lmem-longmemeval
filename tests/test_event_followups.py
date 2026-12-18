"""Fact-only resolution of ranked, missing and repeated assistant statements."""

import json
import sqlite3
from dataclasses import replace

import pytest

from lmem.llm.client import Completion, MockBackend
from lmem.memory.events import EventFrame
from lmem.memory.fact_context import followup_facts, recent_facts
from lmem.memory.grounding import contextual_episodes
from lmem.memory.schema import Session, Turn
from systems.interactive import InteractiveMemory, LLMChoice
from systems.write import _event_fields, _ground_event, _ground_with_context


class _Backend(MockBackend):
    """Return one mutable set of extracted records for a sequence of writes."""

    def __init__(self, data):
        self.payload = data

    def complete(self, *, task, schema, **kwargs):
        assert task == "extract"
        return Completion(data=schema.model_validate(self.payload), text=json.dumps(self.payload))


@pytest.mark.parametrize(
    "last",
    [
        "empty",
        "empty_then_user",
        "forgotten",
        "available",
        "different_thread",
        "future",
        "only_user",
        "empty_same_write",
        "after_capture",
        "same_day",
    ],
)
@pytest.mark.parametrize("phrase", ["We booked option two.", "我订了第二个。"])
def test_missing_reply_never_renumbers_an_older_list_after_restart(tmp_path, last, phrase):
    first = Session(
        "sites",
        "2024-03-01",
        [
            Turn("user", "What are the pickup sites?"),
            Turn("assistant", "Brighton opens at 07:30, Hove after 11:00."),
        ],
        conversation_id="desk",
    )
    follow = Session("follow", "2024-03-02", [Turn("user", phrase)], conversation_id="desk")
    offer = dict(topic="Pickup", turn=1, quote="Brighton", items=["Brighton", "Hove"])
    data = dict(atoms=[], replies=[dict(topic="Sites", turn=0, quote="York", items=["York", "Rye"])])
    cfg = dict(
        llm=LLMChoice("mock"),
        backend=_Backend(data),
        store_path=str(tmp_path / "hint.db"),
        source_retention_minutes=0,
        source_recall=False,
        source_excerpts=False,
    )
    with InteractiveMemory(**cfg) as m:
        turns = [Turn("assistant", "The sites are York and Rye.")]
        if last == "empty_same_write":
            turns.extend(first.turns)
        old = Session("older", "2024-02-19", turns, conversation_id="desk")
        assert m.ingest_session(old)["extract_status"] == "ok"
        if last != "empty_same_write":
            if last == "after_capture":
                data.update(replies=[])
                m.ingest_session(follow)
            if last == "same_day":
                first = replace(first, date=old.date)
            if last == "future":
                first = replace(first, date="2024-03-10")
            if last == "different_thread":
                first = replace(first, conversation_id="different")
            if last == "only_user":
                first = replace(first, turns=[first.turns[0]])
            data.update(replies=[offer] if last in {"forgotten", "available"} else [])
            m.ingest_session(first)
            if last == "forgotten":
                (current,) = [c for c in m.store.all_cards() if c.session_id == first.session_id]
                m.store.apply_forget("forget-current", [current.id], [], first.date)
            if last == "empty_then_user":
                m.ingest_session(
                    Session("ack", first.date, [Turn("user", "Thanks!")], conversation_id="desk")
                )
    with InteractiveMemory(**cfg) as m:
        assert not m.store.conn.execute("select 1 from source_messages where content<>''").fetchone()

        def no_text(action, table, column, *_):
            if action == sqlite3.SQLITE_READ and column in {"content", "quote", "reason"}:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        m.store.conn.set_authorizer(no_text)
        assert any("Rye" in line for _, line in recent_facts(m.store, follow))
        rows = [json.loads(line) for _, line in followup_facts(m.store, follow)]
        hints = [row["items"] for row in rows if "items" in row]
        m.store.conn.set_authorizer(None)
        if last in {"future", "different_thread", "only_user", "after_capture"}:
            assert hints == [["York", "Rye"]]
        elif last == "available":
            assert hints == [offer["items"]]
        else:
            assert hints == []


@pytest.mark.parametrize("conversation", ["glass", "metal"])
@pytest.mark.parametrize("second", ["2028-09-13", "2028-09-24"])
def test_repeated_options_are_anchored_to_the_latest_reply(tmp_path, conversation, second):
    first = Session(
        "ses1",
        "2028-09-13",
        [Turn("assistant", "We could offer Lapis Lodge and Oak Mill.")],
        conversation_id="glass",
    )
    repeat = replace(first, session_id="ses2", conversation_id=conversation, date=second)
    choice = replace(repeat, session_id="choice", turns=[Turn("user", "I booked the second one.")])
    data = dict(
        atoms=[
            dict(
                kind="other",
                predicate="proposes",
                object="Studios | 1. Lapis Lodge | 2. Oak Mill",
                date="",
                quote="Lapis Lodge",
                importance=0.6,
            )
        ]
    )
    cfg = dict(
        llm=LLMChoice("mock"),
        backend=_Backend(data),
        store_path=str(tmp_path / "repeat.db"),
        source_retention_minutes=0,
    )
    with InteractiveMemory(**cfg) as m:
        for msg in (first, repeat, repeat):
            m.ingest_session(msg)
    with InteractiveMemory(**cfg) as m:
        assert not m.store.conn.execute("select 1 from source_messages where content<>''").fetchone()
        ((cid, line),) = followup_facts(m.store, choice)
        assert len(m.store.all_cards()) == 2
        assert m.store.get(cid).session_id == "ses2"
        assert json.loads(line)["day"] == second
        data["atoms"] = [
            dict(
                kind="event",
                object="Oak Mill",
                predicate="booked",
                quote="booked",
                date="",
                importance=0.8,
                antecedents=["F0"],
            )
        ]
        m.ingest_session(choice)
        (child,) = [c for c in m.store.all_cards() if c.session_id == "choice"]
        assert m.store.fact_dependents([cid]) == {child.id: [cid]}


@pytest.mark.parametrize("lang", ["en", "zh"])
@pytest.mark.parametrize("select", [1, 2, None, 3])
@pytest.mark.parametrize("intervening", [True, False])
def test_followup_uses_only_the_named_group_after_erasure(tmp_path, lang, select, intervening):
    if lang == "en":
        names = [["Lotus Works", "Mira"], ["Mira", "Tern Hall"]]
        topics = ["Morning workshops", "Evening workshops"]
        phrase = f"I joined section {select}'s second option." if select else "I chose the second option."
    else:
        names = [["莲阁", "晴岚"], ["晴岚", "蓝树堂"]]
        topics = ["上午活动", "下午活动"]
        phrase = f"我订了第{select}组的第二项。" if select else "我选了第二个。"
    text = "\n\n".join(
        f"## {topic}\n1. **{a}** — 30 €\n2. **{b}** — 70 €" for topic, (a, b) in zip(topics, names)
    )
    atoms = [
        dict(
            kind="other",
            predicate="suggestions",
            object=f"{topic} | 1. {a} | 2. {b}",
            quote=a,
            importance=0.7,
            date="",
        )
        for topic, (a, b) in zip(topics, names, strict=True)
    ]
    cfg = dict(llm=LLMChoice("mock"), store_path=str(tmp_path / "sections.db"), source_retention_minutes=0)
    first = Session("plan", "2031-03-02", [Turn("assistant", text)], conversation_id="studio")
    follow = replace(first, session_id="pick", turns=[Turn("user", phrase)])
    with InteractiveMemory(backend=_Backend(dict(atoms=atoms)), **cfg) as m:
        stat = m.ingest_session(first)
        assert stat["extract_status"] == "ok"
        cards = sorted(m.store.all_cards(), key=lambda c: c.event.group)
        assert [c.event.group for c in cards] == [(1, 2), (2, 2)]
        assert [[o.name for o in c.event.options] for c in cards] == names
        for i, card in enumerate(cards):
            locations = m.sources.reference_locations(card.id)
            assert {text[r["start"] : r["end"]] for r in locations} == set(names[i])
            assert all(text.index(topics[i]) < r["start"] for r in locations)
            if i == 0:
                assert all(r["end"] < text.index(topics[1]) for r in locations)
        if intervening:
            atoms.clear()
            m.ingest_session(replace(first, session_id="ack", turns=[Turn("user", "OK")]))
    with InteractiveMemory(backend=_Backend(dict(atoms=[])), **cfg) as m:
        assert not m.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()
        records = [json.loads(line) for _, line in followup_facts(m.store, follow)]
        assert len(records) == int(select in {1, 2})
        if records:
            assert records[0]["items"] == names[select - 1]
            assert records[0]["group"] == dict(position=select, total=2)


def test_explicit_group_is_not_resolved_against_an_unverified_list(tmp_path):
    body = "1. Birch\n2. Lake\n\n1. Ash\n2. Tide"
    # Even a supported pair from different groups doesn't identify the requested group.
    data = dict(
        atoms=[
            dict(
                kind="other",
                predicate="places",
                object="Sheds | 1. Birch | 2. Tide",
                quote="Birch",
                importance=0.5,
                date="",
            )
        ]
    )
    first = Session("A", "2028-09-16", [Turn("assistant", body)], conversation_id="garden")
    follow = replace(first, session_id="B", turns=[Turn("user", "I chose the last one in group 1.")])
    with InteractiveMemory(
        llm=LLMChoice("mock"),
        backend=_Backend(data),
        source_retention_minutes=0,
        store_path=str(tmp_path / "x.db"),
    ) as m:
        m.ingest_session(first)
        assert len(m.store.all_cards()) == 1
        assert not followup_facts(m.store, follow)


@pytest.mark.parametrize(
    "options",
    [
        ("1. Bridge", "2. Pearl"),
        ("1. BRIDGEHEAD", "2. Pearl"),
        ("1. Bay", "2. Pier"),
        ("1. Pearl", "2. Bridgehead"),
        ("1. Bridgehead", None),
        ("1. Bridgehead", "2. Pearl", "3. Pier"),
        ("1. Bridgehead", "2. Pier"),
    ],
)
def test_group_membership_requires_whole_names_and_correct_order(options):
    from systems.reply_repair import assign_group

    body = "1. Bridgehead\n2. Pearl\n\n1. Bay\n2. Pier\n\n1. Bay\n2. Pier"
    frame = EventFrame("Sites", items=options)
    assert assign_group(frame, body) is None


@pytest.mark.parametrize("style", ["antecedent", "source", "implicit"])
@pytest.mark.parametrize("proposal", ["", "2028-02-15"])
@pytest.mark.parametrize(
    "phrase,quote,expected,clock",
    [
        ("I visited the second one yesterday at 8:30 am.", "visited", "2028-02-29", "8:30 am"),
        ("I visited it two days ago.", "visited", "2028-02-28", ""),
        ("我昨天上午九点去了第二个。", "去了", "2028-02-29", "上午九点"),
        ("我在2天前去了第二个。", "去了", "2028-02-28", ""),
    ],
)
def test_antecedent_supplies_a_place_not_the_day_of_the_visit(
    tmp_path, style, proposal, phrase, quote, expected, clock
):
    prior = Session(
        "options",
        "2028-02-15",
        [Turn("assistant", "Consider Pine Hall and Ravel Gallery for your visit.")],
        conversation_id="local",
    )
    choice = Session("choice", "2028-03-01", [Turn("user", phrase)], conversation_id="local")
    data = dict(
        atoms=[
            dict(
                kind="other",
                predicate="suggests",
                object="Exhibits | 1. Pine Hall | 2. Ravel Gallery",
                quote="Pine Hall",
                date="",
                importance=0.6,
            )
        ]
    )
    cfg = dict(
        llm=LLMChoice("mock"),
        backend=_Backend(data),
        store_path=str(tmp_path / "facts.db"),
        source_retention_minutes=0,
        source_recall=False,
        source_excerpts=False,
    )
    with InteractiveMemory(**cfg) as m:
        assert m.ingest_session(prior)["extract_status"] == "ok"
    with InteractiveMemory(**cfg) as m:
        ((parent, _),) = followup_facts(m.store, choice)
        atom = dict(
            kind="event",
            predicate="visited",
            object="Ravel Gallery",
            quote=quote,
            date=proposal,
            importance=0.7,
            source_ids=["T0"],
        )
        if style == "antecedent":
            atom["antecedents"] = ["F0"]
        if style == "source":
            atom["source_ids"].append("F0")
        data.update(atoms=[atom])
        assert m.ingest_session(choice)["extract_status"] == "ok"
        assert not m.store.conn.execute("select 1 from source_messages where content<>''").fetchone()
    with InteractiveMemory(**cfg) as m:
        (child,) = [c for c in m.store.all_cards() if c.event and c.session_id == "choice"]
        assert (child.event_time, child.time_precision) == (expected, "day")
        assert child.observed_at == choice.date and child.valid_from == expected
        assert clock in child.value
        assert m.store.fact_dependents([parent]) == {child.id: [parent]}


@pytest.mark.parametrize(
    "text,anchor,date,expected",
    [
        ("I visited it yesterday.", "visited", "", "2028-02-29"),
        ("I visited it the same day as before.", "visited", "2028-02-15", "2028-02-15"),
        ("I chose yesterday's recommendation.", "chose", "", ""),
        ("I reserved it for tomorrow.", "reserved", "", ""),
        ("I reserved it two days after the visit.", "reserved", "", ""),
        ("I met the owner from yesterday's meeting.", "met", "", ""),
        ("I visited the place she opened yesterday.", "visited", "", ""),
        ("I decided today and will visit tomorrow.", "decided", "", "2028-03-01"),
        ("我前天去了那儿。", "去了", "", "2028-02-28"),
        ("我选了他昨天提过的那个。", "选了", "", ""),
        ("我预约的是明天的班次。", "预约", "", ""),
    ],
)
def test_supporting_quote_does_not_own_a_local_time(text, anchor, date, expected):
    session = Session(
        "s", "2028-03-01", [Turn("assistant", "Some other choices include Pier Seven."), Turn("user", text)]
    )
    (ep,) = contextual_episodes(session)
    atom = _event_fields(
        dict(
            kind="event",
            predicate="choice",
            object="Pier Seven",
            date=date,
            quote=anchor,
            importance=0.7,
            time_precision="day" if date else "unknown",
            source_ids=["T1"],
            supporting_quotes=[dict(source_id="T0", quote="Pier Seven")],
        )
    )
    result, reason = _ground_event(atom, ep)
    assert result, reason
    assert result["date"] == expected


@pytest.mark.parametrize("style", ["antecedent", "source", "implicit"])
@pytest.mark.parametrize(
    "text,verb",
    [
        ("I visited the place you suggested yesterday.", "visited"),
        ("I visited the site mentioned yesterday.", "visited"),
        ("我去了你昨天推荐的场地。", "去了"),
    ],
)
def test_nested_date_is_not_transferred_by_the_form_of_the_link(style, text, verb):
    session = Session("follow", "2028-03-01", [Turn("user", text)])
    (ep,) = contextual_episodes(session)
    atom = _event_fields(
        dict(
            kind="event",
            predicate="visit",
            object="Linden House",
            date="",
            quote=verb,
            importance=0.7,
            source_ids=["T0"],
        )
    )
    if style == "antecedent":
        atom["antecedents"] = ["F0"]
    if style == "source":
        atom["source_ids"].append("F0")
    hint = ("entry", json.dumps(dict(value="Linden House", subject="assistant", speaker="assistant")))
    result, reason = _ground_with_context(atom, ep, [hint])
    assert result, reason
    assert result["_fact_dependencies"] == [hint]
    assert not result["date"]
