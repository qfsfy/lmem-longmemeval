"""Exercise both immediate archive removal and a space which never stores transcripts."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3

import pytest

from lmem.llm.client import Completion, MockBackend
from lmem.memory.schema import Session, Turn
from systems.interactive import InteractiveMemory, LLMChoice


class InspectModel(MockBackend):
    def __init__(self, payload):
        self.payload = payload
        self.requests = []

    def complete(self, *, task, schema, user, extra, **kwargs):
        self.requests.append((task, user))
        if task == "extract":
            data = schema.model_validate(self.payload)
        else:
            assert task == "generate"
            claims = [
                {"claim": e["event_time"] or e["value"], "citations": [e["cite"]]}
                for e in extra["evidence"] if e.get("event")
            ]
            data = schema(answer="\n".join(c["claim"] for c in claims), claims=claims)
        return Completion(text=data.model_dump_json(), data=data)


@pytest.mark.parametrize("derived", [False, True])
def test_adjacent_numeric_clock_survives_without_the_turn(tmp_path, derived):
    text = "昨天15:30，我们签收了器材。"
    payload = dict(atoms=[dict(kind="event", predicate="received", object="器材",
                               quote="签收", date="", importance=0.8)])
    config = dict(store_path=str(tmp_path / "time.db"), llm=LLMChoice("mock"), derived_only=derived,
                  source_retention_minutes=0, source_excerpts=False, source_recall=False, verify=False)
    with InteractiveMemory(backend=InspectModel(payload), **config) as writer:
        writer.ingest_session(Session("delivered", "2028-03-01", [Turn("user", text)]))
        assert [t for t, _ in writer.backend.requests] == ["extract"]
    with InteractiveMemory(backend=InspectModel(None), **config) as reader:
        assert not reader.store.conn.execute("SELECT 1 FROM source_messages WHERE content <> ''").fetchone()
        (card,) = [c for c in reader.store.all_cards() if c.event]
        assert card.event_time == "2028-02-29" and card.observed_at == "2028-03-01"
        assert card.value == "器材 | 时刻=15:30"
        result = reader.answer("器材是什么时候签收的？", as_of="2028-03-02")
        (task, user), = reader.backend.requests
        assert task == "generate" and "15:30" in user and "2028-02-29" in user
        assert result["citations"] and text not in user + json.dumps(result["evidence"], ensure_ascii=False)


@pytest.mark.parametrize("text,quote,prompt,clock,expected", [
    ("We delivered the keys no later than 7 pm.", "delivered the keys", "When did we deliver the keys?",
     "7 pm", "no later than 7 pm"),
    ("我们在下午三点左右交付了钥匙。", "交付", "钥匙是什么时间交付的？", "下午三点", "下午三点左右"),
])
def test_bare_model_clock_recovers_the_qualifier_before_expiration(tmp_path, text, quote, prompt, clock, expected):
    focus = "keys" if text.isascii() else "钥匙"
    payload = dict(atoms=[dict(kind="event", predicate="delivered", object=f"{focus} | clock={clock}",
                               quote=quote, date="", importance=0.8)])
    config = dict(store_path=str(tmp_path / "bounded.db"), llm=LLMChoice("mock"), derived_only=True,
                  source_retention_minutes=0, source_excerpts=False, source_recall=False, verify=False)
    with InteractiveMemory(backend=InspectModel(payload), **config) as writer:
        writer.ingest_session(Session("arrival", "2028-02-29", [Turn("user", text)]))
        assert [t for t, _ in writer.backend.requests] == ["extract"]
    with InteractiveMemory(backend=InspectModel(None), **config) as reader:
        assert not reader.store.conn.execute("SELECT 1 FROM source_messages WHERE content <> ''").fetchone()
        card, = reader.store.all_cards()
        assert card.event.arguments[0].value == expected and card.event_time == ""
        result = reader.answer(prompt, as_of="2028-03-01")
        (task, user), = reader.backend.requests
        assert task == "generate" and expected in user and text not in user
        assert result["citations"]


@pytest.mark.parametrize("derived", [True, False])
@pytest.mark.parametrize("zh", [True, False])
def test_calendar_and_separate_speaker_facts_after_clean_reopen(tmp_path, derived, zh):
    when, action, device, recipient, rate, name = (
        ("昨晚八点一刻", "移交", "投影仪", "阿柳", "约 22 元/天", "星桥")
        if zh else ("yesterday at 8:15 pm", "transferred", "projector", "Mae", "about $22/day", "Starbridge")
    )
    statement, reply, question = (
        (
            "我昨晚八点一刻移交了两台投影仪给阿柳，还有说明书。你推荐哪家租赁店？",
            "去星桥租赁吧，每天大约 22 元，第二个方案是城南，每天 37 元。",
            "投影仪什么时候给了阿柳？你推荐了哪两家租赁店？",
        )
        if zh else (
            "I transferred two projector units to Mae yesterday at 8:15 pm. Any suggestions for rentals?",
            "Try Starbridge, at about $22 per day. A second place is Southside at $37 a day.",
            "When was the projector transferred to Mae and what rentals were recommended?",
        )
    )
    second = "城南 — 37 元/天" if zh else "Southside — $37/day"
    items = [f"{name} — {rate}", second]
    atom = dict(
        predicate="transferred",
        kind="event",
        object=f"{device} | quantity=2 | recipient={recipient}",
        date="",
        when=when,
        quote=action,
        importance=0.75,
    )
    payload = dict(atoms=[atom], replies=[dict(turn=1, topic="租赁" if zh else "Rentals", items=items, quote=name)])
    db = tmp_path / "local.db"
    config = dict(
        store_path=str(db), llm=LLMChoice("mock"), derived_only=derived,
        source_retention_minutes=0, source_excerpts=False, source_recall=False, verify=False,
    )
    sentinels = ("ERASE_THIS_REQUEST_798", "ERASE_THIS_RESPONSE_321")
    with InteractiveMemory(backend=InspectModel(payload), **config) as writer:
        session = Session(
            "shared", "2028-03-01",
            [Turn("user", statement + " " + sentinels[0]), Turn("assistant", reply + " " + sentinels[1])],
            conversation_id="kit",
        )
        writer.ingest_session(session)
        assert [t for t, _ in writer.backend.requests] == ["extract"]
        assert not writer.store.conn.execute("SELECT 1 FROM source_messages WHERE content <> ''").fetchone()
    archive = Path(str(db) + ".archive.sqlite3")
    assert archive.exists() is not derived
    for file in [db] if derived else [db, archive]:
        with closing(sqlite3.connect(file)) as sql:
            contents = "\n".join(sql.iterdump())
            assert all(text not in contents for text in (statement, reply, *sentinels))
    with InteractiveMemory(backend=InspectModel(None), **config) as reader:
        result = reader.answer(question, as_of="2028-03-02")
        assert [t for t, _ in reader.backend.requests] == ["generate"]
        prompt = reader.backend.requests[0][1]
        visible = json.dumps(result["evidence"], ensure_ascii=False)
        assert all(text not in prompt + visible for text in (statement, reply, *sentinels))
        for value in (device, recipient, when, "2028-02-29", name, rate, second):
            assert value in prompt
        cards = [c for c in reader.store.all_cards() if c.event]
        (report,) = [c for c in cards if not c.is_assistant_statement]
        (recommendation,) = [c for c in cards if c.is_assistant_statement]
        assert report.event.when == when and report.event_time == "2028-02-29"
        assert report.observed_at == "2028-03-01"
        assert recommendation.event.items == tuple(items)
        assert not recommendation.event_time and recommendation.subject == "assistant"
        assert len(result["citations"]) == 2
        for i in result["citations"]:
            brief = result["evidence"][i - 1]
            assert brief["source_refs"] and all("quote" not in ref for ref in brief["source_refs"])
