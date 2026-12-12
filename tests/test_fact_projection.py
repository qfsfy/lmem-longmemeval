"""Fact-only writes, lexical recovery and source-free conversational follow-ups."""

from contextlib import closing
import sqlite3

import pytest

from lmem.memory.input_pipeline import InputConfig, build_episodes, episode_token_count
from lmem.memory.memory_types import memory_type
from lmem.memory.schema import MemoryCard, Session, Turn
from lmem.memory.store import MemoryStore
from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
from systems.write import AtomStore, extract_cards_rules


def offline(path=":memory:", **options):
    return InteractiveMemory(LLMChoice("mock"), EmbedChoice("none"), str(path),
                             verify=False, touch_on_answer=False, **options)


def test_long_messages_live_only_in_archive_and_rule_claims_keep_precise_offsets(tmp_path):
    start = "我叫小冉。我住在苏州，喜欢喝茶。"
    original = start + "归档标记与无标点的长句" * 830 + "。我的猫叫团团。"
    reply = "建议提前预约。" + "archive-only-sentinel " * 400
    session = Session("complete", "2026-05-01", [Turn("user", original), Turn("assistant", reply)])
    path = tmp_path / "memory.db"
    with offline(path) as mem:
        mem.ingest_session(session)
        mem.ingest_session(session)
        cards = mem.store.all_cards()
        assert {c.value for c in cards} == {"小冉", "苏州", "喝茶", "团团", "提前预约"}
        assert len(cards) == 5
        for card in cards:
            assert card.value in card.content and " — " not in card.content
            refs = mem.sources.evidence_for(card.id)
            assert refs and all(r["quote"] == session.turns[r["turn_index"]].content[r["start"]:r["end"]]
                                for r in refs)
        assert not mem.search("archive-only-sentinel")
        assert mem.search("Where do I live?", 1)[0]["id"] == next(c.id for c in cards if c.value == "苏州")
        assert mem.search("我喜欢什么", 1)[0]["id"] == next(c.id for c in cards if c.value == "喝茶")
        archive = mem.store.archive_path
    with closing(sqlite3.connect(path)) as db:
        dump = "\n".join(db.iterdump())
        for passage in (start, "我住在苏州", "归档标记", "我的猫叫团团", "archive-only-sentinel", "建议提前预约"):
            assert passage not in dump
    with closing(sqlite3.connect(archive)) as db:
        assert db.execute("SELECT content FROM source_messages ORDER BY turn_index").fetchall() == [
            (original,), (reply,)]


def test_chinese_clause_boundaries_are_preferred_without_mutating_original():
    text = "我们在图书馆附近碰面，" * 150
    session = Session("window", "2026-05-02", [Turn("user", text)])
    eps = build_episodes(session, InputConfig(180, 20))
    assert len(eps) > 2 and all(episode_token_count(ep) <= 180 for ep in eps)
    assert all(ep.spans[-1].text.endswith("，") for ep in eps)
    assert "".join(span.text for ep in eps for span in ep.spans) == text
    # Overlong values must not be turned into a name or address prefix.
    long = Session("too-long", "2026-05-03", [Turn("user", "我叫" + "甲" * 2000 + "。")])
    assert not extract_cards_rules(long)
    with offline() as mem:
        assert mem.ingest_session(long)["cards_added"] == 0


@pytest.mark.parametrize("field", ["object", "subject", "scope", "predicate", "condition"])
def test_default_storage_rejects_echoes_in_published_fields(field):
    sentence = "我计划下周搬家。"
    session = Session("raw", "2026-05-01", [Turn("user", "记录一下。" + sentence + "稍后再聊。")])
    bad = dict(kind="event", predicate="moving", object="搬家", quote=sentence, importance=0.8)
    with MemoryStore() as db:
        writer = AtomStore(db)
        status = writer.add_atom_with_status({**bad, field: sentence}, session)
        assert status["status"] == "skipped_source_copy" and not db.all_cards()
        stats = writer.apply_atoms_with_stats(session, [{**bad, field: sentence}])
        assert stats.atoms_skipped_source_copy == 1
        assert sentence not in "\n".join(db.conn.iterdump())


def test_legacy_fragments_are_archived_and_replay_preserves_forgetting(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    fragment = "the middle of an assistant response ending mid-wor"
    with MemoryStore(path) as db:
        db.add_card(MemoryCard("note", fragment, subject="assistant", id="frag",
                               assertion_type="assistant_statement", session_id="before"))
        db.add_card(MemoryCard("profile", 'lives_in: 苏州 — "我住在苏州。"', id="home",
                               session_id="before", predicate="lives_in", value="苏州",
                               observed_at="2026-03-02", valid_from="2026-03-02"))
        db.apply_forget("forgot", ["home"], [("home", "我住在苏州。")], "2026-03-03")
    for _ in range(2):
        with offline(path) as mem:
            assert mem.store.get("frag") is None
            home, = mem.store.all_cards()
            assert home.id == "home" and home.forgotten and "我住在" not in home.content
            assert fragment not in "\n".join(mem.store.conn.iterdump())
            assert fragment in mem.store.conn.execute(
                "SELECT payload FROM archive.legacy_cards WHERE card_id='frag'").fetchone()[0]
            assert not mem.search("苏州")
    with offline(path) as mem:
        assert mem.store.restore_forget_cards("forgot") == ["home"]
        assert mem.search("苏州")[0]["id"] == "home"


def test_old_same_turn_duplicate_folds_without_merging_cited_or_distinct_observations(tmp_path):
    path = tmp_path / "profiles.sqlite3"
    day = "2026-01-01"
    with MemoryStore(path) as store:
        for cid, session_id, uses in (("atom", "same", 1), ("unused", "same", 0),
                                      ("cited", "same", 2), ("different", "another", 0)):
            store.add_card(MemoryCard("profile", "I live in London.", predicate="lives_in", value="London",
                                      id=cid, session_id=session_id, valid_from=day, observed_at=day,
                                      event_time=day if cid == "atom" else "", use_count=uses))
    with offline(path) as mem:
        assert {c.id for c in mem.store.all_cards()} == {"atom", "cited", "different"}
        assert mem.store.get("cited").use_count == 2
        assert mem.store.conn.execute("SELECT COUNT(*) FROM archive.legacy_cards").fetchone() == (4,)


@pytest.mark.parametrize("derived", [False, True])
def test_working_facts_never_read_a_message_or_change_stored_type(derived):
    with offline(derived_only=derived, typed_memory=True) as mem:
        for conversation, value in (("first", "蓝色"), ("second", "红色")):
            mem.ingest_text(f"我喜欢{value}。", "2026-01-01", conversation_id=conversation)
        def deny_payload(action, table, column, schema, trigger):
            if action == sqlite3.SQLITE_READ and (table, column) == ("source_messages", "content"):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        mem.store.conn.set_authorizer(deny_payload)
        query = "刚才我喜欢什么颜色？"
        for cid, value in (("second", "红色"), ("first", "蓝色")):
            result, = mem.search(query, k=1, conversation_id=cid)
            evidence, = mem.answer(query, conversation_id=cid)["evidence"]
            assert result["id"] == evidence["id"] and value in result["content"]
            assert result["memory_type"] == evidence["memory_type"] == "working"
            assert memory_type(mem.store.get(result["id"])) == "semantic"
        assert all(x["memory_type"] != "working" for x in mem.search(query, conversation_id="unknown"))
        assert not mem.search(query, conversation_id="second", known_at="2025-12-31")
        assert not mem.search("刚才的望远镜", conversation_id="second")
