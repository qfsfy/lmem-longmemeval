"""Regression tests for conservative extraction recovery, evidence and display."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lmem.memory.routing import plan_evidence, prefer_direct_excerpt, route_cards
from lmem.memory.schema import MemoryCard, Session, Turn
from lmem.ui import fact_overview
from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
from systems.query import analyze_query_rules
from systems.write import _complete_prefix, extract_atoms_with_status


ATOM = dict(predicate="visited", object="Bath", quote="I visited Bath", importance=.7,
            date="", kind="event")


def prefix(*atoms):
    return '{"atoms":[' + ','.join(json.dumps(a) for a in atoms) + ',{"object":"unfinished'


def test_recover_only_sealed_supported_facts_and_preserve_failure_status():
    payload = prefix(ATOM, dict(ATOM, object="London"), dict(ATOM, predicate="lives_in"),
                     dict(ATOM, action="retrieve"), dict(ATOM, update_intent="change"),
                     dict(ATOM, predicate="cancelled_move"),
                     dict(ATOM, object="Rome", quote="I visited Rome"))
    backend = Mock()
    backend.complete.return_value = SimpleNamespace(text=payload, data=None, finish_reason="length")
    session = Session("s", "2025-01-12", [Turn("assistant", "I visited Bath in April.")])
    result = extract_atoms_with_status(backend, None, session)
    assert result.reason == "partial"
    assert result.detail["schema"] == "complete_prefix"
    assert result.detail["model_calls"] == 1 and not result.retried
    assert "Bath" not in json.dumps(result.detail)
    card, = result.atoms
    assert card["subject"] == "assistant" and card["assertion_type"] == "assistant_statement"
    assert card["object"] == "Bath" and card["source_refs"]


def test_recovery_does_not_repair_malformed_or_search_for_nested_fragments():
    one = json.dumps(ATOM)
    for text in ['{"atoms":[{"bad":,' + one, '{"atoms":[' + one + 'x',
                 '{"atoms":[{"object":"other",' + one[1:],
                 'comment ' + prefix(ATOM), prefix(dict(ATOM, importance="0.7")),
                 prefix(dict(ATOM, new_field=True)), prefix(dict(ATOM, importance=2)),
                 '{"atoms":[{"quote":' + json.dumps(one)]:
        assert _complete_prefix(text) == []


def fact(slot, value, **kw):
    return MemoryCard("atom", f"{slot}: {value}", predicate=slot, value=value, **kw)


def test_disabling_experiment_writes_a_baseline_compatible_config(tmp_path):
    from lmem import settings

    path = tmp_path / "lmem.json"
    config = settings.default_document()
    for enabled in (True, False):
        config["memory"]["adaptive_retrieval"] = enabled
        settings.save_document(config, path=path, env={})
        assert ("adaptive_retrieval" in json.loads(path.read_bytes())["memory"]) == enabled
        assert settings.load_document(path=path, env={}).document == config


@pytest.mark.parametrize("question", ["我现在住在哪里？", "Where do I live now?"])
def test_slot_requires_current_user_claim(question):
    info = analyze_query_rules(question)
    noisy = [fact("likes", "Bath"), fact("lives_in", "Oslo", subject="friend"),
             fact("lives_in", "Madrid", scope="project:N"), fact("lives_in", "Kyoto", condition="if"),
             fact("lives_in", "Seoul", superseded_by="absent", valid_to="2024-01-02")]
    assert route_cards(noisy, question, info)[0] == noisy
    current = fact("lives_in", "Rome")
    negated = fact("lives_in", "Berlin", assertion_type="negated")
    cards, channel = route_cards([*noisy[:3], current, negated], question, info)
    assert channel == "profile" and cards == [current, negated]


def test_lookup_keeps_topic_same_turn_and_unknown_on_long_packets():
    question = "What brand was the amber compass?"
    cards = [fact("brand", "amber compass", session_id="source")]
    cards += [fact("book", ("geology " * 90) + str(i)) for i in range(10)]
    tail = [fact("origin", "London", session_id="source"), fact("brand", "X"),
            fact("maker", "amber"), MemoryCard("note", "Miscellaneous")]
    cards.extend(tail)
    result, meta = plan_evidence(cards, question, {"qtype": "single_session_user"}, 2400)
    assert result == cards[:6] + tail
    assert meta["evidence_soft_target"] == 512 and meta["evidence_filtered_cards"] == 5
    for q in ["我的住址以前和现在有何变化？", "How many amber compass designs?", "Any advice?"]:
        assert plan_evidence(cards, q, analyze_query_rules(q), 2400)[0] == cards
    assert plan_evidence(cards, question, analyze_query_rules(question), 256)[0] == cards
    quote = MemoryCard("source_excerpt", "amber compass")
    assert prefer_direct_excerpt(cards[1], quote, question)
    assert not prefer_direct_excerpt(cards[0], quote, question)
    assert plan_evidence([*cards, quote], question, analyze_query_rules(question), 2400)[0] == [*cards, quote]


def test_fact_overview_regenerated_from_current_evidence_without_writeback():
    with InteractiveMemory(LLMChoice("mock"), EmbedChoice("none"), ":memory:") as memory:
        for i, text in enumerate(["我住在苏州。", "我叫小桥。我搬到了广州。我喜欢青茶。仅归档 RAW_012345678。"], 1):
            memory.ingest_session(Session(f"s{i}", f"2025-05-0{i}", [Turn("user", text)], "demo"))
        for extra in [fact("likes", "excluded", forget_request_id="f"),
                      fact("likes", "excluded", corrected_by="c"),
                      fact("likes", "excluded", valid_to="2020-02-01"),
                      fact("likes", "excluded", subject="assistant", assertion_type="assistant_statement"),
                      fact("likes", "excluded", scope="project:q")]:
            memory.store.add_card(extra)
        before = memory.store.all_cards()
        view = fact_overview(memory)
        old, new = view["changes"][0]
        assert "苏州" in old["content"] and "广州" in new["content"]
        assert view["counts"] == {"profile": 3, "changes": 1, "related": 1}
        assert all(p["sources"] == 1 and "苏州" not in p["content"] for p in view["profile"])
        assert len(view["related"][0]) == 3
        assert "RAW_" not in json.dumps(view) and "excluded" not in json.dumps(view)
        assert memory.store.all_cards() == before
        memory.store.conn.execute("UPDATE cards SET forget_request_id='f2' WHERE id=?", (new["id"],))
        refreshed = fact_overview(memory)
        assert not refreshed["changes"]
        assert "广州" not in json.dumps(refreshed, ensure_ascii=False)
