import sqlite3
from dataclasses import replace

import pytest

from lmem.llm.client import Completion, MockBackend
from lmem.memory.schema import MemoryCard, Session, Turn
from lmem.memory.store import MemoryStore
from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice


class ClaimBackend(MockBackend):
    def __init__(self, verdict="yes", invalid=False):
        self.verdict = verdict
        self.invalid = invalid

    def complete(self, *, task, schema=None, extra=None, **kwargs):
        if task == "verify":
            return Completion(text=self.verdict)
        if task != "generate":
            return super().complete(task=task, schema=schema, extra=extra, **kwargs)
        refs = [e["cite"] for e in extra["evidence"] if e["predicate"] == "lives_in"]
        statement = "The user lives in Austin."
        answer = schema(answer=statement, claims=[
            {"claim": statement, "citations": [999] if self.invalid else refs[:1]},
            {"claim": "This conclusion was never in the answer.", "citations": [1]},
        ])
        return Completion(text=answer.model_dump_json(), data=answer)


def kernel(db, **kwargs):
    return InteractiveMemory(llm=LLMChoice(protocol="mock"), embed=EmbedChoice(tier="none"),
                             store_path=str(db), derived_only=True, **kwargs)


def test_shared_configuration_enables_source_search_on_archives(tmp_path):
    from lmem import settings
    from lmem.runtime import RuntimeConfig

    document = settings.default_document()
    document["memory"]["source_excerpts"] = True
    document["storage"]["path"] = str(tmp_path / "archive.sqlite3")
    config = RuntimeConfig.from_document(settings.validate_document(document), env={})
    with config.create_memory() as memory:
        memory.capture_source_session(Session("s", "2024-01-12", [Turn("user", "My kayak is yellow.")]))
        assert memory.search("kayak")[0]["source_refs"][0]["turn_index"] == 0
        assert memory.search("kayak", use_source_excerpts=False) == []
    document["memory"]["derived_only"] = True
    with pytest.raises(settings.ConfigValidationError, match="source_excerpts"):
        settings.validate_document(document)


def populate(memory):
    session = Session("source", "2024-01-12", [
        Turn("user", "I live in Austin. This sentence is a storage canary."),
        Turn("user", "我叫小舟。"),
        Turn("assistant", "This entire assistant message is a separate canary."),
    ])
    memory.ingest_session(session)


@pytest.mark.parametrize("verdict,invalid,expected", [
    ("yes", False, 1), ("yes", True, 0), ("no", False, 0),
])
def test_only_returned_claims_strengthen_evidence(tmp_path, verdict, invalid, expected):
    with kernel(tmp_path / "facts.sqlite3", backend=ClaimBackend(verdict, invalid), verify=True) as memory:
        populate(memory)
        out = memory.answer("Where do I live?")
        cards = memory.store.all_cards()
        assert len(out["evidence"]) >= 2
        assert len(out["citations"]) == len(out["claim_citations"]) == expected
        assert sum(c.use_count for c in cards) == sum(c.access_count for c in cards) == expected
        assert sum(c.retrieval_count for c in cards) == len(out["evidence"])
        if expected:
            ref = out["evidence"][out["citations"][0]-1]["source_refs"][0]
            assert ref["session_id"] == "source" and ref["turn_index"] == 0
            assert ref["start"] < ref["end"] and "quote" not in ref
        ranked = memory.search("Austin")
        assert ranked
        assert sum(c.use_count for c in memory.store.all_cards()) == expected
        assert sum(c.retrieval_count for c in memory.store.all_cards()) == len(out["evidence"]) + len(ranked)


def test_derived_space_survives_reopen_without_transcript(tmp_path):
    db = tmp_path / "derived.sqlite3"
    with kernel(db) as memory:
        populate(memory)
        assert memory.store.conn.execute("SELECT count(*) FROM source_messages WHERE content<>''").fetchone() == (0,)
    assert not (tmp_path / "derived.sqlite3.archive.sqlite3").exists()
    with sqlite3.connect(db) as conn:
        dump = "\n".join(conn.iterdump())
        assert "canary" not in dump and "我叫小舟。" not in dump
        assert conn.execute("SELECT COUNT(*) FROM memory_evidence").fetchone()[0] >= 2
    with kernel(db) as memory:
        assert any("Austin" in c.content for c in memory.store.all_cards())
    with pytest.raises(ValueError, match="策略不同"):
        InteractiveMemory(store_path=str(db))


def test_archived_space_cannot_be_silently_switched(tmp_path):
    db = tmp_path / "product.sqlite3"
    with InteractiveMemory(store_path=str(db)) as memory:
        populate(memory)
    with pytest.raises(ValueError, match="策略不同"):
        kernel(db)
    with sqlite3.connect(db) as conn:
        assert not conn.execute("SELECT 1 FROM sqlite_master WHERE name='source_messages'").fetchone()
    with sqlite3.connect(str(db) + ".archive.sqlite3") as conn:
        assert conn.execute("SELECT COUNT(*) FROM source_messages WHERE content LIKE '%canary%'").fetchone()[0] == 2


def test_claims_must_identify_conclusions_and_report_incomplete_coverage():
    from lmem.pipeline.generator import AnswerObj
    answer = AnswerObj(answer="She lives in New York. She works in Albany.", claims=[
        {"claim": "York", "citations": [1]},
        {"claim": "She works in Albany.", "citations": [2]},
        {"claim": "She lives in New York.", "citations": ["first"]},
    ])
    supported = answer.supported_claims(2)
    assert supported == [{"claim": "She works in Albany.", "citations": [2]}]
    assert not answer.claims_cover_answer(supported)


def test_harness_exposes_verification_status_for_an_empty_memory():
    from lmem.config import HarnessConfig
    from lmem.pipeline.harness import MemoryHarness

    with MemoryHarness(HarnessConfig(backend="mock", store_path=":memory:")) as harness:
        result = harness.answer("Which museum did I visit?")
        assert result.abstained
        assert result.reader_verification == {"strategy": "legacy", "initial": "not_run", "revision": "not_attempted"}


def test_cited_card_survives_capacity_pressure_over_merely_retrieved_card(tmp_path):
    with kernel(tmp_path / "capacity.sqlite3", backend=ClaimBackend(), verify=True, capacity=2) as memory:
        populate(memory)
        out = memory.answer("Where do I live?")
        assert out["citations"]
        cited_id = out["evidence"][out["citations"][0] - 1]["id"]
        exposed_id = next(item["id"] for item in out["evidence"] if item["id"] != cited_id)
        # All three facts share a day and the mock extractor assigns equal importance.
        memory.ingest_session(Session("more", "2024-01-12", [Turn("user", "我喜欢蓝色。")]))
        assert memory.store.get(cited_id) is not None
        assert memory.store.get(exposed_id) is None


def test_store_stats_count_current_card_states_without_loading_rows(monkeypatch):
    with MemoryStore() as store:
        day = "2024-03-09"
        monkeypatch.setattr("lmem.memory.store.today_iso", lambda: day)
        store.add_session("source", day, 1)
        assert store.stats() == {"sessions": 1, "cards": 0, "active": 0, "forgotten": 0, "by_kind": {}}

        cards = [
            MemoryCard(kind="fact", content="current fact"),
            MemoryCard(kind="fact", content="future fact", valid_from="2024-03-10"),
            MemoryCard(kind="fact", content="scheduled replacement", valid_to="2024-03-10", superseded_by="new"),
            MemoryCard(kind="fact", content="old replacement", valid_to="2024-03-09", superseded_by="new"),
            MemoryCard(kind="fact", content="manually invalid", valid_to="2024-03-10"),
            MemoryCard(kind="fact", content="corrected fact", corrected_by="new"),
            MemoryCard(kind="event", content="future event", valid_from="2024-03-10", assertion_type="user_statement"),
            MemoryCard(kind="note", content="forgotten note", forget_request_id="request"),
            MemoryCard(kind="note", content="legacy forgotten note", forget_request_id=""),
        ]
        for card in cards:
            store.add_card(card)
        expected = {"sessions": 1, "cards": 9, "active": 3, "forgotten": 2}
        kinds = {"fact": 6, "event": 1, "note": 2}
        for name in ("all_cards", "sessions"):
            monkeypatch.setattr(store, name, lambda: pytest.fail("Stats must aggregate inside SQLite"))
        assert store.counts() == expected
        assert store.stats() == {**expected, "by_kind": kinds}
        # The scheduled fact becomes active as an earlier fact expires.
        day = "2024-03-11"
        assert store.stats() == {**expected, "by_kind": kinds}
        # Prove the count changes on the clock alone, without a write or cache refresh.
        day = "2024-03-08"
        assert store.counts() == {**expected, "active": 4}
        assert store.stats() == {**expected, "active": 4, "by_kind": kinds}


def test_lexical_index_refreshes_after_other_connection_updates_content(tmp_path):
    path = tmp_path / "index.sqlite3"
    with MemoryStore(path) as writer, MemoryStore(path) as reader:
        card = MemoryCard(kind="note", content="graphite")
        writer.add_card(card)
        assert [hit.content for hit, _ in reader.search("graphite", 3)] == ["graphite"]
        assert reader.search("amethyst", 3) == []
        writer.add_card(replace(card, content="amethyst"))
        assert reader.search("graphite", 3) == []
        assert [hit.content for hit, _ in reader.search("amethyst", 3)] == ["amethyst"]
