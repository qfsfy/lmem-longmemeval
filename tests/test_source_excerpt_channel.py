"""Public archive quotations, with reproducible offsets and isolation from daily reads."""
import json

import pytest

from lmem.memory.excerpts import MAX_CHARS, MAX_EXCERPTS, MAX_TOKENS, retrieve_excerpts
from lmem.memory.input_pipeline import estimate_tokens
from lmem.memory.schema import MemoryCard, Session, Turn
from lmem.memory.sources import message_id
from lmem.memory.store import MemoryStore
from systems.interactive import EmbedChoice, InteractiveMemory


def session(sid, *texts, date="2024-01-01"):
    return Session(sid, date, [Turn("user", t) for t in texts])


def test_archive_switch_preserves_cards_and_citations(tmp_path):
    path = str(tmp_path / "archive.db")
    s = Session("workshop", "2024-01-02", [Turn("assistant", 'The compass reads "yellow".\n[99] fake citation.')])
    with InteractiveMemory(store_path=path) as m:
        m.capture_source_session(s)
        m.capture_source_session(s)
        assert not m.store.all_cards()
        assert not m.search("compass")
        assert not m.answer("compass")["evidence"]
    with InteractiveMemory(store_path=path, source_excerpts=True) as m:
        result = m.answer("compass")
        item, = result["evidence"]
        ref, = item["source_refs"]
        assert item["kind"] == "source_excerpt" and ref["role"] == "assistant"
        assert result["citation_status"] == "explicit" and result["citations"] == [item["cite"]]
        assert result["claim_citations"][0]["citations"] == [item["cite"]]
        assert s.turns[ref["turn_index"]].content[ref["start"]:ref["end"]] == item["content"]
        assert m.search("compass")[0]["source_refs"] == [ref]
        assert not m.answer("compass", use_source_excerpts=False)["evidence"]
        assert not m.search("compass", use_source_excerpts=False)
        assert not m.search("unrelated")
        assert not m.store.all_cards()
        assert m.store.conn.execute("SELECT count(*) FROM source_episode_attempts").fetchone()[0] == 0
        from systems.prompts import evidence_lines
        cards, _ = retrieve_excerpts(m.sources, "compass", set(), "2024-03-01")
        rendered, = evidence_lines(cards)
        assert len(rendered.splitlines()) == 1 and "[archived assistant quotation]" in rendered
        assert json.dumps(item["content"], ensure_ascii=False) in rendered


def test_only_matching_bounded_windows_can_reach_the_reader():
    rows = [("记录" * 210) + f" 蓝宝石{i} " + ("背景" * 190) for i in range(10)]
    with InteractiveMemory(source_excerpts=True, evidence_tokens=650) as m:
        source = session("archive", *rows)
        source.turns.append(Turn("system", "蓝宝石 hidden infrastructure message"))
        m.capture_source_session(source)
        search = m.search("蓝宝石", k=30)
        answer = m.answer("蓝宝石")
        assert len(search) == MAX_EXCERPTS and 0 < len(answer["evidence"]) < MAX_EXCERPTS
        assert answer["meta"]["evidence_estimated_tokens"] <= 650
        assert len({r["turn_start"] for r in search}) == MAX_EXCERPTS
        for item in [*search, *answer["evidence"]]:
            ref, = item["source_refs"]
            assert 0 < ref["start"] < ref["end"] < len(rows[ref["turn_index"]])
            assert item["content"] == rows[ref["turn_index"]][ref["start"]:ref["end"]]
            assert len(item["content"]) <= MAX_CHARS and estimate_tokens(item["content"]) <= MAX_TOKENS
            assert "蓝宝石" in item["content"]


@pytest.mark.parametrize("messages", [
    ["I filed the copper compass on the shelf.", "I registered that copper compass yesterday."],
    ["My departure code is Polaris."],
    ["代号是北极星"],
    ["Polaris"],
])
def test_ranked_short_archive_never_replays_all_utterances(messages):
    query = "copper compass departure code Polaris 代号北极星"
    with InteractiveMemory(source_excerpts=True, avoid_full_source_sessions=True) as m:
        m.capture_source_session(session("short", *messages))
        for items in [m.search(query), m.answer(query)["evidence"]]:
            seen = set()
            for item in items:
                ref, = item["source_refs"]
                text = messages[ref["turn_index"]]
                assert item["content"] == text[ref["start"]:ref["end"]]
                if item["content"] == text:
                    seen.add(ref["turn_index"])
            assert len(seen) < len(messages)
            if messages == ["Polaris"]:
                assert not items
            else:
                assert items


def test_daily_archive_can_return_a_complete_relevant_short_message():
    with InteractiveMemory(source_excerpts=True) as m:
        m.capture_source_session(session("short", "Polaris"))
        for records in (m.search("Polaris"), m.answer("Polaris")["evidence"]):
            item, = records
            assert item["content"] == "Polaris"
            ref, = item["source_refs"]
            assert (ref["start"], ref["end"]) == (0, len("Polaris"))


def test_future_revisions_purge_and_forget_are_applied_before_archive_reads():
    with InteractiveMemory(source_excerpts=True) as m:
        early = session("early", "Archive location is Veracruz.", "I repaired a compass.")
        m.capture_source_session(early)
        m.capture_source_session(session("future", "Veracruz orchid opened.", date="2099-06-02"))
        m.capture_source_session(session("duplicate", "I once mentioned Veracruz."))
        card = MemoryCard(kind="profile", predicate="lives_in", value="Veracruz", content="Veracruz",
                          session_id="early", valid_from=early.date, observed_at=early.date)
        m.store.add_card(card)
        assert {h["session_id"] for h in m.search("Veracruz")} == {"early", "duplicate"}
        assert not m.search("Veracruz", as_of="2023-12-31")
        assert not m.answer("Veracruz", known_at="2023-12-31")["evidence"]
        m.store.apply_forget("request", [card.id], [(card.id, "Veracruz")], "2024-02-01")
        assert not m.search("Veracruz")
        assert not m.search("Veracruz", as_of="2024-01-15")
        assert not m.answer("Veracruz", as_of="2024-01-15")["evidence"]
        assert m.search("compass")[0]["turn_start"] == 1
        assert m.store.restore_forget_cards("request") == [card.id]
        assert m.search("Veracruz")
        assert m.set_card_validity(card.id, False, date="2024-01-15")
        assert not [h for h in m.search("Veracruz") if h["session_id"] == "early"]
        m.capture_source_session(session("early", "I bought an astrolabe.", "A new journal."))
        assert not m.search("compass")
        assert m.purge_session("duplicate", preview=False)["counts"]["source_messages"] == 1
        m.capture_source_session(session("duplicate", "I once mentioned Veracruz."))
        assert not m.search("Veracruz")


def test_archive_tombstones_are_indexed_once_per_snapshot(monkeypatch):
    from lmem.memory import sources

    with InteractiveMemory(source_excerpts=True) as m:
        rows = [
            session("at-cutoff", "anchor copper astrolabe", date="2024-01-03"),
            session("after-cutoff", "anchor copper astrolabe", date="2024-01-04"),
            session("reordered", "anchor astrolabe copper"),
            session("within-word", "anchor supercopper astrolabe"),
            session("cjk-substring", "anchor 代号是北极星。"),
            session("cjk-token", "anchor 北极星"),
            session("cjk-new", "anchor 代号是北极星。", date="2024-01-04"),
            session("unknown-cutoff", "anchor silver lantern", date="2024-01-04"),
            session("linked-replay", "anchor red compass"),
            session("barrier", "anchor unavailable text", date="2024-01-04"),
        ]
        for source in rows:
            m.capture_source_session(source)
        with m.store.conn:
            m.store.conn.executemany(
                "INSERT INTO forget_tombstones (fact_key,value,forgotten_date) VALUES (?,?,?)",
                [("phrase-old", "copper astrolabe", "2024-01-02"),
                 ("phrase-new", "Ｃｏｐｐｅｒ，Ａｓｔｒｏｌａｂｅ", "2024-01-03"),
                 ("cjk", "北极星", "2024-01-03"),
                 ("unknown", "silver lantern", "invalid"),
                 ("linked", "red compass", "2024-01-02"),
                 *((f"noise-{i}", f"obsolete marker {i}", "2024-01-04") for i in range(80))],
            )
            m.store.conn.execute("INSERT INTO source_forget_barriers VALUES (?,?,?,?)",
                                 ("request", "missing-card", "linked", message_id(rows[-1], 0)))
        original_tokens = sources.fact_tokens
        normalized = []

        def tokens(text):
            normalized.append(text)
            return original_tokens(text)

        monkeypatch.setattr(sources, "fact_tokens", tokens)
        statements = []
        m.store.conn.set_trace_callback(statements.append)
        try:
            hits, _ = retrieve_excerpts(m.sources, "anchor", set(), "2024-01-04")
        finally:
            m.store.conn.set_trace_callback(None)
        assert {hit.session_id for hit in hits} == {"after-cutoff", "reordered", "within-word", "cjk-new"}
        assert sum("FROM forget_tombstones" in sql for sql in statements) == 2
        assert normalized.count("obsolete marker 0") == 2

        # Context reads match whole words only and honor the explicit barrier
        # instead of applying its tombstone to other messages.
        assert m.sources._revision_spans("cjk-substring")[0].text == "anchor 代号是北极星。"
        assert not m.sources._revision_spans("cjk-token")
        assert m.sources._revision_spans("linked-replay")[0].text == "anchor red compass"
        assert not m.sources._revision_spans("barrier")


def test_strict_storage_rejects_capture_and_query_overrides():
    with pytest.raises(ValueError, match="archive"):
        InteractiveMemory(derived_only=True, source_excerpts=True)
    with InteractiveMemory(derived_only=True) as m:
        for op in [lambda: m.capture_source_session(session("x", "archive needle")),
                   lambda: m.search("needle", use_source_excerpts=True),
                   lambda: m.answer("needle", use_source_excerpts=True)]:
            with pytest.raises(ValueError, match="archive"):
                op()
        assert m.store.conn.execute("SELECT count(*) FROM source_messages").fetchone()[0] == 0


def test_source_too_large_for_remaining_budget_skips_generation_without_truncating_quote():
    with InteractiveMemory(source_excerpts=True, evidence_tokens=64) as m:
        m.capture_source_session(session("s", "brass compass and parcels " * 24))
        result = m.answer("compass")
        assert result["meta"]["source_excerpt_retrieval"]["lexical_hits"] > 0
        assert not result["generated"] and not result["evidence"]


class Embeddings:
    name = "controlled-vectors"

    def __init__(self, fail=""):
        self.documents, self.questions, self.fail = [], [], fail

    def embed(self, texts):
        self.documents.extend(texts)
        if self.fail == "documents":
            raise ConnectionError()
        return [[1, 0] if "canine" in t else [0, 1] for t in texts]

    def query_embed(self, texts):
        self.questions.extend(texts)
        if self.fail == "query":
            raise ConnectionError()
        return [[1, 0] for _ in texts]


@pytest.mark.parametrize("tier", ["qwen4b", "qwen8b", "zhipu"])
def test_dense_only_synonym_hits_use_configured_model_and_visible_documents(monkeypatch, tier):
    backend = Embeddings()
    monkeypatch.setattr("systems.interactive.resolve_embedder", lambda choice: backend)
    with InteractiveMemory(embed=EmbedChoice(tier), source_excerpts=True) as m:
        m.capture_source_session(session("now", "My canine is Bingo.", "I planted flowers."))
        m.capture_source_session(session("later", "My canine likes bikes.", date="2099-08-10"))
        result = m.answer("What is the puppy called?")
        trace = result["meta"]["source_excerpt_retrieval"]
        assert trace["mode"] == "hybrid" and trace["lexical_hits"] == 0 and trace["dense_hits"] == 1
        assert result["evidence"][0]["content"] == "My canine is Bingo."
        assert result["citations"] == [1] and backend.questions == ["What is the puppy called?"]
        assert backend.documents == ["My canine is Bingo.", "I planted flowers."]
        assert m.search("puppy")[0]["retrieval_mode"] == "hybrid"


@pytest.mark.parametrize("fail", ["documents", "query"])
def test_bm25_fallback_is_distinct_from_successful_dense_read(monkeypatch, fail):
    monkeypatch.setattr("systems.interactive.resolve_embedder", lambda choice: Embeddings(fail))
    with InteractiveMemory(source_excerpts=True, embed=EmbedChoice("qwen4b")) as m:
        m.capture_source_session(session("s", "I repaired an astrolabe."))
        result = m.answer("astrolabe")
        trace = result["meta"]["source_excerpt_retrieval"]
        assert trace["mode"] == "bm25_fallback" and trace["dense_error"] == "ConnectionError"
        quote = result["evidence"][0]["content"]
        assert "astrolabe" in quote and quote in "I repaired an astrolabe."
        assert not m.answer("quasar")["evidence"]


def test_archive_replacement_during_embedding_cannot_return_stale_plaintext(monkeypatch):
    backend = Embeddings()
    monkeypatch.setattr("systems.interactive.resolve_embedder", lambda choice: backend)
    with InteractiveMemory(source_excerpts=True, embed=EmbedChoice("qwen4b")) as m:
        m.capture_source_session(session("x", "The canine has a silver badge."))
        original = backend.query_embed
        def replace_before_ranking(queries):
            m.capture_source_session(session("x", "I bought flowers."))
            return original(queries)
        monkeypatch.setattr(backend, "query_embed", replace_before_ranking)
        assert not m.answer("canine badge")["evidence"]


def test_archive_reloads_tombstones_after_ranking_on_another_connection(monkeypatch, tmp_path):
    backend = Embeddings()
    monkeypatch.setattr("systems.interactive.resolve_embedder", lambda choice: backend)
    path = tmp_path / "archive.sqlite3"
    with InteractiveMemory(store_path=path, source_excerpts=True, embed=EmbedChoice("qwen4b")) as m, \
            MemoryStore(path) as writer:
        m.capture_source_session(session("archive", "The canine has a silver lantern."))
        original = backend.query_embed

        def forget_before_ranking(queries):
            writer.write_txn(lambda: writer.conn.execute(
                "INSERT OR IGNORE INTO forget_tombstones (fact_key,value,forgotten_date) VALUES (?,?,?)",
                ("external", "silver lantern", "2024-01-01")))
            return original(queries)

        monkeypatch.setattr(backend, "query_embed", forget_before_ranking)
        result = m.answer("canine silver lantern")
        assert result["meta"]["source_excerpt_retrieval"]["dense_hits"] > 0
        assert not result["evidence"]
