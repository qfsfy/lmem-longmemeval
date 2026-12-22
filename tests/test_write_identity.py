import pytest

from lmem.memory.schema import Session, Turn, same_fact
from lmem.memory.store import MemoryStore
from systems.write import AtomStore, _merge_unique_sentences, ingest_rules


@pytest.mark.parametrize(("predicate", "first", "second"), [
    ("job", "engineer", "software engineer"),
    ("job", "lead design", "design lead"),
    ("lives_in", "York", "New York"),
    ("lives_in", "Springfield, Illinois", "Springfield, Massachusetts"),
    ("birthday", "June 6", "June 6 1990"),
])
def test_related_values_are_independent(predicate, first, second):
    assert not same_fact(predicate, first, predicate, second)
    assert not same_fact(predicate, second, predicate, first)


def test_known_aliases_are_symmetric_but_country_alone_is_not_a_city():
    assert same_fact("located_in", "Beijing, China", "lives_in", "BEIJING.")
    assert same_fact("lives_in", "beijing", "resides_in", "Beijing, China")
    assert not same_fact("located_in", "China", "lives_in", "Beijing, China")
    assert same_fact("works_as", "Software Engineer.", "job", "software engineer")


def test_rule_merge_keeps_subject_object_order_and_is_idempotent():
    original = "I live in York. My cat follows my dog."
    new = "I live in York. My dog follows my cat."
    result = _merge_unique_sentences(original, new)
    assert result == original + " My dog follows my cat."
    assert _merge_unique_sentences(result, new) == result


def test_rule_replay_and_distinct_move_share_atom_identity():
    with MemoryStore(":memory:") as store:
        old = Session("old", "2026-01-01", [Turn("user", "I live in York.")])
        moved = Session("new", "2026-01-02", [Turn("user", "I live in New York.")])
        assert ingest_rules(store, old)["cards_added"] == 1
        assert ingest_rules(store, old)["cards_added"] == 0
        assert ingest_rules(store, moved)["superseded"] == 1
        assert {c.value.strip(".") for c in store.candidate_cards("CURRENT")} == {"New York"}
        assert {c.value.strip(".") for c in store.candidate_cards("AS_OF", old.date)} == {"York"}


def test_offline_qualified_residences_are_not_truncated_to_the_same_value():
    from lmem.memory.updates import residence_in
    from systems.write import extract_cards_rules
    for value in ("Springfield, Illinois", "Springfield, Massachusetts", "Beijing, China"):
        text = f"I live in {value}. My cat follows my dog."
        session = Session("s", "2026-01-01", [Turn("user", text)])
        assert extract_cards_rules(session)[0].value == value
        assert residence_in(text)[0].value == value
    assert residence_in("I live in York, not New York.")[0].value == "York"


@pytest.mark.parametrize(("old", "new"), [
    ("Virginia", "West Virginia"), ("York", "New York"),
    ("Springfield, Illinois", "Springfield, Massachusetts"),
])
def test_mock_ingest_extracts_complete_residence_and_preserves_history(old, new):
    from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice

    with InteractiveMemory(LLMChoice("mock"), EmbedChoice("none"), ":memory:") as memory:
        first = Session("first", "2026-01-01", [Turn("user", f"I live in {old}.")])
        moved = Session("move", "2026-01-02", [Turn("user", f"I moved to {new}. I now live in {new}.")])
        for session in (first, moved):
            result = memory.ingest_session(session)
            assert result["atoms_extracted"] >= 1
            assert result["atoms_added"] == 1
        assert {c.value for c in memory.store.candidate_cards("CURRENT") if c.predicate == "lives_in"} == {new}
        assert {c.value for c in memory.store.candidate_cards("AS_OF", first.date) if c.predicate == "lives_in"} == {old}


@pytest.mark.parametrize("dated_move", [
    "I moved to Denver in 2099-05-01.", "On 2099-05-01, I moved to Denver.",
])
def test_mock_applies_move_to_atoms_and_rule_cards_on_its_stated_date(dated_move):
    from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice

    with InteractiveMemory(LLMChoice("mock"), EmbedChoice("none"), ":memory:") as memory:
        memory.ingest_session(Session("home", "2024-01-01", [
            Turn("user", "I live in Austin."), Turn("user", dated_move)]))
        for day, expected in [("2024-01-01", "Austin"), ("2099-04-30", "Austin"), ("2099-05-01", "Denver")]:
            cards = [c for c in memory.store.candidate_cards("AS_OF", day) if c.predicate == "lives_in"]
            assert {c.value for c in cards} == {expected}
            assert all(c.observed_at == "2024-01-01" for c in cards)


def test_mock_residence_date_does_not_borrow_another_events_date():
    from lmem.memory.updates import residence_in

    assert residence_in("I moved to Springfield, Illinois on 2024-05-01.")[0].effective_on == "2024-05-01"
    for text in ("I moved to Denver and adopted a cat on 2024-05-01.",
                 "I adopted a cat on 2024-05-01, I moved to Denver.",
                 "I adopted a cat on 2024-05-01. I moved to Denver."):
        assert not residence_in(text)[0].effective_on


def test_mock_past_preference_cites_earlier_fact_while_both_remain_active():
    from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice

    with InteractiveMemory(LLMChoice("mock"), EmbedChoice("none"), ":memory:") as memory:
        for sid, day, utterance in [("earlier", "2024-01-10", "我喜欢蓝色。"),
                                    ("later", "2024-03-01", "我现在喜欢红色。")]:
            memory.ingest_session(Session(sid, day, [Turn("user", utterance)]))
        answer = memory.answer("我以前喜欢什么颜色？", as_of="2024-03-05")
        assert "蓝色" in answer["answer"] and "红色" not in answer["answer"]
        citations = answer["claim_citations"][0]["citations"]
        assert {e["valid_from"] for e in answer["evidence"] if e["cite"] in citations} == {"2024-01-10"}
        assert {c.value for c in memory.store.candidate_cards("CURRENT") if c.predicate == "likes"} == {"蓝色", "红色"}


def test_tombstone_blocks_alias_but_allows_a_distinct_qualified_job():
    def job(value):
        return {"predicate": "works_as", "object": value, "kind": "profile", "date": "",
                "quote": "I work as " + value, "importance": 0.8}
    with MemoryStore(":memory:") as store:
        atoms = AtomStore(store)
        session = Session("s", "2026-01-01")
        old = atoms.add_atom_with_status(job("engineer"), session)["card_id"]
        store.apply_forget("forget", [old], [], session.date)
        stats = atoms.apply_atoms_with_stats(session, [
            {**job("Engineer."), "predicate": "job"}, job("software engineer")])
        assert stats.atoms_skipped_tombstone == stats.atoms_added == 1


def test_report_accounts_for_pending_and_withdrawn_atom_proposals():
    def atom(value):
        return {"predicate": "lives_in", "object": value, "kind": "profile",
                "date": "", "quote": "I live in " + value + ".", "importance": 0.8}
    with MemoryStore(":memory:") as store:
        writer = AtomStore(store, guard_updates=True)
        writer.apply_atoms_with_stats(Session("s1", "2026-01-01", [Turn("user", "I live in York.")]),
                                      [atom("York")])
        session = Session("s2", "2026-01-02", [Turn("user", "I live in New York.")])
        stats = writer.apply_atoms_with_stats(session, [atom("York"), atom("New York"), atom("New York")])
        assert (stats.atoms_held_for_review, stats.atoms_withdrawn, stats.updates_pending) == (2, 1, 1)
        assert stats.atoms_added == stats.atoms_deduped == 0


def test_undated_events_are_replayable_but_separate_across_source_turns():
    event = {"predicate": "visited", "object": "York", "kind": "event", "date": "",
             "quote": "Visited York", "importance": 0.7, "turn_start": 0, "turn_end": 0}
    with MemoryStore(":memory:") as store:
        writer = AtomStore(store)
        first = Session("one", "2026-01-01")
        second = Session("two", "2026-01-03")
        assert writer.apply_atoms_with_stats(first, [event, event]).atoms_deduped == 1
        assert writer.apply_atoms_with_stats(second, [event]).atoms_added == 1
        assert len(store.all_cards()) == 2


def test_extraction_counts_distinguish_repeated_evidence_from_failed_grounding():
    from lmem.config import ModelConfig
    from lmem.llm.client import Completion
    from systems.write import AtomOut, extract_atoms_with_status
    line = "I like tea."
    good = {"predicate": "likes", "object": "tea", "kind": "preference",
            "date": "", "quote": line, "importance": 0.8}

    class Backend:
        def complete(self, **kwargs):
            result = AtomOut(atoms=[good, good, {**good, "quote": "Unsupported."}])
            return Completion(data=result, text="{}", finish_reason="stop")

    result = extract_atoms_with_status(Backend(), ModelConfig(), Session("s", "2026-01-01", [Turn("user", line)]))
    assert [result.detail[k] for k in ("raw_count", "kept_count", "repeated_candidates", "rejected_atoms")] == [3, 1, 1, 1]


def test_strict_pending_is_invalidated_only_on_a_new_source_revision():
    from lmem.memory.sources import SourceRepository
    with MemoryStore(":memory:") as store:
        repo = SourceRepository(store, derived_only=True)
        session = Session("s", "2026-01-01", [Turn("user", "She changed jobs.")], "chat")
        repo.capture(session, [])
        repo.defer(session, [{"quote": "She changed jobs.", "reason": "unknown subject"}])
        repo.capture(session, [])
        assert store.conn.execute("SELECT status FROM pending_inputs").fetchone() == ("pending",)
        repo.capture(Session("other", session.date, [], "chat", context=[session]), [])
        assert store.conn.execute("SELECT status FROM pending_inputs").fetchone() == ("pending",)
        amended = Session("s", session.date, [Turn("user", "It was a mistake.")], "chat")
        repo.capture(amended, [])
        quote, status = store.conn.execute("SELECT quote,status FROM pending_inputs").fetchone()
        assert status == "superseded" and "She changed jobs" not in quote
        assert not store.conn.execute("SELECT content FROM source_messages WHERE content <> ''").fetchall()


@pytest.mark.parametrize(("reason", "failed"), [("partial", True), ("extract_exception", True),
                                                ("deferred", False), ("valid_empty", False)])
def test_strict_ingest_describes_actual_recovery(monkeypatch, reason, failed):
    from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
    from systems.write import ExtractionResult

    def extract(*args, **kwargs):
        if reason == "extract_exception":
            raise RuntimeError("extract error")
        return ExtractionResult([], reason, {}, pending=[{"quote": "She", "reason": "unresolved"}]
                                if reason == "deferred" else [])

    with InteractiveMemory(LLMChoice("openai", model="local-test", api_key="k", base_url="http://127.0.0.1:9"),
                           EmbedChoice("none"), ":memory:", derived_only=True) as memory:
        monkeypatch.setattr(memory, "_extract_session", extract)
        monkeypatch.setattr(memory, "_fallback_cfg", lambda: None)
        result = memory.ingest_session(Session("s", "2026-01-01", [Turn("user", "She likes tea.")]))
        message = result["info"] + result["warning"]
        assert result["requires_resubmission"] is failed
        assert ("重新提交" in message) is failed
        assert "已保存原文" not in message and "原文已保存" not in message and "规则" not in message
        assert result["degraded_to"] != "rules"
        assert memory.store.conn.execute("SELECT COUNT(*) FROM source_retries").fetchone() == (0,)


def test_strict_backup_success_does_not_require_caller_replay(monkeypatch):
    from lmem.config import ModelConfig
    from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
    from systems.write import ExtractionResult
    results = iter((ExtractionResult([], "parse_failed", {}), ExtractionResult([], "valid_empty", {})))
    with InteractiveMemory(LLMChoice("openai", model="local-test", api_key="k", base_url="http://127.0.0.1:9"),
                           EmbedChoice("none"), ":memory:", derived_only=True) as memory:
        monkeypatch.setattr(memory, "_extract_session", lambda *a, **k: next(results))
        monkeypatch.setattr(memory, "_fallback_cfg", lambda: ModelConfig(name="local-backup"))
        monkeypatch.setattr(memory, "_fallback_backend", lambda cfg: object())
        result = memory.ingest_session(Session("s", "2026-01-01", [Turn("user", "It is raining.")]))
        assert result["degraded_to"] == "fallback" and "备用模型" in result["info"]
        assert not result["requires_resubmission"] and not result["warning"]


def test_legacy_tombstone_migration_retains_its_original_replay_boundary(tmp_path):
    import sqlite3
    from dataclasses import replace
    from lmem.memory.schema import MemoryCard, SINGLE_VALUED_PREDICATES, card_fact_key
    assert "job" in SINGLE_VALUED_PREDICATES
    path = tmp_path / "legacy.db"
    old = MemoryCard(kind="profile", content="I live in Paris.", predicate="lives_in",
                     value="Paris", valid_from="2025-01-01", observed_at="2025-01-01")
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE forget_tombstones(fact_key TEXT PRIMARY KEY, forgotten_date TEXT,"
                     "request_id TEXT, created_at TEXT, revive_attempts INTEGER DEFAULT 0, relearned_at TEXT,"
                     "predicate TEXT, value TEXT)")
        conn.execute("INSERT INTO forget_tombstones(fact_key,forgotten_date,request_id,predicate,value)"
                     " VALUES(?,?,?,?,?)", (card_fact_key(old, legacy=True), "2025-01-02", "old", "lives_in", "Paris"))
    with MemoryStore(path) as store:
        replay = replace(old, id="replay", predicate="located_in", value="Paris, France")
        assert store.add_card(replay) == "skipped_tombstone"
        assert store.add_card(replace(replay, observed_at="2025-01-03")) == "inserted"
        exact = replace(old, id="n", predicate="version", value="1.5")
        assert store.add_card(exact) == "inserted"
        store.apply_forget("new", [exact.id], [], "2025-01-02")
        assert store.add_card(replace(exact, id="other", value="15")) == "inserted"
        assert store.add_card(replace(exact, id="repeat", value="1.5")) == "skipped_tombstone"
        assert store.conn.execute("SELECT match_version FROM forget_tombstones ORDER BY match_version").fetchall() == [(1,), (2,)]


def test_strict_binding_rejects_legacy_orphaned_audit_data():
    from lmem.memory.sources import SourceRepository
    with MemoryStore(":memory:") as store:
        store.insert_forget_request_status("archived private request", "factual", "no_match", [], [], store_text=True)
        with pytest.raises(ValueError, match="已有记忆库"):
            SourceRepository(store, derived_only=True)


def test_forget_empty_selection_leaves_cards_unchanged():
    from lmem.memory.forget import ForgetService
    from lmem.memory.schema import MemoryCard

    with MemoryStore() as store:
        card = MemoryCard(kind="profile", content="I live in Paris.", predicate="lives_in",
                          value="Paris", observed_at="2025-01-01")
        store.add_card(card)
        service = ForgetService(store)
        plan = service.plan_forget("Forget that I live in Paris.")
        assert plan["status"] == "dry_run"
        assert service.confirm_forget(plan["token"], []) == {
            "status": "rejected", "reason_code": "empty_approved",
        }
        assert store.get(card.id).forget_request_id is None


def test_forget_failed_audit_leaves_plan_retryable(monkeypatch):
    from lmem.memory.forget import ForgetService
    from lmem.memory.schema import MemoryCard

    with MemoryStore() as store:
        card = MemoryCard(kind="profile", content="I live in Paris.", predicate="lives_in",
                          value="Paris", observed_at="2025-01-01")
        store.add_card(card)
        service = ForgetService(store)
        plan = service.plan_forget("Forget that I live in Paris.")

        def fail_audit(*args):
            raise RuntimeError("audit failed")

        with monkeypatch.context() as patch:
            patch.setattr(store, "mark_plan", fail_audit)
            with pytest.raises(RuntimeError, match="audit failed"):
                service.confirm_forget(plan["token"])
        assert store.get(card.id).forget_request_id is None
        assert store.forget_audit_rows()[0]["status"] == "planned"
        assert service.confirm_forget(plan["token"])["forgotten"] == [card.id]


def test_reset_invalidates_all_pending_forget_plans():
    from lmem.memory.forget import ForgetService
    from lmem.memory.schema import MemoryCard

    with MemoryStore() as store:
        card = MemoryCard(kind="profile", content="I live in Paris.", predicate="lives_in",
                          value="Paris", observed_at="2025-01-01")
        store.add_card(card)
        service = ForgetService(store)
        first = service.plan_forget("Forget that I live in Paris.")
        second = service.plan_forget("Forget that I live in Paris.")
        assert first["plan_hash"] != second["plan_hash"]
        store.reset()
        store.add_card(card)
        for plan in (first, second):
            assert service.confirm_forget(plan["token"])["status"] == "rejected"
        assert store.get(card.id).forget_request_id is None


def test_failed_card_write_rolls_back_relearn_audit():
    import sqlite3
    from dataclasses import replace
    from lmem.memory.schema import MemoryCard

    with MemoryStore() as store:
        card = MemoryCard(kind="profile", content="I live in Paris.", predicate="lives_in",
                          value="Paris", observed_at="2025-01-01")
        store.add_card(card)
        store.apply_forget("request", [card.id], [], "2025-02-01")
        store.conn.execute("CREATE TRIGGER fail_card BEFORE INSERT ON cards "
                           "BEGIN SELECT RAISE(ABORT, 'card write failed'); END")
        with pytest.raises(sqlite3.IntegrityError, match="card write failed"):
            store.add_card(replace(card, id="new", observed_at="2025-03-01"))
        assert store.conn.execute("SELECT relearned_at FROM forget_tombstones").fetchone() == (None,)
        assert store.get("new") is None


def test_strict_forget_and_pending_cannot_persist_the_original_request(monkeypatch):
    from lmem.memory.sources import SourceRepository
    from lmem.memory.schema import MemoryCard
    from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
    raw = "Private wording from a forget request"
    monkeypatch.setenv("LMEM_FORGET_AUDIT_REQUEST_TEXT", "1")
    with InteractiveMemory(LLMChoice("mock"), EmbedChoice("none"), ":memory:", derived_only=True) as memory:
        memory.forget(raw, dry_run=True)
        store = memory.store
        assert store.conn.execute("SELECT request_text FROM forget_requests").fetchone() == (None,)
        card = MemoryCard(kind="atom", content="likes: tea", predicate="likes", value="tea")
        store.add_card(card)
        store.apply_forget("r", [card.id], [(card.id, raw)], "2026-01-01")
        repo = SourceRepository(store, derived_only=True)
        s = Session("s", "2026-01-01", [Turn("user", raw)], "chat")
        repo.capture(s, [])
        repo.defer(s, [{"quote": raw, "reason": raw, "update_key": raw}])
        assert repo.pending_update_ids(Session("next", "2026-01-02", [], "chat"), raw)
        assert raw not in "\n".join(store.conn.iterdump())


@pytest.mark.parametrize("field", ["object", "subject", "predicate", "scope", "condition"])
def test_strict_copy_guard_is_shared_by_normal_write_and_replay(field):
    raw = "I repair antique bicycles every Sunday morning in the small workshop beside the library."
    event = {"predicate": "repair", "object": "bicycles", "subject": "user", "scope": "personal",
             "condition": "", "kind": "event", "date": "", "quote": raw, "importance": 0.8}
    with MemoryStore(":memory:") as store:
        writer = AtomStore(store, derived_only=True, guard_updates=True)
        s = Session("s", "2026-01-01", [Turn("user", raw)])
        copy = {**event, field:raw}
        assert writer.apply_atoms_with_stats(s, [copy]).atoms_skipped_source_copy == 1
        assert writer.add_atom_with_status(copy, s)["status"] == "skipped_source_copy"
        assert writer.apply_atoms_with_stats(s, [event]).atoms_added == 1
        assert raw not in "\n".join(store.conn.iterdump())


def test_strict_copy_guard_keeps_short_fact_answers_and_rejects_interior_passages():
    from lmem.memory.source_copy import SourceCopyGuard
    passage = " ".join(f"word{i}" for i in range(40))
    guard = SourceCopyGuard(Session("s", "2026-01-01", [Turn("user", "软件工程师"), Turn("user", passage),
                                                        Turn("user", "我住在北京。"), Turn("user", "I like tea.")]))
    assert not guard.matches({"object": "软件工程师"})
    assert guard.matches({"object": "我住在北京"})
    assert guard.matches({"object": "I like tea"})
    assert guard.matches({"object": " ".join(passage.split()[4:22])})


def test_public_ingest_accounts_for_copied_fields_with_one_guard_per_batch(monkeypatch):
    import systems.write as write
    from lmem.llm.client import Completion, MockBackend
    from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice

    message = "I repair antique bicycles every Sunday morning in the small workshop beside the library."
    good = {"predicate": "repairs", "object": "bicycles", "kind": "preference", "date": "",
            "quote": message, "importance": 0.8}

    class Backend(MockBackend):
        def complete(self, **kwargs):
            return Completion(data=write.AtomOut(atoms=[good, {**good, "object": message}]),
                              text="{}", finish_reason="stop")

    built = []
    original = write.SourceCopyGuard
    def counted(session):
        built.append(session.session_id)
        return original(session)
    monkeypatch.setattr(write, "SourceCopyGuard", counted)
    with InteractiveMemory(LLMChoice("mock"), EmbedChoice("none"), ":memory:", backend=Backend(),
                           derived_only=True) as memory:
        for expected_added in (1, 0):
            out = memory.ingest_text(message, "2026-01-01")
            assert out["atoms_extracted"] == out["atoms_accounted"] == 2
            assert out["atoms_skipped_source_copy"] == 1
            assert out["atoms_added"] == expected_added and out["atoms_deduped"] == 1 - expected_added
            assert out["requires_resubmission"]
        assert len(built) == 2 and built[0] == built[1]
        assert message not in "\n".join(memory.store.conn.iterdump())


@pytest.mark.parametrize(("keep", "persistent"), [(0, False), (30, False), (None, False), (0, True)])
def test_partial_feedback_does_not_promise_that_the_source_is_saved(keep, persistent, tmp_path, monkeypatch):
    from systems.interactive import InteractiveMemory, LLMChoice
    from systems.write import ExtractionResult

    choice = LLMChoice("openai", model="local-test", api_key="k", base_url="http://127.0.0.1:9")
    path = str(tmp_path / "partial.db") if persistent else ":memory:"
    with InteractiveMemory(choice, store_path=path, source_retention_minutes=keep,
                           source_recall=False, source_excerpts=False) as memory:
        monkeypatch.setattr(memory, "_extract_session",
                            lambda *a, **kw: ExtractionResult([], "partial", {"failed_episodes": 1}))
        monkeypatch.setattr(memory, "_fallback_cfg", lambda: None)
        result = memory.ingest_session(Session("s", "2028-04-06", [Turn("user", "今天带了雨衣。")]))
        assert result["extract_status"] == "partial"
        assert "部分" in result["warning"]
        assert "原文已保存" not in result["warning"] and "已保存原文" not in result["warning"]
        conn = memory.store.conn
        retained = conn.execute("SELECT COUNT(*) FROM source_messages WHERE content<>''").fetchone()[0]
        pending = conn.execute("SELECT COUNT(*) FROM source_retries").fetchone()[0]
        assert retained == int(keep != 0 or persistent)
        assert pending == int(persistent)
