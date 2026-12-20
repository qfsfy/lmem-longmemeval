"""A writing hint comes from typed fields and live provenance, never an excerpt."""
import json
import sqlite3
from dataclasses import replace
from types import SimpleNamespace

import pytest

from lmem.llm.client import Completion, MockBackend
from lmem.memory.fact_context import recent_facts
from lmem.memory.forget import ForgetService, ScopeItem, approval_hash
from lmem.memory.input_pipeline import build_episodes, estimate_tokens
from lmem.memory.schema import MemoryCard, Session, Turn
from lmem.memory.sources import SourceRepository
from lmem.memory.store import MemoryStore
from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice


DAY = "2026-03-10"
NEXT = Session("next", DAY, [Turn("user", "How long was that?")], conversation_id="thread")


@pytest.fixture
def db():
    with MemoryStore(":memory:") as store:
        yield store


def _capture(repository, sid, day=DAY, chat="thread", role="user", text="Source body sentinel"):
    session = Session(sid, day, [Turn(role, text)], conversation_id=chat)
    episodes = build_episodes(session)
    repository.capture(session, episodes)
    repository.finalize_retention(session)
    span = episodes[0].spans[0]
    return dict(source_id=span.source_id, session_id=sid, start=0, end=span.end)


def _add(repo, name, value, *, day=DAY, chat="thread", speaker="user", supports=(), **attrs):
    ref = _capture(repo, name, day, chat, speaker)
    card = MemoryCard(kind="atom", content="Display text sentinel", predicate="rental",
                      value=value, session_id=name, id=name + "-card", observed_at=day, valid_from=day)
    assert repo.store.add_card(replace(card, **attrs)) == "inserted"
    repo.record_evidence(card.id, [ref, *supports])
    return ref


def _values(store, session=NEXT):
    return [json.loads(line)["value"] for _, line in recent_facts(store, session)]


@pytest.mark.parametrize("minutes,derived", [(0, False), (None, False), (0, True)])
def test_derived_hints_are_read_only_and_disjoint_from_raw_text(db, minutes, derived):
    repo = SourceRepository(db, derived_only=derived)
    repo.configure_retention(minutes)
    _add(repo, "one", "货车 | 时长=4天", subject="小白", scope="project:work",
         assertion_type="conditional", condition="能停车", event_time="2026-02", time_precision="month")
    _add(repo, "two", "Cargo bike", speaker="assistant", subject="assistant",
         assertion_type="assistant_statement")
    if minutes == 0:
        assert not db.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()

    def deny_text(action, table, column, *_):
        if action == sqlite3.SQLITE_READ and column in {"content", "quote", "reason"}:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    before = db.conn.total_changes
    db.conn.set_authorizer(deny_text)
    try:
        result = recent_facts(db, NEXT)
    finally:
        db.conn.set_authorizer(None)
    assert db.conn.total_changes == before
    assert [cid for cid, _ in result] == ["one-card", "two-card"]
    assert [json.loads(line) for _, line in result] == [
        dict(day=DAY, speaker="user", subject="小白", predicate="rental", value="货车 | 时长=4天",
             assertion="conditional", scope="project:work", condition="能停车", time="2026-02",
             precision="month"),
        dict(day=DAY, speaker="assistant", subject="assistant", predicate="rental", value="Cargo bike",
             assertion="assistant_statement"),
    ]


def test_never_mix_threads_or_leak_later_captures_back_to_a_retry(db):
    repo = SourceRepository(db)
    _add(repo, "prior", "bike")
    _add(repo, "else", "other", chat="other conversation")
    _add(repo, "late", "later", day="2026-03-11")
    _add(repo, "next", "self")
    _add(repo, "after", "same-day later")
    _add(repo, "backdated", "late import", day="2026-03-08")
    assert _values(db) == ["bike"]
    _capture(repo, "next", text="replacement revision")
    assert _values(db) == ["bike"]
    for invalid in (replace(NEXT, conversation_id=""), replace(NEXT, conversation_id=" "),
                    replace(NEXT, conversation_id="unrelated"), replace(NEXT, date="invalid")):
        assert recent_facts(db, invalid) == []


@pytest.mark.parametrize("attrs", [
    dict(valid_to=DAY), dict(valid_to="2026-03-15"), dict(valid_from="2026-03-11"),
    dict(corrected_by="correction"), dict(superseded_by="replacement"),
    dict(observed_at="2026-03-11"), dict(event_time="2026-04"), dict(event_time="2026-03-11"),
    dict(event_time="2027"), dict(assertion_type="unresolved"), dict(kind="source_excerpt"),
    dict(predicate=""), dict(subject=""),
])
def test_visibility_and_structured_fields(db, attrs):
    _add(SourceRepository(db), "s", "private", **attrs)
    assert recent_facts(db, NEXT) == []


@pytest.mark.parametrize("kind", ["plan", "conditional"])
def test_previously_known_future_event_keeps_its_modality_and_date(db, kind):
    repo = SourceRepository(db)
    _add(repo, "known", "visit | start=15:00", assertion_type=kind, event_time="2026-04-03")
    _add(repo, "unknown", "new appointment", day="2026-03-11",
         assertion_type=kind, event_time="2026-04-05")
    (cid, line), = recent_facts(db, NEXT)
    hint = json.loads(line)
    assert cid == "known-card" and hint["day"] == DAY
    assert hint["assertion"] == kind and hint["time"] == "2026-04-03"


def test_current_revision_and_all_supporting_links_are_required(db):
    repo = SourceRepository(db)
    earlier = _add(repo, "s1", "bike")
    _add(repo, "s2", "bike 3d", supports=[earlier])
    assert _values(db) == ["bike", "bike 3d"]
    _capture(repo, "s1", text="changed my mind")
    assert recent_facts(db, NEXT) == []
    wrong = _capture(repo, "s3", chat="unrelated")
    _add(repo, "s4", "truck 8h", supports=[wrong])
    assert recent_facts(db, NEXT) == []


def test_forget_blocks_supporting_offsets_and_duplicates_then_restores(db):
    repo = SourceRepository(db)
    earlier = _add(repo, "s1", "bike")
    _add(repo, "s2", "bike 3d", supports=[earlier])
    _add(repo, "s3", "bike")
    db.apply_forget("request", ["s1-card"], [], DAY)
    assert recent_facts(db, NEXT) == []
    db.restore_forget_cards("request")
    assert _values(db) == ["bike 3d", "bike"]
    repo.purge_session("s1", preview=False)
    assert recent_facts(db, NEXT) == []


def test_prioritize_recent_without_splitting_or_repeating_records(db):
    repo = SourceRepository(db)
    for i, value in enumerate(("old", "new", "new", "very long" * 500)):
        _add(repo, str(i), value)
    full = recent_facts(db, NEXT)
    assert [cid for cid, _ in full] == ["0-card", "2-card"]
    budget = estimate_tokens(full[-1][1] + "\n")
    assert recent_facts(db, NEXT, max_tokens=budget) == [full[-1]]
    assert recent_facts(db, NEXT, max_tokens=2) == []
    assert recent_facts(db, NEXT, max_tokens=0) == []


def test_latest_user_entity_survives_many_assistant_suggestions(db):
    repo = SourceRepository(db)
    _add(repo, "prior", "canoe")
    _add(repo, "current", "trailer")
    user = recent_facts(db, NEXT)[-1]
    for i in range(33):
        _add(repo, "suggestion" + str(i), str(i), speaker="assistant", subject="assistant",
             assertion_type="assistant_statement")
    assert recent_facts(db, NEXT, max_tokens=estimate_tokens(user[1] + "\n")) == [user]
    assert _values(db)[0] == "trailer"
    assert _values(db)[-1] == "32"


def test_repeated_fact_with_new_evidence_is_only_reusable_after_the_repetition(db):
    repo = SourceRepository(db)
    _add(repo, "original", "trailer")
    _capture(repo, "next")
    repeated = _capture(repo, "duplicate")
    repo.record_evidence("original-card", [repeated])
    assert recent_facts(db, NEXT) == []
    assert _values(db, replace(NEXT, session_id="newest")) == ["trailer"]


class _TwoWrites(MockBackend):
    def __init__(self):
        self.requests = []
        self.before_reply = None
        self.handles = ["T0", "F0"]
        self.supporting_quotes = []
        self.anchor = "four days"
        self.kind = "event"

    def complete(self, *, task, schema, user, **kwargs):
        assert task == "extract"
        self.requests.append(user)
        if len(self.requests) == 1:
            atom = dict(predicate="rental", object="Atlas trailer", quote="Atlas trailer", source_ids=["T0"])
        else:
            if self.before_reply:
                self.before_reply()
            atom = dict(predicate="rental_length", object="Atlas trailer | duration=4 days",
                        quote=self.anchor, source_ids=self.handles, supporting_quotes=self.supporting_quotes)
        result = schema(atoms=[dict(atom, kind=self.kind, importance=0.8, date="")])
        return Completion(text=result.model_dump_json(), data=result)


def _memory(backend, **options):
    return InteractiveMemory(LLMChoice("mock"), EmbedChoice("none"), ":memory:",
                             backend=backend, source_retention_minutes=0, **options)


FIRST = "For the move, my rental was an Atlas trailer."
FOLLOWUP = "It was mine for four days."


@pytest.mark.parametrize("derived", [False, True])
def test_two_writes_resolve_entity_after_erasure_and_purge_its_dependents(derived):
    backend = _TwoWrites()
    with _memory(backend, derived_only=derived) as memory:
        memory.ingest_text(FIRST, DAY, conversation_id="chat")
        original, = memory.store.all_cards()
        assert not memory.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()
        memory.ingest_text(FOLLOWUP, DAY, conversation_id="chat")
        assert len(backend.requests) == 2
        assert FIRST not in backend.requests[1] and "Atlas trailer" in backend.requests[1]
        assert original.id not in backend.requests[1]
        dependent, = [c for c in memory.store.all_cards() if c.predicate == "rental_length"]
        refs = memory.sources.reference_locations(dependent.id)
        assert {r["session_id"] for r in refs} == {original.session_id, dependent.session_id}
        assert not memory.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()
        memory.sources.purge_session(original.session_id, preview=False)
        assert not memory.store.all_cards()
        assert not memory.store.conn.execute("SELECT 1 FROM fact_dependencies").fetchone()


def test_revalidate_antecedent_when_a_forget_happens_during_extraction():
    backend = _TwoWrites()
    with _memory(backend) as memory:
        memory.ingest_text(FIRST, DAY, conversation_id="chat")
        original, = memory.store.all_cards()
        backend.before_reply = lambda: memory.store.apply_forget("request", [original.id], [], DAY)
        out = memory.ingest_text(FOLLOWUP, DAY, conversation_id="chat")
        assert out["atoms_withdrawn"] == 1
        assert not memory.store.active_at(DAY)


@pytest.mark.parametrize("change", ["unchanged", "forget", "purge", "replace", "expire"])
def test_revalidate_live_support_before_publishing_a_followup(change):
    backend = _TwoWrites()
    with InteractiveMemory(LLMChoice("mock"), EmbedChoice("none"), ":memory:", backend=backend) as memory:
        memory.ingest_text(FIRST, DAY, conversation_id="thread")
        original, = memory.store.all_cards()
        span, = memory.sources.context_for(NEXT)
        backend.handles = ["T0"]
        backend.supporting_quotes = [dict(source_id=span.source_id, quote="Atlas trailer")]

        def during_extraction():
            if change == "forget":
                memory.store.apply_forget("request", [original.id], [], DAY)
            elif change == "purge":
                memory.sources.purge_session(original.session_id, preview=False)
            elif change == "replace":
                memory.capture_source_session(Session(original.session_id, DAY, [Turn("user", "Amended.")], "thread"))
            elif change == "expire":
                memory.store.write_txn(lambda: memory.store.conn.execute(
                    "UPDATE archive.source_retention SET expires_at=0 WHERE item_id=?", (span.message_id,)))

        backend.before_reply = during_extraction
        out = memory.ingest_text(FOLLOWUP, DAY, conversation_id="thread")
        assert FIRST in backend.requests[1]
        children = [c for c in memory.store.all_cards() if c.predicate == "rental_length"]
        if change == "unchanged":
            child, = children
            refs = memory.sources.reference_locations(child.id)
            assert {r["session_id"] for r in refs} == {original.session_id, child.session_id}
            assert not memory.store.fact_dependents([original.id])
        else:
            assert out["atoms_withdrawn"] == 1
            assert not children


def test_explicit_lookup_can_still_cite_a_visible_prior_revision(db):
    repo = SourceRepository(db)
    ref = _add(repo, "s", "trailer")
    _capture(repo, "s", text="Replacement failed to extract.")
    span, = repo.lookup("", NEXT, card_ids=["s-card"])
    session = replace(NEXT, context_spans=[span])
    quote = dict(ref, turn_index=0, role="user", quote=span.text)
    assert repo.supports_available(session, [quote])
    db.apply_forget("request", ["s-card"], [], DAY)
    assert not repo.supports_available(session, [quote])


@pytest.mark.parametrize("chat,handles,anchor", [
    ("chat", ["F0"], "four days"),
    ("chat", ["T0", "F99"], "four days"),
    ("chat", ["T0", "F0"], "Atlas trailer"),
    ("other", ["T0", "F0"], "four days"),
])
def test_hint_is_not_an_independent_source(chat, handles, anchor):
    backend = _TwoWrites()
    with _memory(backend) as memory:
        memory.ingest_text(FIRST, DAY, conversation_id="chat")
        backend.handles = handles
        backend.anchor = anchor
        memory.ingest_text(FOLLOWUP, DAY, conversation_id=chat)
        assert ("Atlas trailer" in backend.requests[1]) == (chat == "chat")
        assert all(card.predicate != "rental_length" for card in memory.store.all_cards())


@pytest.mark.parametrize("forget_parent", [True, False])
def test_forgetting_an_explicit_dependency_only_propagates_forward(forget_parent):
    with _memory(_TwoWrites()) as memory:
        db = memory.store
        memory.ingest_text(FIRST, DAY, conversation_id="thread")
        original, = db.all_cards()
        memory.ingest_text(FOLLOWUP, DAY, conversation_id="thread")
        child, = [c for c in db.all_cards() if c.id != original.id]
        assert db.conn.execute("SELECT child_id,parent_id FROM fact_dependencies").fetchall() == [
            (child.id, original.id)]
        applied = db.apply_forget("req", [original.id if forget_parent else child.id], [], DAY)
        if forget_parent:
            assert applied["dependent_ids"] == [child.id]
            assert not db.candidate_cards("CURRENT")
            assert not db.temporal_cards(DAY, DAY)
            assert not recent_facts(db, NEXT)
            assert db.add_card(replace(child, id="replay")) == "skipped_tombstone"
        else:
            assert applied["forgotten"] == [child.id]
            assert [c.id for c in db.candidate_cards("CURRENT")] == [original.id]
            assert _values(db) == ["Atlas trailer"]
        assert set(db.restore_forget_cards("req")) == set(applied["forgotten"])
        records = [(cid, json.loads(line)) for cid, line in recent_facts(db, NEXT)]
        assert [cid for cid, _ in records] == [original.id, child.id]
        parent, restored = (record for _, record in records)
        assert parent["value"] == original.value
        assert restored["fields"] == ["duration=4 days"]
        assert " | ".join([restored["value"], *restored["fields"]]) == child.value


def test_two_forgotten_parents_both_have_to_be_restored(db):
    repo = SourceRepository(db)
    left = _add(repo, "left", "trailer")
    right = _add(repo, "right", "bob")
    _add(repo, "child", "bob rents trailer", supports=[left, right])
    db.record_fact_dependencies("child-card", ["left-card", "right-card"])
    db.apply_forget("first", ["left-card"], [], DAY)
    assert _values(db) == ["bob"]
    assert not repo.context_for(replace(NEXT, conversation_id="other"))
    assert {s.session_id for s in repo.context_for(NEXT)} == {"right"}
    db.apply_forget("second", ["right-card"], [], DAY)
    assert db.restore_forget_cards("first") == ["left-card"]
    assert _values(db) == ["trailer"]
    assert db.get("child-card").forget_request_id == "second"
    assert db.add_card(replace(db.get("child-card"), id="replay")) == "skipped_tombstone"
    assert set(db.restore_forget_cards("second")) == {"child-card", "right-card"}
    assert _values(db) == ["trailer", "bob", "bob rents trailer"]
    assert not db.conn.execute("SELECT 1 FROM source_forget_barriers").fetchone()
    assert not db.conn.execute("SELECT 1 FROM forget_tombstones").fetchone()


def test_shared_source_is_not_a_dependency_and_explicit_support_is_still_protected(db):
    repo = SourceRepository(db)
    source = _add(repo, "a", "bike")
    _add(repo, "b", "bike 4 days", supports=[source])
    assert db.apply_forget("child", ["b-card"], [], DAY)["forgotten"] == ["b-card"]
    assert not repo.context_for(NEXT)  # regular literal support, not an inherited offset
    db.restore_forget_cards("child")
    assert db.apply_forget("parent", ["a-card"], [], DAY)["forgotten"] == ["a-card"]
    assert [c.id for c in db.candidate_cards("CURRENT")] == ["b-card"]


def test_transitive_link_survives_intermediate_eviction_and_resets(db):
    repo = SourceRepository(db)
    for i in ("a", "b", "c", "unrelated"):
        _add(repo, i, i)
    db.record_fact_dependencies("b-card", ["a-card"])
    db.record_fact_dependencies("c-card", ["b-card", "c-card", "unknown"])
    db.record_fact_dependencies("a-card", ["b-card"])
    db.write_txn(lambda: db.conn.execute("DELETE FROM cards WHERE id='b-card'"))
    assert db.conn.execute("SELECT * FROM fact_dependencies").fetchall() == [("c-card", "a-card")]
    assert db.apply_forget("all", ["a-card"], [], DAY)["dependent_ids"] == ["c-card"]
    assert _values(db) == ["unrelated"]
    db.reset()
    assert not db.conn.execute("SELECT 1 FROM fact_dependencies").fetchone()


def test_dedup_does_not_attach_an_antecedent_to_an_independent_fact():
    backend = _TwoWrites()
    backend.kind = "other"  # Undated separate events are deliberately kept apart.
    with _memory(backend) as memory:
        db = memory.store
        db.add_card(MemoryCard("atom", "independent", id="before", session_id="independent",
                               predicate="rental_length", value="Atlas trailer | duration=4 days",
                               observed_at=DAY, valid_from=DAY))
        memory.ingest_text(FIRST, DAY, conversation_id="thread")
        original, = [c for c in db.all_cards() if c.id != "before"]
        assert memory.ingest_text(FOLLOWUP, DAY, conversation_id="thread")["atoms_deduped"] == 1
        assert not db.conn.execute("SELECT 1 FROM fact_dependencies WHERE child_id='before'").fetchone()
        memory.sources.purge_session(original.session_id, preview=False)
        assert db.get("before") is not None


def _service(db, *selected):
    repo = SourceRepository(db)
    _add(repo, "a", "alpha")
    _add(repo, "b", "bravo")
    _add(repo, "child", "charlie")
    db.record_fact_dependencies("child-card", ["a-card"])
    service = ForgetService(db)
    service._scope = lambda request, _: (
        [ScopeItem(id=cid, evidence_span=request) for cid in selected], 1.0, "", "")
    return service


def test_forget_plan_discloses_extra_cards_and_never_auto_expands(db):
    service = _service(db, "a-card")
    plan = service.plan_forget("forget alpha", dry_run=False)
    assert plan["status"] == "needs_confirmation"
    assert plan["dependent_ids"] == ["child-card"]
    assert plan["dependents"] == [dict(id="child-card", parent_ids=["a-card"], status="active")]
    assert len(db.candidate_cards("CURRENT")) == 3
    assert service.confirm_forget(plan["token"], ["child-card"])["status"] == "rejected"
    result = service.confirm_forget(plan["token"], ["a-card"], plan["approval_hash"])
    assert result["status"] == "executed" and result["dependent_ids"] == ["child-card"]
    assert result["count"] == 2
    assert _values(db) == ["bravo"]


def test_subset_approval_binds_only_the_selected_parent_and_its_dependents(db):
    service = _service(db, "a-card", "b-card")
    plan = service.plan_forget("forget alpha and bravo")
    ids = ["b-card"]
    assert service.confirm_forget(plan["token"], ids, plan["approval_hash"])["status"] == "rejected"
    result = service.confirm_forget(plan["token"], ids, approval_hash(plan["plan_hash"], ids))
    assert result["forgotten"] == ids
    assert _values(db) == ["alpha", "charlie"]


def test_cannot_exclude_a_directly_selected_child_and_still_apply_its_parent(db):
    service = _service(db, "a-card", "child-card")
    plan = service.plan_forget("forget alpha and charlie")
    reject = service.confirm_forget(plan["token"], ["a-card"])
    assert reject["reason_code"] == "dependent_not_approved"
    assert service.confirm_forget(plan["token"], ["child-card"])["forgotten"] == ["child-card"]
    assert _values(db) == ["alpha", "bravo"]


def test_new_dependent_between_preview_and_confirmation_requires_fresh_preview(db):
    service = _service(db, "a-card")
    plan = service.plan_forget("forget alpha")
    _add(SourceRepository(db), "extra", "extra")
    db.record_fact_dependencies("extra-card", ["a-card"])
    result = service.confirm_forget(plan["token"])
    assert result == {"status": "rejected", "reason_code": "dependencies_changed"}
    assert len(db.candidate_cards("CURRENT")) == 4
    assert not db.conn.execute("SELECT 1 FROM forget_tombstones").fetchone()


def test_preview_limit_counts_dependents(db):
    service = _service(db, "a-card")
    service.max_plan_targets = 1
    assert service.plan_forget("forget alpha")["reason_code"] == "too_many_targets"


def test_desktop_displays_derived_facts_without_echoing_the_request(db):
    from lmem.desktop import State

    service = _service(db, "a-card")
    memory = SimpleNamespace(store=db, forget=service.plan_forget)
    state = SimpleNamespace(lock=db._lock, _started_memory=lambda: memory)
    out = State.forget_preview(state, "forget alpha")
    assert "request" not in out and "evidence_span" not in out["selected"][0]
    assert out["dependents"][0]["content"]
    assert "Source body sentinel" not in json.dumps(out)
