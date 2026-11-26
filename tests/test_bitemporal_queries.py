"""Retrospective facts and the state of knowledge on an earlier date."""

import pytest

from lmem.memory.schema import MemoryCard, Session, Turn
from lmem.memory.store import MemoryStore
from systems.interactive import InteractiveMemory
from systems.retrieval import hybrid_retrieve
from systems.write import AtomStore


def report(writer, value, effective, reported, *, correct=()):
    session = Session(value, reported)
    atom = dict(predicate="lives_in", object=value, kind="profile", date=effective,
                importance=0.8, quote=f"I live in {value}.")
    outcome = writer.add_atom_with_status(atom, session, corrections=correct, indexed=True)
    for old in correct:
        assert writer.store.correct(old.id, outcome["card_id"])
    return writer.store.get(outcome["card_id"])


def homes(store, valid_at, known_at=None):
    result = hybrid_retrieve(store, None, "Where do I live now?", None,
                             valid_at=valid_at, known_at=known_at)
    return {c.value: c.valid_to for c in result.cards}


@pytest.mark.parametrize("quoted,effective", [
    ("I moved to York on 2026-10-05", "2026-10-05"),
    ("I moved to York on 2026-10-03", "2026-10-12"),
    ("I adopted a parrot on 2026-10-02", "2026-10-12"),
])
def test_reviewed_move_only_backdates_to_a_grounded_full_date(quoted, effective):
    from lmem.llm.client import BaseBackend, Completion
    from lmem.runtime import FallbackConfig
    from systems.interactive import LLMChoice

    old = "I live in Leeds."
    new = "I moved to York on 2026-10-05. I adopted a parrot on 2026-10-02."

    class Reports(BaseBackend):
        def complete(self, *, task, user, schema, **kwargs):
            if task == "extract":
                predicate, value, quote = (("adopted", "parrot", "I adopted a parrot") if new in user else
                                           ("lives_in", "Leeds", old))
                data = {"atoms": [dict(predicate=predicate, object=value, quote=quote,
                                       kind="profile", date="", importance=0.8)]}
            elif task == "adjudicate_update":
                data = {"decisions": [dict(field=1, turn=1, value_now="York", evidence="I moved to York",
                                           event="life_change", effective_quote=quoted)]}
            else:
                assert task == "read_update_timeline"
                return Completion(data=None)
            return Completion(data=schema.model_validate(data))

    with InteractiveMemory(llm=LLMChoice("openai", "fixture", "http://127.0.0.1:1/v1", "dummy"),
                           backend=Reports(), fallback=FallbackConfig(enabled=False)) as mem:
        mem.ingest_session(Session("old", "2026-10-01", [Turn("user", old)]))
        result = mem.ingest_session(Session("new", "2026-10-12", [Turn("user", new)]))
        assert result["superseded"] and not result["updates_pending"]
        assert {c.valid_from for c in mem.store.candidate_cards("CURRENT") if c.value == "York"} == {effective}
        assert {c.valid_to for c in mem.store.candidate_cards("HISTORY") if c.value == "Leeds"} == {effective}


def test_late_report_supports_both_questions_and_preserves_observation_date(tmp_path):
    path = tmp_path / "time.db"
    with MemoryStore(path) as store:
        writer = AtomStore(store)
        report(writer, "Boston", "2026-01-01", "2026-01-01")
        report(writer, "Seattle", "2026-02-01", "2026-03-01")
    with InteractiveMemory(store_path=str(path)) as memory:
        assert {c.value for c in memory.store.candidate_cards("AS_OF", "2026-02-15")} == {"Seattle"}
        for args, expected in [
                (dict(valid_at="2026/02/15"), "Seattle"),
                (dict(valid_at="2026-02-15", known_at="2026-02-20"), "Boston"),
                (dict(known_at="2026-02-15"), "Boston"),
                (dict(as_of="2026-02-15"), "Boston")]:
            out = memory.answer("Where do I live?", **args)
            assert len(out["evidence"]) == 1
            assert expected in out["evidence"][0]["content"]
            if expected == "Boston":
                assert out["evidence"][0]["valid_to"] is None
        with pytest.raises(ValueError, match="combined"):
            memory.answer("Where do I live?", as_of="2026-02-15", valid_at="2026-02-15")
        with pytest.raises(ValueError, match="known_at"):
            memory.answer("Where do I live?", known_at="2026-02-30")


def test_insert_between_two_known_moves_keeps_each_existing_knowledge_snapshot():
    with MemoryStore() as store:
        writer = AtomStore(store)
        report(writer, "Boston", "2026-01-01", "2026-01-01")
        report(writer, "Denver", "2026-03-01", "2026-03-01")
        report(writer, "Seattle", "2026-02-01", "2026-04-01")
        assert homes(store, "2026-02-15") == {"Seattle": "2026-03-01"}
        assert homes(store, "2026-02-15", "2026-03-15") == {"Boston": "2026-03-01"}
        assert homes(store, "2026-02-15", "2026-02-20") == {"Boston": None}
        assert homes(store, "2026-03-01") == {"Denver": None}


def test_late_report_extends_existing_value_backwards_without_losing_the_older_snapshot():
    with MemoryStore() as store:
        writer = AtomStore(store)
        report(writer, "Boston", "2026-01-01", "2026-01-01")
        report(writer, "Denver", "2026-03-01", "2026-03-01")
        report(writer, "Denver", "2026-02-01", "2026-04-01")
        assert homes(store, "2026-02-15") == {"Denver": "2026-03-01"}
        assert homes(store, "2026-02-15", "2026-03-15") == {"Boston": "2026-03-01"}
        assert homes(store, "2026-03-01") == {"Denver": None}


def test_correction_is_visible_only_from_its_report_day_and_forget_always_blocks():
    with MemoryStore() as store:
        writer = AtomStore(store)
        first = report(writer, "Seville", "2026-01-01", "2026-01-01")
        corrected = report(writer, "Seattle", "", "2026-03-01", correct=[first])
        assert homes(store, "2026-01-15", "2026-02-28") == {"Seville": None}
        assert homes(store, "2026-01-15", "2026-03-01") == {"Seattle": None}
        assert homes(store, "2026-01-15") == {"Seattle": None}
        store.apply_forget("forget-timeline", [first.id, corrected.id], [], "2026-04-01")
        assert homes(store, "2026-01-15", "2026-02-28") == {}
        assert homes(store, "2026-01-15") == {}


def test_explicit_knowledge_cutoff_requires_an_observation_day_for_legacy_rows():
    with MemoryStore() as store:
        store.add_card(MemoryCard(kind="profile", predicate="lives_in", value="Boston",
                                  content="I live in Boston.", valid_from="2026-01-01"))
        assert homes(store, "2026-02-01") == {"Boston": None}
        assert homes(store, "2026-02-01", "2026-03-01") == {}


def test_known_future_move_switches_default_answers_search_and_counts_on_effective_day(monkeypatch):
    clock = {"day": "2024-01-02"}
    for module in ("lmem.memory.schema", "lmem.memory.store", "systems.retrieval"):
        monkeypatch.setattr(module + ".today_iso", lambda: clock["day"])
    with InteractiveMemory() as mem:
        old = report(mem.atoms, "Austin", "2024-01-01", "2024-01-01")
        new = report(mem.atoms, "Denver", "2099-05-01", "2024-01-01")

        def current_ids():
            return {c.id for c in mem.store.candidate_cards("CURRENT")}

        assert current_ids() == {old.id}
        assert mem.store.get(old.id).card_status == "active"
        assert mem.store.get(new.id).card_status == "scheduled"
        assert {c["id"] for c in mem.search("I live")} == {old.id}
        for q in ("Where do I live?", "Where do I live now?"):
            assert {e["id"] for e in mem.answer(q)["evidence"]} == {old.id}
        assert new.id in {e["id"] for e in mem.answer("Where will I live next year?")["evidence"]}
        assert not mem.set_card_validity(old.id, True)
        assert mem.store.stats()["active"] == mem.store.counts()["active"] == 1
        mem.store.apply_forget("suppress", [old.id], [], "2024-01-02")
        assert current_ids() == set()
        assert mem.search("I live") == [] and mem.answer("Where do I live now?")["evidence"] == []
        assert mem.store.stats()["active"] == mem.store.counts()["active"] == 0
        mem.store.restore_forget_cards("suppress")
        assert current_ids() == {old.id}
        clock["day"] = "2099-05-01"
        assert current_ids() == {new.id}
        assert mem.store.get(old.id).card_status == "superseded"
        assert mem.store.get(new.id).card_status == "active"
        assert {c["id"] for c in mem.search("I live")} == {new.id}
        assert {e["id"] for e in mem.answer("Where do I live?")["evidence"]} == {new.id}
        assert mem.store.stats()["active"] == mem.store.counts()["active"] == 1


def test_current_keeps_known_plans_and_uncertain_starts_but_respects_manual_invalidation():
    with MemoryStore() as store:
        plan = MemoryCard(kind="fact", content="I plan to visit Denver.", assertion_type="plan",
                          valid_from="2099-05-01", observed_at="2024-01-01")
        uncertain = MemoryCard(kind="fact", content="I like hiking.", valid_from="unknown")
        manual = MemoryCard(kind="fact", content="I like chess.", valid_to="2099-05-01")
        malformed = MemoryCard(kind="fact", content="Old address", valid_to="unknown", superseded_by="next")
        for card in (plan, uncertain, manual, malformed):
            store.add_card(card)
        assert {c.id for c in store.candidate_cards("CURRENT")} == {plan.id, uncertain.id}
        assert store.stats()["active"] == store.counts()["active"] == 2


def test_old_database_backfills_the_original_report_boundary_only_once(tmp_path):
    path = tmp_path / "legacy.db"
    with MemoryStore(path) as store:
        writer = AtomStore(store)
        old = report(writer, "Boston", "2026-01-01", "2026-01-01")
        report(writer, "Seattle", "2026-02-01", "2026-03-01")
        with store.conn:
            store.conn.execute("UPDATE cards SET valid_to='2026-03-01' WHERE id=?", (old.id,))
            store.conn.execute("DELETE FROM card_transitions")
            store.conn.execute("DELETE FROM meta WHERE k='card_transitions_v1'")
    for _ in range(2):
        with MemoryStore(path) as store:
            assert homes(store, "2026-02-15") == {"Seattle": None}
            assert homes(store, "2026-02-15", "2026-02-20") == {"Boston": None}
            assert store.conn.execute("SELECT count(*) FROM card_transitions").fetchone()[0] == 1


def test_same_day_corrections_expose_only_the_final_report_and_evicted_facts_stay_absent(tmp_path):
    path = tmp_path / "old.db"
    with MemoryStore(path) as store:
        writer = AtomStore(store)
        first = report(writer, "Boston", "2026-01-01", "2026-01-01")
        interim = report(writer, "Denver", "2026-02-01", "2026-03-01")
        report(writer, "Seattle", "", "2026-03-01", correct=[interim])
        with store.conn:
            store.conn.execute("DELETE FROM card_transitions")
            store.conn.execute("DELETE FROM meta WHERE k='card_transitions_v1'")
    with MemoryStore(path) as store:
        assert homes(store, "2026-02-15", "2026-03-01") == {"Seattle": None}
        assert homes(store, "2026-02-15", "2026-02-28") == {"Boston": None}
        writer = AtomStore(store, capacity=2)
        assert writer._enforce_capacity("2026-04-01") == 1
        assert store.get(first.id) is None
        assert homes(store, "2026-02-15", "2026-02-28") == {}


def test_cli_chat_forwards_both_dates(monkeypatch, capsys):
    from lmem import cli
    mem = InteractiveMemory()
    report(mem.atoms, "Boston", "2026-01-01", "2026-01-01")
    report(mem.atoms, "Seattle", "2026-02-01", "2026-03-01")
    calls = iter(["Where do I live?", "/quit"])
    monkeypatch.setattr(cli, "_load_env_file", lambda: None)
    monkeypatch.setattr(cli, "make_memory", lambda _: mem)
    monkeypatch.setattr("builtins.input", lambda _: next(calls))
    assert cli.main(["chat", "--valid-at", "2026-02-15", "--known-at", "2026-02-20"]) == 0
    output = capsys.readouterr().out
    assert "Boston" in output and "Seattle" not in output


def test_gradio_registered_chat_callback_uses_both_dates(monkeypatch):
    import json
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    gr = pytest.importorskip("gradio")
    from lmem.ui.app import launch

    def exercise_registered_form(blocks, **kwargs):
        form = next(fn for fn in blocks.fns.values() if fn.name == "do_chat")
        assert len(form.inputs) == 5
        history, _, evidence, meta, _ = form.fn("Where do I live?", "", "2026-02-15", "2026-02-20", [])
        assert "Boston" in history[-1]["content"]
        assert len(evidence) == 1 and evidence[0][1] == "2026-01-01"
        assert json.loads(meta)["known_at"] == "2026-02-20"

    monkeypatch.setattr(gr.Blocks, "launch", exercise_registered_form)
    with InteractiveMemory() as mem:
        report(mem.atoms, "Boston", "2026-01-01", "2026-01-01")
        report(mem.atoms, "Seattle", "2026-02-01", "2026-03-01")
        launch(mem)
