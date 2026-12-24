"""Field-scoped Chinese changes, corrections, one-day exceptions and isolation."""
import pytest

from lmem.llm.client import Completion, MockBackend
from lmem.memory.schema import Session, Turn
from systems.interactive import InteractiveMemory, LLMChoice
from systems.retrieval import hybrid_retrieve


class History(MockBackend):
    def complete(self, *, schema, task, **kw):
        assert task == "extract"
        data = schema(atoms=self.atoms)
        return Completion(text=data.model_dump_json(), data=data)


def memory(*, active=True, db=":memory:", minutes=0, **kw):
    return InteractiveMemory(LLMChoice("mock"), store_path=str(db), backend=History(),
                             source_retention_minutes=minutes, source_recall=False,
                             link_zh_states=active, **kw)


def day(n):
    return f"2026-05-{int(n):02d}"


def write(m, sid, n, text, obj, *, intent="statement", prior="", where="book", role="user",
          pred="coordinator", scope="project:书展", **kw):
    atom = dict(kind="event", predicate=pred, subject="user", object=obj, date="",
                quote=text, intent_quote=text, importance=0.65, scope=scope, update_intent=intent,
                previous_value=prior)
    m.backend.atoms = [dict(atom, **kw)]
    session = Session(sid, day(n), [Turn(role, text)], conversation_id=where)
    return m.ingest_session(session)


def chain(m, *, corrected_on=8):
    write(m, "s1", 1, "书展负责人是知远，地点在北楼。", "书展 | 负责人=知远 | 地点=北楼")
    write(m, "s2", 5, "书展负责人从知远换成了夏雪。", "书展 | 负责人=夏雪", intent="change", prior="知远")
    write(m, "s3", corrected_on, "书展负责人上次说错了，不是夏雪，实际是夏雨。",
          "书展 | 负责人=夏雨", intent="correction", prior="夏雪")


def values(m, at, known=None, where="book"):
    return [r["value"] for r in m.event_history.at(where, day(at), known and day(known))]


@pytest.mark.parametrize("at,known,person", [(3, 9, "知远"), (6, 6, "夏雪"), (6, 9, "夏雨"), (9, 9, "夏雨")])
@pytest.mark.parametrize("minutes", [0, 30, None])
def test_field_history_is_used_by_temporal_search_and_reader(at, known, person, minutes):
    with memory(minutes=minutes) as m:
        chain(m)
        assert sorted(values(m, at, known)) == sorted(["北楼", person])
        kwargs = dict(valid_at=day(at), known_at=day(known))
        results = [
            [c["content"] for c in m.search("书展负责人和地点", **kwargs)],
            [c.content for c in hybrid_retrieve(m.store, None, "书展负责人和地点", None,
                                                event_history=m.event_history, **kwargs).cards],
        ]
        for entries in results:
            corpus = " ".join(entries)
            assert "北楼" in corpus and person in corpus
            assert all(x not in corpus for x in {"知远", "夏雪", "夏雨"} - {person})
        assert all(not c.superseded_by and not c.corrected_by and not c.valid_to for c in m.store.all_cards())
        if minutes == 0:
            assert not m.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()
            assert not m.store.conn.execute("SELECT 1 FROM pending_inputs WHERE quote<>''").fetchone()
        rows = m.store.conn.execute("SELECT * FROM event_reports_v1").fetchall()
        assert len(rows) == 4
        assert not any(word in str(rows) for word in ("知远", "夏雨", "北楼", "书展", "夏雪"))


def test_history_view_marks_old_fields_without_erasing_the_venue():
    with memory() as m:
        chain(m)
        raw = m.store.all_cards()
        history = m.event_history.project(raw, history=True)
        assert len(history) == 2
        assert "知远" in history[0].content and day(5) in history[0].content
        assert "地点=北楼" in history[0].content and history[0].event.render() == history[0].value
        assert history[1].valid_from == day(5) and history[1].observed_at == day(8)
        assert "夏雪" not in str(history)
        assert "夏雪" in raw[1].content and raw[2].valid_from == day(8)


@pytest.mark.parametrize("kind,second,expected", [
    ("correction", "上次晨光计划例会说成八点，实际是十点。", "十点"),
    ("change", "晨光计划例会从八点改到十点。", "八点"),
])
def test_scalar_project_without_originals(kind, second, expected):
    with memory() as m:
        opts = dict(scope="project:晨光", pred="project_time")
        write(m, "old", 1, "晨光计划例会定在八点。", "八点", **opts)
        write(m, "new", 5, second, "十点", intent=kind, prior="八点", **opts)
        assert values(m, 2, 3) == ["八点"]
        assert values(m, 2, 9) == [expected]
        assert values(m, 7, 9) == ["十点"]


@pytest.mark.parametrize("edit", [
    {"where": "another"}, {"role": "assistant"}, {"intent": "uncertain"},
    {"intent": "correction"}, {"prior": "晓甜"}, {"subject": "邻居"},
    {"condition": "仅下雨时"}, {"assertion_type": "plan"}, {"scope": "project:联展"},
    {"pred": "backup_coordinator"}, {"intent_quote": "已经交接了"},
])
def test_do_not_bind_mismatched_identity_intent_or_condition(edit):
    with memory() as m:
        write(m, "s1", 1, "书展负责人为知远。", "书展 | 负责人=知远")
        opts = {"intent": "change", "prior": "知远", **edit}
        write(m, "s2", 5, "书展负责人从知远换成夏雪。", "书展 | 负责人=夏雪", **opts)
        assert "知远" in values(m, 8)
        assert not m.store.conn.execute("SELECT 1 FROM event_reports_v1 WHERE parent_id<>''").fetchone()


@pytest.mark.parametrize("second", [
    "书展负责人没从知远换成夏雪。", "如果书展负责人从知远换成夏雪就好了。",
    "书展负责人从知远换成夏雪了吗？", "有人建议书展负责人从知远换成夏雪。",
    "书展负责人从知远换成夏雪还不确定。", "书展负责人从夏雪换成知远。",
    "书展负责人是知远，隔壁展负责人换成夏雪了。", "今天书展负责人临时从知远换成夏雪。",
    "拟将书展负责人从知远换成夏雪。", "书展负责人下个月才从知远换成夏雪。",
    "书展负责人从知远换成夏雪的事被否决了。", "只在本周书展负责人从知远换成夏雪。",
    "书展负责人从知远换成夏雪只是传言。", "没法把书展负责人从知远换成夏雪。",
    "书展负责人从知远换成夏雪并不是真的。", "要是书展负责人从知远换成夏雪就好了。",
    "不是书展负责人从知远换成夏雪。", "书展负责人从知远换成夏雪这个消息不对。",
    "书展负责人从知远江换成夏雪。", "书展负责人从小知远换成夏雪。",
    "书展负责人从知远换成夏雪霜。", "书展负责人从知远换成夏雪和洛冰。",
    "绘本书展负责人从知远换成夏雪。", "书展东区负责人从知远换成夏雪。",
    "书展结束，车展负责人从知远换成夏雪。",
    "车展负责人从知远换成夏雪。", "隔壁的车展，负责人从知远换成夏雪。",
])
def test_an_intent_label_and_two_values_are_not_enough(second):
    with memory() as m:
        write(m, "s1", 1, "书展负责人为知远。", "书展 | 负责人=知远")
        write(m, "s2", 5, second, "书展 | 负责人=夏雪", intent="change", prior="知远")
        assert values(m, 8) == ["知远"]


def test_same_scope_and_predicate_do_not_establish_same_event():
    with memory() as m:
        opts = dict(pred="project_time", scope="project:湖滨")
        write(m, "one", 1, "湖滨组的晨会定在八点。", "八点", **opts)
        write(m, "two", 2, "湖滨组的彩排从八点改到十点。", "十点",
              intent="change", prior="八点", **opts)
        assert values(m, 5) == ["八点"]


def test_single_day_exception_in_one_conversation_expires():
    with memory() as m:
        for where, who in [("book", "知远"), ("market", "成风")]:
            write(m, where, 1, f"书展负责人是{who}。", f"书展 | 负责人={who}", where=where)
        write(m, "s2", 5, "今天书展负责人临时从知远换成夏雪。", "书展 | 负责人=夏雪",
              intent="change", prior="知远", date=day(5), time_precision="day")
        assert values(m, 4) == ["知远"] and values(m, 5) == ["夏雪"] and values(m, 6) == ["知远"]
        assert values(m, 5, where="market") == ["成风"]
        corpus = str(m.search("书展", valid_at=day(5)))
        assert "知远" not in corpus and "成风" in corpus and "夏雪" in corpus
        m.sources.purge_session("book", preview=False)
        assert "夏雪" not in values(m, 6)


def test_same_day_order_replay_and_out_of_order_knowledge():
    with memory() as m:
        write(m, "a", 1, "书展负责人是知远。", "书展 | 负责人=知远")
        for sid, old, new in [("b", "知远", "夏雪"), ("c", "夏雪", "洛冰")]:
            write(m, sid, 5, f"书展负责人从{old}换成{new}。", f"书展 | 负责人={new}",
                  intent="change", prior=old)
        assert values(m, 5, 5) == ["洛冰"]
        assert values(m, 5, 4) == ["知远"]
        count = m.store.conn.execute("SELECT count(*) FROM event_reports_v1").fetchone()[0]
        write(m, "b", 5, "书展负责人从知远换成夏雪。", "书展 | 负责人=夏雪", intent="change", prior="知远")
        assert m.store.conn.execute("SELECT count(*) FROM event_reports_v1").fetchone()[0] == count
        assert values(m, 6) == ["洛冰"]


@pytest.mark.parametrize("minutes", [0, 30, None])
def test_append_keeps_original_reports_through_capture_and_replay(minutes):
    import sqlite3

    with memory(minutes=minutes) as m:
        first = Turn("user", "书展负责人是知远，地点在北楼。")
        write(m, "s1", 1, first.content, "书展 | 负责人=知远 | 地点=北楼")
        reports = m.store.conn.execute("SELECT * FROM event_reports_v1 ORDER BY rowid").fetchall()
        appended = Session("s1", day(1), [first, Turn("assistant", "Thank you.")], conversation_id="book")
        m.capture_source_session(appended)

        def no_archive(op, table, column, db, trigger):
            if op == sqlite3.SQLITE_READ and (db == "archive" or table in {"source_messages", "pending_inputs"}):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        m.store.conn.set_authorizer(no_archive)
        try:
            assert sorted(values(m, 1, 1)) == sorted(["知远", "北楼"])
        finally:
            m.store.conn.set_authorizer(None)
        assert "知远" in str(m.search("书展"))
        for _ in range(2):
            assert m.ingest_session(appended)["atoms_deduped"] == 1
            assert sorted(values(m, 9)) == sorted(["知远", "北楼"])
            assert "北楼" in str(m.search("书展", valid_at=day(1), known_at=day(1)))
            assert m.store.conn.execute("SELECT * FROM event_reports_v1 ORDER BY rowid").fetchall() == reports


@pytest.mark.parametrize("corrected_on", [5, 8])
def test_append_to_earlier_session_does_not_reorder_a_later_correction(corrected_on):
    with memory() as m:
        chain(m, corrected_on=corrected_on)
        second = Turn("user", "书展负责人从知远换成了夏雪。")
        m.capture_source_session(Session("s2", day(5), [second, Turn("user", "Thanks!")], conversation_id="book"))
        assert sorted(values(m, 6, 6)) == sorted(["北楼", "夏雪" if corrected_on > 6 else "夏雨"])
        assert sorted(values(m, 6, 9)) == sorted(["北楼", "夏雨"])
        rows = str(m.search("书展负责人", valid_at=day(6), known_at=day(9)))
        assert "夏雨" in rows and "夏雪" not in rows and "知远" not in rows


@pytest.mark.parametrize("change", ["edit", "speaker", "date", "thread", "withdraw", "forget", "evidence", "span"])
def test_append_does_not_revalidate_changed_or_unavailable_evidence(change):
    with memory() as m:
        first = Turn("user", "书展负责人是知远。")
        write(m, "s1", 1, first.content, "书展 | 负责人=知远")
        turns = [first, Turn("assistant", "Noted.")]
        if change == "edit":
            turns[0] = Turn("user", "书展负责人是明辉。")
        elif change == "speaker":
            turns[0] = Turn("assistant", first.content)
        elif change == "withdraw":
            turns = [turns[1]]
        elif change == "forget":
            m.store.apply_forget("hide", [m.store.all_cards()[0].id], [], day(2))
        elif change == "evidence":
            with m.store.write_connection():
                m.store.conn.execute("DELETE FROM memory_evidence")
        elif change == "span":
            with m.store.write_connection():
                m.store.conn.execute("DELETE FROM source_spans")
        revised = Session("s1", day(2 if change == "date" else 1), turns,
                          conversation_id="other" if change == "thread" else "book")
        m.capture_source_session(revised)
        assert not values(m, 3) and not values(m, 3, where="other")
        assert not m.search("书展")


def test_append_cannot_mask_a_changed_earlier_turn_in_the_same_revision():
    with memory() as m:
        statement = Turn("user", "书展负责人是知远。")
        m.backend.atoms = [dict(kind="event", predicate="coordinator", object="书展 | 负责人=知远",
                                scope="project:书展", date="", quote=statement.content, importance=0.6,
                                source_ids=["T1"])]
        original = [Turn("assistant", "Please confirm."), statement]
        m.ingest_session(Session("s1", day(1), original, conversation_id="book"))
        assert values(m, 2) == ["知远"]
        edited = [Turn("assistant", "Give a fictional example."), statement, Turn("assistant", "OK.")]
        m.capture_source_session(Session("s1", day(1), edited, conversation_id="book"))
        assert not values(m, 2)
        assert not m.search("书展")


@pytest.mark.parametrize("mode", ["forget", "replace", "purge"])
def test_withdrawn_evidence_never_discloses_corrected_value(mode):
    with memory() as m:
        chain(m)
        target = m.store.all_cards()[-1]
        if mode == "forget":
            m.store.apply_forget("private", [target.id], [], day(9))
        elif mode == "replace":
            m.capture_source_session(Session("s3", day(8), [Turn("user", "新的修订。")], conversation_id="book"))
        else:
            m.sources.purge_session("s3", preview=False)
            assert target.id not in str(m.store.conn.execute("SELECT * FROM event_reports_v1").fetchall())
        assert "夏雨" not in values(m, 6, 8)
        assert "夏雨" not in str(m.search("书展", valid_at=day(6), known_at=day(8)))
        if mode == "forget":
            assert "夏雪" not in values(m, 9)
            m.store.restore_forget_cards("private")
            assert "夏雨" in values(m, 6, 9)


def test_disabled_does_not_create_side_table_or_rewrite_old_cards(tmp_path):
    db = tmp_path / "events.sqlite3"
    with memory(active=False, db=db) as m:
        chain(m)
        assert m.event_history is None
        assert not m.store.conn.execute("SELECT 1 FROM sqlite_master WHERE name='event_reports_v1'").fetchone()
        ids = [c.id for c in m.store.all_cards()]
    with memory(db=db) as m:
        assert values(m, 10) == []
        assert [c.id for c in m.store.all_cards()] == ids
        assert m.event_history.project(m.store.all_cards()) == m.store.all_cards()


def test_reset_clears_links_and_no_experiment_on_invalid_arguments():
    with memory() as m:
        chain(m)
        for args in [("", day(1)), ("book", "unknown"), ("book", day(6), "2026-02-29")]:
            with pytest.raises(ValueError):
                m.event_history.at(*args)
        m.store.reset()
        assert not m.store.conn.execute("SELECT 1 FROM event_reports_v1").fetchone()
    with pytest.raises(ValueError):
        memory(active="true")


@pytest.mark.parametrize("text", [
    "书展负责人不是知远。", "新书展负责人是知远。", "书展负责人是知远和宋青。",
    "书展负责人是知远江。", "书展负责人是小知远。", "书展负责人是知远这个说法有误。",
])
def test_do_not_start_from_fragment_or_denial(text):
    with memory() as m:
        write(m, "a", 1, text, "书展 | 负责人=知远")
        assert not values(m, 3)


def test_backdated_import_cannot_fork_old_reports():
    with memory() as m:
        write(m, "a", 1, "书展负责人是知远。", "书展 | 负责人=知远")
        write(m, "b", 7, "书展负责人从知远换成夏雪。", "书展 | 负责人=夏雪", intent="change", prior="知远")
        write(m, "c", 4, "书展负责人从知远换成洛冰。", "书展 | 负责人=洛冰", intent="change", prior="知远")
        assert values(m, 5) == ["知远"]
        assert values(m, 8) == ["夏雪"]


def test_projections_do_not_expand_an_unrelated_or_empty_pool():
    with memory() as m:
        chain(m)
        raw = m.store.all_cards()
        assert not m.event_history.project([], valid_at=day(6))
        other = m.event_history.project(raw[:1], valid_at=day(6))
        assert len(other) == 1 and other[0].id == raw[0].id
        earlier = m.event_history.project(raw, valid_at=day(6), known_at="2026/05/06")
        assert "夏雨" not in str(earlier) and "夏雪" in str(earlier)
        with pytest.raises(ValueError):
            m.event_history.project(raw, valid_at="2026-02-30")


def test_forgetting_a_change_hides_the_change_date_and_does_not_revive_old_value():
    with memory() as m:
        write(m, "a", 1, "书展负责人是知远。", "书展 | 负责人=知远")
        write(m, "b", 7, "已将书展负责人从知远换成了夏雪。", "书展 | 负责人=夏雪",
              intent="change", prior="知远")
        assert values(m, 8) == ["夏雪"]
        m.store.apply_forget("private", [m.store.all_cards()[-1].id], [], day(8))
        assert values(m, 8) == []
        assert m.event_history.at("book", day(2))[0]["valid_to"] is None
        text = str(m.event_history.project(m.store.all_cards(), history=True))
        assert day(7) not in text and "夏雪" not in text


def test_repeated_correction_is_transitive_and_only_projects_the_affected_field():
    with memory() as m:
        chain(m)
        write(m, "s4", 10, "书展负责人又写错了，不是夏雨，实际是叶羽。", "书展 | 负责人=叶羽",
              intent="correction", prior="夏雨")
        assert sorted(values(m, 6, 9)) == sorted(["夏雨", "北楼"])
        assert sorted(values(m, 6, 11)) == sorted(["叶羽", "北楼"])
        rows = str(m.search("书展负责人", valid_at=day(6), known_at=day(11)))
        assert "叶羽" in rows and "夏雨" not in rows and "夏雪" not in rows


def test_only_the_changed_component_of_a_compact_fact_is_projected():
    with memory() as m:
        opts = dict(scope="personal", pred="owns_appliance")
        write(m, "a", 1, "我这台水泵型号是J36，接口是Z4。", "水泵 型号=J36 | 接口=Z4", **opts)
        write(m, "b", 4, "水泵型号从J36改成J54，其他参数不变。", "水泵 | 型号=J54",
              intent="change", prior="J36", **opts)
        assert sorted(values(m, 5)) == ["J54", "Z4"]
        text = str(m.search("水泵型号和接口", valid_at=day(6)))
        assert "Z4" in text and "J54" in text and "J36" not in text


def test_later_correction_of_regular_person_preserves_one_day_exception():
    with memory() as m:
        write(m, "a", 1, "书展负责人是知远。", "书展 | 负责人=知远")
        write(m, "b", 5, "今天书展负责人临时从知远换成夏雪。", "书展 | 负责人=夏雪",
              intent="change", prior="知远", date=day(5), time_precision="day")
        write(m, "c", 8, "书展负责人上次说错了，不是知远，实际是夏雨。", "书展 | 负责人=夏雨",
              intent="correction", prior="知远")
        assert values(m, 4, 9) == values(m, 6, 9) == ["夏雨"]
        assert values(m, 5, 9) == ["夏雪"]
        view = str(m.search("书展负责人", valid_at=day(5), known_at=day(9)))
        assert "夏雪" in view and "知远" not in view and "夏雨" not in view


def test_two_turns_in_one_write_use_the_same_order_as_two_separate_writes():
    with memory() as m:
        turns = [Turn("user", "书展负责人是知远。"), Turn("user", "书展负责人从知远换成夏雪。")]
        m.backend.atoms = [
            dict(kind="event", subject="user", predicate="coordinator", object="书展 | 负责人=" + person,
                 scope="project:书展", importance=0.6, date="", quote=turns[i].content, source_ids=[f"T{i}"],
                 intent_quote=turns[i].content, update_intent=intent, previous_value=prior)
            for i, (person, intent, prior) in enumerate([("知远", "statement", ""), ("夏雪", "change", "知远")])
        ]
        m.ingest_session(Session("a", day(1), turns, conversation_id="book"))
        assert values(m, 1, 1) == ["夏雪"]


def unresolved_pair(m, *, mode="change", text=None, **opts):
    write(m, "a", 1, "书展负责人是知远，地点在北楼。", "书展 | 负责人=知远 | 地点=北楼")
    statement = ("书展负责人已经换成夏雪了，不再是知远。" if mode == "change" else
                 "更正一下，书展负责人实际是夏雪，不是知远。")
    kwargs = dict(intent=mode, prior="知远", antecedents=["F0"])
    kwargs.update(opts)
    write(m, "b", 4, text or statement, "书展 | 负责人=夏雪", **kwargs)


@pytest.mark.parametrize("mode", ["change", "correction"])
@pytest.mark.parametrize("minutes", [0, 30, None])
def test_unresolved_evidence_blocks_only_that_version_after_knowledge_cutoff(mode, minutes):
    with memory(minutes=minutes) as m:
        unresolved_pair(m, mode=mode)
        assert sorted(values(m, 1, 1)) == sorted(["知远", "北楼"])
        assert sorted(values(m, 2, 4)) == sorted(["北楼", "知远"] if mode == "change" else ["北楼"])
        assert values(m, 5, 4) == ["北楼"]
        assert values(m, 7) == ["北楼"]
        assert len(m.store.all_cards()) == 2
        pool = m.store.all_cards()
        assert m.event_history.project(pool, valid_at=day(6)) == pool
        assert not any(c.corrected_by or c.superseded_by or c.valid_to for c in pool)
        rows = m.store.conn.execute("SELECT * FROM event_conflicts_v1").fetchall()
        assert len(rows) == 1 and not any(w in str(rows) for w in ("知远", "夏雪", "北楼", "书展"))
        if minutes == 0:
            assert not m.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()


@pytest.mark.parametrize("kwargs", [
    dict(antecedents=[], text="书展负责人已经换成夏雪了。"), dict(where="other"), dict(condition="有空时"),
    dict(intent="uncertain"), dict(role="assistant"), dict(prior="张明"), dict(pred="team_member"),
    dict(text="书展负责人有可能换成夏雪，不再是知远。"),
    dict(text="书展负责人下周换成夏雪，不再是知远。"),
    dict(text="书展负责人临时换成夏雪，不再是知远。"),
    dict(text="书展负责人已经换成夏雪，不再是知远了吗？"),
    dict(text="书展负责人换成夏雪，不再是知远的传言不实。"),
    dict(text="车展负责人已经换成夏雪，不再是知远。"),
    dict(text="书展候补负责人已经换成夏雪，不再是知远。"),
    dict(text="书展负责人是知远，车展联系人换成夏雪。"),
    dict(text="书展负责人有没有从知远换成夏雪？"),
    dict(text="书展负责人换成夏雪霜，不再是知远。"),
    dict(text="书展负责人换成夏雪和张明，不再是知远。"),
    dict(text="书展负责人换成夏雪，不再是知远江。"),
    dict(text="书展负责人换成夏雪，不再是知远，消息不准确。"),
])
def test_unresolved_reports_require_direct_live_support(kwargs):
    with memory() as m:
        unresolved_pair(m, **kwargs)
        assert sorted(values(m, 9)) == sorted(["知远", "北楼"])


def test_unresolved_evidence_does_not_revive_on_forget_or_persist_across_purge():
    with memory() as m:
        unresolved_pair(m)
        child = m.store.all_cards()[-1]
        m.store.apply_forget("forget-latest", [child.id], [], day(5))
        assert values(m, 8) == ["北楼"]
        assert "夏雪" not in str(m.search("书展"))
        m.store.restore_forget_cards("forget-latest")
        assert values(m, 8) == ["北楼"]
        m.sources.purge_session("b", preview=False)
        assert not m.store.conn.execute("SELECT 1 FROM event_conflicts_v1").fetchone()


def test_unresolved_evidence_is_persistent_and_reset_removes_it(tmp_path):
    filename = tmp_path / "facts.sqlite3"
    with memory(db=filename) as m:
        unresolved_pair(m)
    with memory(db=filename, active=False) as m:
        assert m.event_history is None and len(m.store.all_cards()) == 2
    with memory(db=filename) as m:
        assert values(m, 8) == ["北楼"]
        m.store.reset()
        assert not m.store.conn.execute("SELECT 1 FROM event_conflicts_v1").fetchone()


@pytest.mark.parametrize("focus,role,old,new", [
    ("石桥站", "票价", "15.6元", "17.3元"), ("夜航车", "班次", "A719", "D213"),
    ("岩岸", "优惠幅度", "13%", "21%"), ("长廊", "开放日", "周三", "周日"),
    ("书房", "活动时长", "28分钟", "19分钟"), ("驻点", "人数", "65人", "46人"),
])
@pytest.mark.parametrize("mode", ["change", "correction"])
def test_confirmed_lookup_omits_disputed_fields_without_archive_access(focus, role, old, new, mode):
    import sqlite3

    with memory(minutes=30) as m:
        field = dict(scope=f"project:{focus}", pred="event_parameter")
        write(m, "first", 1, f"{focus}的{role}是{old}。", f"{focus} | {role}={old}", **field)
        second = (f"今天{focus}{role}改为{new}，不再是{old}。" if mode == "change" else
                  f"上次报错了，{focus}{role}实际是{new}，不是{old}。")
        write(m, "later", 5, second, f"{focus} | {role}={new}", intent=mode, prior=old, **field)

        def no_archive(op, table, column, db, trigger):
            if op == sqlite3.SQLITE_READ and table in {"source_messages", "pending_inputs"}:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        m.store.conn.set_authorizer(no_archive)
        try:
            assert values(m, 2, 4) == [old]
            assert values(m, 2, 8) == ([old] if mode == "change" else [])
            assert values(m, 6, 8) == []
        finally:
            m.store.conn.set_authorizer(None)


def test_unresolved_parent_purge_discards_warning_without_linking_a_new_report():
    with memory() as m:
        unresolved_pair(m)
        m.sources.purge_session("a", preview=False)
        assert not m.store.conn.execute("SELECT 1 FROM event_conflicts_v1").fetchone()
        assert not values(m, 7)
        write(m, "fresh", 9, "书展负责人是乐羽。", "书展 | 负责人=乐羽")
        assert values(m, 12) == ["乐羽"]


def _parallel_reports(m):
    write(m, "first", 1, "书展负责人是知远，地点在北楼。", "书展 | 负责人=知远 | 地点=北楼")
    write(m, "second", 3, "书展负责人是夏雪。", "书展 | 负责人=夏雪")


def _visible_versions(m, at, known):
    rows = m.event_history.at("book", day(at), day(known))
    return {r["value"]: r["multiple_values"] for r in rows}


@pytest.mark.parametrize("mode,text", [
    ("change", "书展负责人从知远换成了遥遥。"),
    ("correction", "书展负责人上次说错了，不是知远，实际是遥遥。"),
])
@pytest.mark.parametrize("minutes", [0, 30, None])
def test_parallel_versions_only_change_the_one_named_in_the_evidence(mode, text, minutes):
    with memory(minutes=minutes) as m:
        _parallel_reports(m)
        write(m, "replacement", 6, text, "书展 | 负责人=遥遥", intent=mode, prior="知远")
        assert _visible_versions(m, 8, 2) == {"知远": False, "北楼": False}
        assert _visible_versions(m, 4, 4) == {"知远": True, "夏雪": True, "北楼": False}
        earlier = "知远" if mode == "change" else "遥遥"
        assert _visible_versions(m, 2, 8) == {earlier: False, "北楼": False}
        assert _visible_versions(m, 4, 8) == {earlier: True, "夏雪": True, "北楼": False}
        assert _visible_versions(m, 7, 8) == {"遥遥": True, "夏雪": True, "北楼": False}
        for at, name in ((2, earlier), (8, "遥遥")):
            evidence = str(m.search("书展负责人和地点", valid_at=day(at), known_at=day(8)))
            assert name in evidence and "北楼" in evidence
            assert ("夏雪" in evidence) == (at == 8)
            assert ("知远" in evidence) == (name == "知远")
        assert all(not c.corrected_by and not c.valid_to for c in m.store.all_cards())


@pytest.mark.parametrize("text,prior", [
    ("书展负责人从知远换成了遥遥。", "夏雪"), ("书展负责人从知远换成了遥遥。", ""),
    ("书展负责人从知远换成了遥遥，其他人夏雪不变。", "知远"),
    ("书展负责人从小知远换成了遥遥。", "知远"), ("书展负责人换成遥遥，不再是知远。", "知远"),
    ("有人提议书展负责人从知远换成了遥遥。", "知远"),
    ("书展负责人换成了遥遥。", "知远"),
])
def test_parallel_versions_do_not_guess_a_predecessor(text, prior):
    with memory() as m:
        _parallel_reports(m)
        write(m, "third", 6, text, "书展 | 负责人=遥遥", intent="change", prior=prior)
        assert _visible_versions(m, 7, 8) == {"知远": True, "夏雪": True, "北楼": False}
        assert not m.store.conn.execute("SELECT 1 FROM event_reports_v1 WHERE parent_id<>''").fetchone()


@pytest.mark.parametrize("mode", ["forget", "replace", "purge"])
def test_parallel_marker_only_counts_visible_reports(mode):
    with memory() as m:
        _parallel_reports(m)
        other = m.store.all_cards()[-1]
        if mode == "forget":
            m.store.apply_forget("privacy", [other.id], [], day(4))
        elif mode == "replace":
            m.capture_source_session(Session("second", day(3), [Turn("user", "消息已更新。")],
                                             conversation_id="book"))
        else:
            m.sources.purge_session("second", preview=False)
        assert _visible_versions(m, 8, 8) == {"知远": False, "北楼": False}
        if mode == "forget":
            m.store.restore_forget_cards("privacy")
            assert _visible_versions(m, 8, 8) == {"知远": True, "夏雪": True, "北楼": False}


@pytest.mark.parametrize("source,destination", [("personal", "project:书展"), ("project:书展", "personal")])
@pytest.mark.parametrize("mode,text", [
    ("change", "书展负责人从知远换成了夏雪。"),
    ("correction", "书展负责人上次说错了，不是知远，实际是夏雪。"),
    ("change", "书展负责人换成夏雪，不再是知远。"),
    ("change", "今天书展负责人临时从知远换成夏雪。"),
])
@pytest.mark.parametrize("legacy", [False, True])
def test_namesake_project_cannot_override_a_personal_field_or_the_reverse(
        source, destination, mode, text, legacy, monkeypatch):
    from dataclasses import replace
    from lmem.memory import event_history

    fields = event_history._fields

    def legacy_fields(card):
        for field in fields(card):
            yield replace(field, slot=(*field.slot[:2], field.focus, *field.slot[3:]))

    with memory() as m:
        with monkeypatch.context() as patch:
            if legacy:
                patch.setattr(event_history, "_fields", legacy_fields)
            write(m, "a", 1, "书展负责人是知远。", "书展 | 负责人=知远", scope=source)
            timed = dict(date=day(5), time_precision="day") if "今天" in text else {}
            write(m, "b", 5, text, "书展 | 负责人=夏雪", scope=destination, intent=mode, prior="知远", **timed)
        rows = m.store.conn.execute(
            "SELECT parent_id FROM event_reports_v1 WHERE parent_id<>'' UNION ALL "
            "SELECT parent_id FROM event_conflicts_v1").fetchall()
        assert len(rows) == int(legacy)
        assert _visible_versions(m, 5, 8) == {"知远": False}
        assert _visible_versions(m, 8, 8) == {"知远": False}
        assert _visible_versions(m, 2, 8) == {"知远": False}
        earlier = m.search("书展负责人", valid_at=day(2), known_at=day(8))
        assert "夏雪" not in str(earlier) and "知远" in str(earlier)
        assert m.event_history.at("book", day(5))[0]["scope"] == source
        assert len(m.store.all_cards()) == 2


def test_namesake_fields_only_count_alternatives_within_their_own_scope():
    with memory() as m:
        _parallel_reports(m)
        write(m, "third", 5, "书展负责人是安晴。", "书展 | 负责人=安晴", scope="personal")
        write(m, "later", 7, "书展负责人从安晴换成遥遥。", "书展 | 负责人=遥遥",
              intent="change", prior="安晴", scope="personal")
        rows = m.event_history.at("book", day(8))
        assert {(r["scope"], r["value"], r["multiple_values"]) for r in rows} == {
            ("project:书展", "知远", True), ("project:书展", "夏雪", True),
            ("project:书展", "北楼", False), ("personal", "遥遥", False)}
