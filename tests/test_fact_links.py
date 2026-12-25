"""Read-side composition on new domains. No source database is needed to link facts."""
from dataclasses import asdict, replace

import pytest

from lmem.memory.events import EventFrame
from lmem.memory.schema import MemoryCard
from systems.fact_links import select_linked
from systems.prompts import build_prompt


def event(sid, turn, title, *fields, reply=False, **kwargs):
    frame = (EventFrame(title, items=tuple(fields)) if reply
             else EventFrame.from_fields(title, list(fields)))
    value = frame.render()
    return MemoryCard(kind="note" if reply else "atom",
                      subject="assistant" if reply else "user",
                      assertion_type="assistant_statement" if reply else "fact",
                      value=value, content=f"record: {value}", event=frame,
                      session_id=sid, turn_start=turn, turn_end=turn, **kwargs)


def records():
    return [event("north", 1, "项目", "隐竹 — 在山谷采样", reply=True),
            event("north", 3, "标本", "干燥温度 — 42℃，有盖时除外", reply=True),
            event("south", 9, "项目", "芦舟 — 潮滩调查", reply=True),
            event("south", 7, "标本", "干燥温度 — 18℃，有盖时除外", reply=True)]


ONE = "上回我们谈到隐竹时，你还建议用什么干燥温度？"
PAIR = "提起芦舟和隐竹的那两次交流，干燥温度各是多少？"
RELATION = "观鸟节的协调人在哪个城区办公？"


def test_associates_fields_across_turns_but_not_across_similar_sessions():
    a, b, c, d = records()
    before = [asdict(x) for x in (a, b, c, d)]
    noise = event("north", 11, "文创店", "杯子 — 大号", reply=True)
    # The second hop was outside the RRF window.
    path = select_linked(ONE, [d, a, c], [a, b, c, d, noise], limit=24)
    assert path.kind == "episode"
    assert [x.id for x in path.cards] == [a.id, b.id]
    assert "有盖时除外" in build_prompt(path.cards, ONE, None)
    assert [asdict(x) for x in (a, b, c, d)] == before


def test_comparison_preserves_both_sides_and_order_without_leaking_ids():
    a, b, c, d = cards = records()
    path = select_linked(PAIR, cards, cards, limit=4)
    assert [x.id for x in path.cards] == [c.id, d.id, a.id, b.id]
    rendered = build_prompt(path.cards, PAIR, None)
    assert "north" not in rendered and "south" not in rendered
    assert rendered.count("对话1") == rendered.count("对话2") == 2
    assert rendered.count("[assistant statement]") == 4
    assert select_linked(PAIR, cards, cards, limit=3) is None
    assert select_linked(PAIR, cards[:2], cards, limit=4) is None


@pytest.mark.parametrize("question", [
    "我什么时候参加过隐竹？", "上回我们谈到隐竹东站时，干燥温度是多少？",
    "上回谈到西湖隐竹时，干燥温度是多少？", "在讨论翠柏的那次，干燥温度是多少？",
    "Did the last session about 隐竹 mention temperature?", "隐竹的干燥温度是多少？",
])
def test_no_guess_from_partial_name_or_ordinary_question(question):
    cards = records()
    assert select_linked(question, cards, cards, limit=24) is None


def test_same_anchor_in_another_visible_session_even_outside_returns_no_plan():
    a, b, c, d = cards = records()
    outside = event("other", 1, "回访", "所属项目=隐竹")
    assert select_linked(ONE, cards, [*cards, outside], limit=24) is None
    assert select_linked(ONE, [c, d], cards, limit=24) is None


def relation():
    return [event("activity", 0, "观鸟节", "协调人=陈沙", "方案=若兰"),
            event("people", 4, "陈沙", "办公城区=西溪区")]


def test_explicit_value_to_focus_join_reroutes_an_unseen_target():
    a, b = relation()
    wrong = event("unrelated", 0, "若兰", "办公城区=东河区")
    noise = event("noise", 0, "观鸟节", "举办城区=杨树区")
    path = select_linked(RELATION, [wrong, noise, a], [a, wrong, b, noise], limit=24)
    assert path.kind == "relation"
    assert [x.id for x in path.cards] == [a.id, b.id]
    assert [x.brief() for x in path.cards] == [a.brief(), b.brief()]
    assert select_linked(RELATION, [a], [a, b], limit=1) is None
    assert select_linked(RELATION.replace("协调人", "发言人"), [a], [a, b], limit=24) is None


@pytest.mark.parametrize("conflict", [
    event("old", 1, "观鸟节", "协调人=小亮"),
    event("elsewhere", 2, "陈沙", "办公城区=东部新区"),
])
def test_do_not_choose_between_multiple_still_visible_reports(conflict):
    a, b = relation()
    assert select_linked(RELATION, [a, b], [a, b, conflict], limit=24) is None


@pytest.mark.parametrize("changes", [
    {"forgotten_at": "2026-06-01"}, {"valid_to": "2026-06-01"},
    {"corrected_by": "new"}, {"superseded_by": "new"}, {"assertion_type": "unresolved"},
    {"assertion_type": "assistant_statement"}, {"subject": "assistant"}, {"condition": "若不下雨"},
    {"session_id": ""}, {"scope": "hypothetical"}, {"content": "redacted"},
])
@pytest.mark.parametrize("side", [0, 1])
def test_ineligible_facts_do_not_form_links(changes, side):
    cards = relation()
    cards[side] = replace(cards[side], **changes)
    assert select_linked(RELATION, cards, cards, limit=24) is None


@pytest.mark.parametrize("other", ["P-108", "Ｐ－１０８", "P.108", "P_108", "PX", "P8"])
def test_identifier_fragments_are_not_object_links(other):
    a = event("k", 1, "观鸟节", "协调人=P")
    b = event("l", 1, other, "办公城区=滨湖")
    assert select_linked(RELATION, [a, b], [a, b], limit=24) is None


def test_decimal_fields_and_mixed_identifiers_retain_units_and_order():
    a = event("east", 0, "东区车队", "终端型号=QX-01")
    b = event("west", 0, "西区车队", "终端型号=QX-10")
    c = event("spec", 0, "ＱＸ－０１", "电池容量=7200mAh")
    d = event("spec", 1, "QX-10", "电池容量=8.5Ah")
    q = "西区车队和东区车队的终端型号的电池容量分别是多少？"
    path = select_linked(q, [a, b], [a, b, c, d], limit=4)
    assert [x.value for x in path.cards] == [b.value, d.value, a.value, c.value]


@pytest.mark.parametrize("query", [
    "前面是我和助手的对话。\n田洋什么时候去看日出的？",
    "对话双方是田洋和乔飞。\n田洋是什么时候和朋友一起去看日出的？",
    "聊过田洋什么时候去看日出吗？",
    "你说田洋和乔飞一起去看日出了吗？",
    "他提到田洋何时去看的日出？",
])
def test_an_event_date_or_togetherness_is_not_a_conversation_anchor(query):
    cards = [event(sid, i, title, *details) for sid, i, title, details in [
        ("one", 0, "田洋", ("爱好=跑步",)),
        ("one", 2, "日出", ("拍摄者=乔飞",)),
        ("two", 4, "日出", ("记录日期=2026-01-08",)),
    ]]
    assert select_linked(query, cards, cards, limit=24) is None


@pytest.mark.parametrize("reason", [dict(atom_kind="opinion"), dict(atom_kind="preference"),
                                     dict(predicate="asks_location")])
def test_a_question_or_preference_cannot_establish_a_join(reason):
    a, b = relation()
    cards = [a, replace(b, **reason)]
    assert select_linked(RELATION, cards, cards, limit=24) is None


def test_projected_field_never_restored_by_revalidating_against_storage():
    class Projected:
        @staticmethod
        def project(cards, **kw):
            return [replace(c, value="隐藏", content="隐藏", event=None)
                    if c.session_id == "people" else c for c in cards]

    with memory() as m:
        seed(m, relation())
        m.event_history = Projected()
        ev, cards, _ = read(m, RELATION)
        assert not ev.fact_route
        assert "西溪区" not in build_prompt(cards or [], RELATION, None)


def test_forgetting_an_original_seed_also_invalidates_its_reranked_copy(monkeypatch):
    from systems import fact_ranking

    with memory() as m:
        claim, others = crowded()
        seed(m, [claim, *others])
        original = fact_ranking.focus_facts

        def retire(*args, **kw):
            batch = original(*args, **kw)
            assert claim.id in {c.id for c in args[1]}
            m.store.apply_forget("forget", [claim.id], [], "2026-03-09")
            return batch

        monkeypatch.setattr(fact_ranking, "focus_facts", retire)
        _, cards, _ = read(m, TOPIC)
        assert cards and claim.id not in {c.id for c in cards}


@pytest.mark.parametrize("alternative", ["办公学校", "意向城区", "原办公城区", "备选城区", "城区面积", "离职城区"])
def test_a_shared_word_is_not_the_requested_field(alternative):
    a, _ = relation()
    b = event("people", 2, "陈沙", f"{alternative}=南清")
    assert select_linked(RELATION, [a], [a, b], limit=24) is None


@pytest.mark.parametrize("value", ["未确认", "不详", "约12万", "2027年5月", "每月3次", "阿瑶或阿娴", "她", "暂未公布"])
def test_non_entity_values_are_not_bridge_keys(value):
    a = event("one", 0, "观鸟节", f"协调人={value}")
    b = event("two", 1, value, "办公城区=西湖")
    assert select_linked(RELATION, [a], [a, b], limit=24) is None


@pytest.mark.parametrize("extra", ["状态=待核实", "条件=签收之后", "时间=去年", "办公城区=江陵", "不在原来的地方"])
def test_competing_and_qualified_records_do_not_form_a_unique_edge(extra):
    a, _ = relation()
    b = event("people", 2, "陈沙", "办公城区=南清", extra)
    assert select_linked(RELATION, [a], [a, b], limit=24) is None


@pytest.mark.parametrize("text", ["上次讨论隐竹，干燥温度是多少？", "谈起隐竹的那回，他报的干燥温度是多少？",
                                  "提到了隐竹的时候，你给的干燥温度是多少？"])
def test_alternative_placement_of_context(text):
    cards = records()
    path = select_linked(text, cards, cards, limit=8)
    assert [x.id for x in path.cards] == [x.id for x in cards[:2]]


def pair():
    return relation() + [event("exhibit", 1, "麦田展", "协调人=海音"),
                         event("people", 5, "海音", "办公城区=镜湖区")]


@pytest.mark.parametrize("q", [
    "观鸟节和麦田展的协调人在哪个城区办公？",
    "观鸟节与麦田展的协调人分别在哪个城区办公？",
    "观鸟节的协调人和麦田展的协调人分别在哪个城区办公？",
])
def test_bind_two_complete_paths_or_neither(q):
    a, b, c, d = cards = pair()
    path = select_linked(q, [c, a], cards, limit=4)
    assert [x.id for x in path.cards] == [a.id, b.id, c.id, d.id]
    for missing in cards:
        assert select_linked(q, [a, c], [x for x in cards if x != missing], limit=4) is None
    assert select_linked(q, [c], cards, limit=4) is None
    assert select_linked(q, [a, c], cards, limit=3) is None


@pytest.mark.parametrize("q", ["小溪音乐会和麦田展的协调人在哪个城区办公？", "观鸟节和另一个展的协调人在哪个城区办公？",
                                "观鸟节、河灯会和麦田展的协调人在哪个城区办公？"])
def test_cannot_select_just_the_last_mentioned_entity(q):
    cards = pair()
    assert select_linked(q, cards, cards, limit=8) is None


@pytest.mark.parametrize("missing", ["云海节", "Atlas", "Batch-23"])
@pytest.mark.parametrize("separator", [" 和 ", "　与　", "\t以及\t", "、 ", " 跟 ", "  和", "与  "])
def test_spaces_cannot_hide_an_unresolved_object_from_either_type_of_question(missing, separator):
    cards = relation()
    for question in (missing + separator + RELATION,
                     "观鸟节" + separator + missing + "的协调人在哪个城区办公？"):
        assert not select_linked(question, cards, cards, limit=6)
    cards = records()
    for names in ([missing, "隐竹"], ["隐竹", missing], ["隐竹", missing, "芦舟"],
                  [missing, "隐竹", "芦舟"], ["隐竹", "芦舟", missing]):
        q = "谈到" + separator.join(names) + "时，干燥温度是多少？"
        assert not select_linked(q, cards, cards, limit=8)


@pytest.mark.parametrize("separator", [" 和 ", "　与　", "\t以及\t", " 、 ", " 跟 ", "跟", "和 ", "与"])
def test_complete_pairs_with_spaces_still_follow_request_order(separator):
    a, b, c, d = cards = pair()
    q = "麦田展" + separator + RELATION
    result = select_linked(q, cards, cards, limit=4)
    assert result and [x.id for x in result.cards] == [c.id, d.id, a.id, b.id]
    a, b, c, d = cards = records()
    result = select_linked(PAIR.replace("和", separator), cards, cards, limit=4)
    assert result and [x.id for x in result.cards] == [c.id, d.id, a.id, b.id]


@pytest.mark.parametrize("unknown", ['"Atlas" 和 ', "[Atlas] 跟 ", "【云海】 和 ", "云海 / ", "云海 & ", "Atlas and "])
def test_missing_quoted_or_mixed_first_subject_cannot_be_dropped(unknown):
    cards = relation()
    assert not select_linked(unknown + RELATION, cards, cards, limit=4)
    cards = records()
    q = "上次聊到" + unknown + "“隐竹”时，你推荐的干燥温度是多少？"
    assert not select_linked(q, cards, cards, limit=4)
    q = "上次聊到“隐竹”与另一个未提过的项目时，你推荐的干燥温度是多少？"
    assert not select_linked(q, cards, cards, limit=4)


def crowded():
    claim = event("orchard", 3, "育苗记录", "花盆半径=8厘米", "浇水间隔=三天")
    repeated = [event(f"box{i}", 0, "复查提醒", f"温室编号={i}", "备注=育苗月报需要复核")
                for i in range(68)]
    return claim, repeated


TOPIC = "以下是温室月报复核记录的讨论背景。\n育苗用的花盆半径是多少？"


def test_crowded_window_uses_question_fields_and_preserves_all_existing_matches():
    from systems.fact_ranking import focus_facts

    claim, repeated = crowded()
    seeds = repeated[:24]
    pool = [*repeated, claim]
    batch = focus_facts(TOPIC, seeds, pool, k=24)
    assert batch[0].id == claim.id
    assert {c.id for c in seeds}.issubset(c.id for c in batch)
    assert len(seeds) < len(batch) <= 30
    full = focus_facts(TOPIC, repeated[:48], pool, k=24)
    assert {c.id for c in full} == {c.id for c in repeated[:48]}
    assert focus_facts(TOPIC, seeds, repeated[:40], k=24) is None


@pytest.mark.parametrize("query", [
    "Has 北京大学第三医院 moved?", "Would you tell me about the visit to 温室育苗站?",
    "我有一盆花。\nWhat did I do at 城北育苗站?", "请问？", " ", "你好" * 300,
])
def test_no_reordering_for_foreign_unknown_or_unbounded_requests(query):
    from systems.fact_ranking import focus_facts

    claim, repeated = crowded()
    assert focus_facts(query, repeated[:24], [claim, *repeated], k=24) is None


def test_ranking_cannot_expand_from_an_adjacent_turn_or_an_inactive_card_alone():
    from systems.fact_ranking import focus_facts

    claim, repeated = crowded()
    root = event("orchard", 4, "育苗", "花盆规格询问")
    unrelated = event("orchard", 5, "送货", "代收点=门房", reply=True)
    unverified = replace(claim, session_id="stale", corrected_by="next")
    hidden = replace(claim, session_id="deleted", id="hidden", forget_request_id="removed")
    partial = replace(claim, id="blank", content="masked")
    ignored = [unrelated, unverified, hidden, partial]
    batch = focus_facts(TOPIC, [root, *repeated[:23]], [root, *repeated, *ignored], k=24)
    assert not {c.id for c in batch}.intersection(c.id for c in ignored)


def test_production_focus_preserves_ranking_after_dedup_and_excludes_purged_expansion(monkeypatch):
    from systems import fact_ranking

    with memory() as m:
        claim, repeated = crowded()
        note = event("memo", 1, "育苗复核", "月报提醒 — 等待提交", reply=True)
        seed(m, [*repeated, note, claim])
        initial = [note, *repeated[:23]]

        def synthetic_rank(query, k, by_id):
            return [(by_id[c.id], 1.0) for c in initial]

        monkeypatch.setattr(m.store, "rank_lexical", synthetic_rank)
        ev, cards, meta = read(m, TOPIC)
        assert ev.fact_route == meta["fact_route"] == "focus"
        assert cards[0].id == claim.id and note.id in {c.id for c in cards}
        assert len(cards) == len(initial)
        original = fact_ranking.focus_facts

        def forget_in_flight(*args, **kwargs):
            result = original(*args, **kwargs)
            m.store.apply_forget("hide", [claim.id], [], "2026-07-09")
            return result

        monkeypatch.setattr(fact_ranking, "focus_facts", forget_in_flight)
        _, cards, _ = read(m, TOPIC)
        assert claim.id not in {c.id for c in cards}
        assert len(cards) == len(initial)


def test_opt_in_rejects_dense_ids_not_in_the_visibility_projection():
    from systems.retrieval import hybrid_retrieve

    with memory() as m:
        a, b = relation()
        seed(m, [a, b])
        m.store.apply_forget("hide", [b.id], [], "2026-07-05")

        class Stale:
            def search(self, query, allowed, k):
                assert b.id not in allowed
                return [(b.id, 0.96)]

        ev = hybrid_retrieve(m.store, Stale(), RELATION, None, structured_retrieval=True)
        assert b.id not in {c.id for c in ev.cards}
        assert ev.cos_top == 0


def test_prefer_a_populated_field_to_an_unanswered_question_without_changing_roles():
    root = event("north", 1, "工厂", "翠峰 — 有三条生产线", reply=True)
    item = event("north", 3, "原料采购", "硅片 — 天南科技", reply=True)
    asking = event("north", 4, "硅片", "含税单价询问")
    value = "硅片 | 含税单价=24.80元 | 备注=按合同执行"
    ack = MemoryCard(kind="atom", atom_kind="opinion", predicate="confirmed_cost", value=value,
                     content="confirmed_cost: " + value, session_id="north", turn_start=6, turn_end=6)
    q = "你说到翠峰的那段交流中，原料采购的含税单价是多少？"
    path = select_linked(q, [root, item, asking], [root, item, asking, ack], limit=3)
    assert [c.id for c in path.cards] == [root.id, item.id, ack.id]
    assert not path.cards[2].is_assistant_statement
    assert path.cards[2].event is None
    # A legacy note with no field edges must not invent a relation.
    assert select_linked("硅片的含税单价的备注是什么？", [ack], [ack, item], limit=8) is None


def memory(*, active=True, **options):
    from systems.interactive import InteractiveMemory, LLMChoice

    return InteractiveMemory(LLMChoice("mock"), store_path=":memory:",
                             structured_retrieval=active, verify=False, touch_on_answer=False,
                             **options)


def read(m, question, **options):
    return m._select_answer_evidence(question, None, options.pop("valid_at", None),
                                     options.pop("known_at", None), False, **options)


def seed(m, cards):
    for card in cards:
        m.store.add_card(card)


def test_production_route_preserves_timeline_and_citation_data():
    from lmem.memory.input_pipeline import estimate_tokens
    from systems.prompts import evidence_lines

    with memory() as m:
        seed(m, records())
        before = m.store.all_cards()
        _, cards, meta = read(m, PAIR)
        assert meta["fact_route"] == "episode"
        assert meta["evidence_estimated_tokens"] == estimate_tokens("\n".join(evidence_lines(cards)))
        assert [c.dialogue for c in cards] == [1, 1, 2, 2]
        result = m.answer(PAIR)
        # The reader decorates cited facts with provenance after generation.
        assert len(result["evidence"]) == len(cards)
        for i, (card, brief) in enumerate(zip(cards, result["evidence"], strict=True), 1):
            assert not brief.get("source_refs")
            assert {k: v for k, v in brief.items() if k != "source_refs"} == card.brief(i)
        assert before == m.store.all_cards()
        assert not any(hasattr(c, "dialogue") for c in before)


def test_comparison_does_not_survive_partial_budget_or_card_clipping():
    with memory(evidence_tokens=189) as m:
        seed(m, records())
        _, cards, meta = read(m, PAIR)
        assert cards is None and meta["evidence_estimated_tokens"] == 0
        assert meta["evidence_omitted_cards"] == 4
    with memory() as m:
        a, b, c, d = records()
        long = event("south", 7, "标本", "干燥温度 — 18℃", "条件 — " + "不可拆分" * 400, reply=True)
        seed(m, [a, b, c, long])
        assert read(m, PAIR)[1] is None


def test_regular_search_host_and_english_unchanged_by_the_switch():
    with memory() as new, memory(active=False) as old:
        inputs = records() + relation()
        for m in (new, old):
            seed(m, inputs)
        for query in ("What did you recommend for 隐竹?", "What about the first option?",
                      "观鸟节在哪里举办？", "我说过的干燥温度是多少？"):
            _, a, first = read(new, query)
            _, b, second = read(old, query)
            assert a == b and first == second
            assert build_prompt(a or [], query, None) == build_prompt(b or [], query, None)
        assert new.recall_for_host(PAIR) == old.recall_for_host(PAIR)
        assert new.search(RELATION) == old.search(RELATION)


@pytest.mark.parametrize("options", [{"typed_memory": True}, {"adaptive_retrieval": True}])
def test_no_double_routing(options):
    with memory(**options) as m:
        seed(m, records())
        assert not read(m, PAIR)[0].fact_route


def test_bad_flag():
    with pytest.raises(ValueError, match="structured_retrieval"):
        memory(active=1)


@pytest.mark.parametrize("bound", ["valid_at", "known_at"])
def test_time_visibility_is_applied_before_expansion(bound):
    a, b = relation()
    with memory() as m:
        seed(m, [replace(x, observed_at=day, valid_from=day)
                 for x, day in [(a, "2026-02-03"), (b, "2026-02-09")]])
        ev, cards, _ = read(m, RELATION, **{bound: "2026-02-05"})
        assert not ev.fact_route
        assert b.id not in {x.id for x in (cards or [])}
        assert read(m, RELATION, **{bound: "2026-02-10"})[0].fact_route == "relation"


def test_historical_query_keeps_the_previous_and_current_office_evidence():
    early, late = "2025-02-01", "2026-02-01"
    latest = event("stage", 1, "舞蹈节", "协调人=Terry", valid_from=late, observed_at=late)
    previous = event("dance", 1, "舞蹈节", "协调人=Yvonne", observed_at=early, valid_from=early,
                     valid_to=late, superseded_by=latest.id)
    west = event("now", 1, "Terry", "办公城区=西区", valid_from=late, observed_at=late)
    east = event("then", 1, "Yvonne", "办公城区=东区", valid_from=early, observed_at=early)
    q = "以前在2025年提到的舞蹈节的协调人在哪个城区办公？"
    with memory(active=False) as m:
        seed(m, [previous, latest, east, west])
        _, original, _ = read(m, q)
        assert {c.id for c in original} == {previous.id, latest.id, east.id, west.id}
        m.structured_retrieval = True
        ev, chosen, _ = read(m, q)
        assert ev.visibility == "HISTORY" and not ev.fact_route and chosen == original


@pytest.mark.parametrize("ended", ["valid_to", "superseded_by"])
@pytest.mark.parametrize("as_compact", [False, True])
def test_an_office_still_visible_on_the_requested_day_blocks_an_ambiguous_join(ended, as_compact):
    root, office = relation()
    other = event("former", 0, "陈沙", "办公城区=东港区")
    if as_compact:
        other = compact(other)
    other.valid_to = "2026-02-01"
    if ended == "superseded_by":
        other.superseded_by = "future"
    with memory(active=False) as m:
        seed(m, [replace(c, observed_at="2025-01-01", valid_from="2025-01-01") for c in [root, office, other]])
        _, baseline, _ = read(m, RELATION, valid_at="2025-08-01")
        assert {c.id for c in baseline} == {c.id for c in [root, office, other]}
        m.structured_retrieval = True
        ev, chosen, _ = read(m, RELATION, valid_at="2025-08-01")
        assert ev.visibility == "AS_OF" and not ev.fact_route and chosen == baseline
        # The same report cannot block a link once it leaves the date projection.
        ev, chosen, _ = read(m, RELATION, valid_at="2026-02-01")
        assert ev.fact_route == "relation" and [c.id for c in chosen] == [root.id, office.id]


@pytest.mark.parametrize("attribute", ["when", "date", "event_date", "DATE", "时间", "日期", "发生时间"])
@pytest.mark.parametrize("side", [0, 1])
def test_time_fields_are_not_unqualified_relations_even_with_conflicting_anchors(attribute, side):
    for more in [(), ("event_date=2024-01-01",)]:
        cards = relation()
        frame = cards[side].event
        dated = event("dated", 0, frame.focus, frame.arguments[0].render(), attribute + "=2025-06-01", *more)
        for version in (dated, compact(dated)):
            cards[side] = version
            assert select_linked(RELATION, cards, cards, limit=4) is None


@pytest.mark.parametrize("prefix", ["以前提到的", "去年提到的", "2025 年的", "在二〇二三年谈到的", "2025-08-04说的"])
def test_time_bound_question_cannot_establish_a_historical_link_from_only_current_facts(prefix):
    cards = relation()
    assert not select_linked(prefix + RELATION, cards, cards, limit=4)


def test_card_level_event_time_is_a_qualifier_without_a_rendered_when_field():
    a, b = relation()
    b = replace(b, event_time="2026-02", time_precision="month", content=b.content + " [time=2026-02]")
    for c in (b, compact(b)):
        assert not select_linked(RELATION, [a], [a, c], limit=4)


def test_forget_between_selection_and_publication_withholds_whole_pair(monkeypatch):
    from systems import fact_links

    with memory() as m:
        a, b = relation()
        seed(m, [a, b])

        def racing_reader(*args, **kwargs):
            result = select_linked(*args, **kwargs)
            assert result
            m.store.apply_forget("remove", [b.id], [], "2026-07-05")
            return result

        monkeypatch.setattr(fact_links, "select_linked", racing_reader)
        assert read(m, RELATION)[1] is None


@pytest.mark.parametrize("minutes", [0, 30, None])
@pytest.mark.parametrize("states", [True, False])
@pytest.mark.parametrize("kind", ["event", "other"])
@pytest.mark.parametrize("question,details", [
    (RELATION, [("陈沙的办公城区是西溪区。", "陈沙 | 办公城区=西溪区")]),
    ("观鸟节的协调人的工作单位在哪里？", [
        ("陈沙的工作单位是远舟所。", "陈沙 | 工作单位=远舟所"),
        ("远舟所的地址是西溪区。", "远舟所 | 地址=西溪区"),
    ]),
])
def test_live_revisions_conversation_and_no_message_body_reads(minutes, states, kind, question, details):
    import sqlite3

    from lmem.llm.client import Completion, MockBackend
    from lmem.memory.schema import Session, Turn

    class Extract(MockBackend):
        def complete(self, *, schema, task, **kw):
            assert task == "extract"
            result = schema(atoms=[self.atom])
            return Completion(text=result.model_dump_json(), data=result)

    with memory(source_retention_minutes=minutes, backend=Extract(), link_zh_states=states) as m:
        sessions = []
        for i, (text, value) in enumerate([
                ("观鸟节的协调人是陈沙，方案是若兰。", "观鸟节 | 协调人=陈沙 | 方案=若兰"),
                *details], 1):
            m.backend.atom = dict(kind=kind, predicate=f"slot{i}", subject="user", object=value,
                                  date="", quote=text, intent_quote=text, importance=0.65,
                                  scope="project:观鸟节", update_intent="statement")
            session = Session(f"entry{i}", f"2026-08-0{i}", [Turn("user", text)], conversation_id="notes")
            assert m.ingest_session(session)["cards_added"] == 1
            sessions.append(session)

        def no_payload(action, table, column, database, trigger):
            if action == sqlite3.SQLITE_READ and (database == "archive" or table in {
                    "source_messages", "pending_inputs"}):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        m.store.conn.set_authorizer(no_payload)
        try:
            assert read(m, question, conversation_id="other")[1] is None
            _, cards, meta = read(m, question, conversation_id="notes")
            assert meta["fact_route"] == "relation" and len(cards) == len(details) + 1
            assert all((c.event is None) == (kind == "other") for c in cards)
            assert "西溪区" in cards[-1].value
        finally:
            m.store.conn.set_authorizer(None)
        # The message identifier itself does not include the conversation.
        # Recapturing the very same turns must not move their relationships.
        for source in sessions:
            m.capture_source_session(replace(source, conversation_id="other"))
        m.store.conn.set_authorizer(no_payload)
        try:
            for scope in ("other", "notes", ""):
                assert not read(m, question, conversation_id=scope)[1]
        finally:
            m.store.conn.set_authorizer(None)
        # Altering another field of the captured turn still cannot transfer
        # an old card. The incoming message is no longer its cited source.
        for source in sessions:
            m.capture_source_session(replace(source, conversation_id="other",
                                             turns=[Turn("user", "这里是另一件无关的事。")]))
        assert not read(m, question, conversation_id="other")[1]
        for source in sessions:
            m.capture_source_session(source)
        session.turns.append(Turn("assistant", "好的。"))
        m.capture_source_session(session)
        assert read(m, question, conversation_id="notes")[2]["fact_route"] == "relation"
        session.turns[0] = Turn("user", "说错了，这个人不在这边办公。")
        m.capture_source_session(session)
        assert "西溪区" not in str([c.value for c in read(m, question, conversation_id="notes")[1] or []])


@pytest.mark.parametrize("derived", [True, False])
def test_new_message_has_its_own_owner_when_a_session_identifier_is_reused(derived):
    from lmem.memory.grounding import contextual_episodes
    from lmem.memory.schema import Session, Turn
    from systems.fact_sources import current_fact_ids, relabelled_fact_ids

    with memory(source_retention_minutes=0, derived_only=derived) as m:
        cards = []
        for owner, area in [("alpha", "北港"), ("beta", "南岭")]:
            body = f"茶展的场地在{area}。"
            session = Session("reused", "2026-06-13", [Turn("user", body)], owner)
            episodes = contextual_episodes(session)
            m.sources.capture(session, episodes)
            card = event("reused", 0, "茶展", "地点=" + area)
            seed(m, [card])
            start = body.index(area)
            m.sources.record_evidence(card.id, [dict(source_id=episodes[0].spans[0].source_id,
                                                    session_id="reused", start=start, end=start+len(area), quote=area)])
            m.sources.finalize_retention(session)
            cards.append(m.store.get(card.id))
            assert current_fact_ids(m.store, cards, owner, single_message=True) == {card.id}
        assert not current_fact_ids(m.store, cards, "alpha")
        assert current_fact_ids(m.store, cards) == {cards[1].id}
        assert relabelled_fact_ids(m.store, cards) == {cards[0].id}
        assert not m.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()


def chain(name="合唱节", person="顾云", team="鲸湾台", location="新港路71号"):
    return [event("activity", 2, name, "召集人=" + person),
            event("people", 4, person, "合作单位=" + team),
            event("venue", 6, team, "地址=" + location, "开放时长=6小时")]


EXPLICIT = "合唱节的召集人的合作单位的开放时长是多少？"
IMPLICIT = "合唱节的召集人的合作单位在哪里？"


@pytest.mark.parametrize("query", [EXPLICIT, IMPLICIT, IMPLICIT.replace("哪里", "哪儿"), IMPLICIT.replace("哪里", "哪")])
def test_three_hop_evidence_preserves_the_terminal_property(query):
    a, b, c = chain()
    noise = event("noise", 5, "鲸湾", "地址=柳西")
    for cards in [[a, b, c, noise], [noise, c, b, a]]:
        selected = select_linked(query, [noise, a], cards, limit=3)
        assert selected and selected.kind == "relation"
        assert [v.id for v in selected.cards] == [a.id, b.id, c.id]
        assert [v.value for v in selected.cards] == [a.value, b.value, c.value]
        assert not select_linked(query, [a], cards, limit=2)
        for missing in (a, b, c):
            assert not select_linked(query, [a], [v for v in cards if v != missing], limit=3)


def test_identity_and_direct_place_requests_do_not_walk_past_the_answer():
    a, b, c = chain()
    paths = select_linked("合唱节的召集人的合作单位叫什么？", [a], [a, b, c], limit=4)
    assert [v.id for v in paths.cards] == [a.id, b.id]
    direct = event("people", 1, "顾云", "地点=鲸湾台")
    place = select_linked("合唱节的召集人的地点在哪里？", [a], [a, direct, c], limit=4)
    assert [v.id for v in place.cards] == [a.id, direct.id]
    first, district = relation()
    linked = select_linked("观鸟节的协调人的办公城区在哪里？", [first], [district, first], limit=2)
    assert [v.id for v in linked.cards] == [first.id, district.id]


def test_explicit_terminal_property_is_not_replaced_by_a_nearby_location():
    a, b, c = chain()
    field = event("other", 1, "鲸湾台", "卸货地址=石钟路3号")
    result = select_linked("合唱节的召集人的合作单位的卸货地址在哪里？", [a], [a, b, c, field], limit=3)
    assert [v.id for v in result.cards] == [a.id, b.id, field.id]


@pytest.mark.parametrize("label", ["邮箱地址", "收货地址", "注册地址", "家庭住址", "原地址", "邮寄地址", "地址备注"])
def test_generic_location_does_not_expand_an_unrequested_specialized_field(label):
    a, b, _ = chain()
    specialized = event("venue", 1, "鲸湾台", label + "=竹西")
    assert not select_linked(IMPLICIT, [a], [a, b, specialized], limit=4)


@pytest.mark.parametrize("query", [IMPLICIT, EXPLICIT])
def test_no_exclusive_path_for_unsafe_or_incomplete_terminal_records(query):
    a, b, c = chain()
    for bad in (replace(c, subject="assistant"), replace(c, scope="other"),
                replace(c, condition="仅雨天"), replace(c, forgotten_at="2026-10-10"),
                replace(c, corrected_by="replacement"), replace(c, valid_to="2027-01-01"),
                replace(c, assertion_type="assistant_statement")):
        assert not select_linked(query, [a], [a, b, bad], limit=6)
    for extra in (event("elsewhere", 1, "鲸湾台", "地址=竹西", "开放时长=11小时"),
                  event("same", 2, "顾云", "合作单位=石滩"),
                  event("same", 3, "顾云", "合作单位=鲸湾台", "条件=仅雨天")):
        assert not select_linked(query, [a], [a, b, c, extra], limit=6)
    loop = event("people", 1, "顾云", "合作单位=合唱节")
    last = event("where", 4, "合唱节", "地址=石滩", "开放时长=10小时")
    assert not select_linked(query, [a], [a, loop, last], limit=6)


def test_ambiguous_field_segmentation_and_multiple_locations_do_not_force_a_link():
    a, b, c = chain()
    merged = event("other", 2, "顾云", "合作单位的开放时长=2小时")
    assert not select_linked(EXPLICIT, [a], [a, b, c, merged], limit=6)
    second = event("other", 2, "鲸湾台", "地点=中山坊")
    assert not select_linked(IMPLICIT, [a], [a, b, c, second], limit=6)


def test_two_three_hop_requests_require_complete_symmetric_chains():
    first = chain()
    second = chain("春天市集", "丰好", "金山园", "荷泽路17号")
    query = "春天市集和合唱节的召集人的合作单位分别在哪里？"
    pool = first + second
    selected = select_linked(query, [first[0], second[0]], pool, limit=6)
    assert [c.id for c in selected.cards] == [c.id for c in second + first]
    for drop in pool:
        assert not select_linked(query, [first[0], second[0]], [x for x in pool if x != drop], limit=6)
    assert not select_linked(query, [first[0], second[0]], pool, limit=5)


@pytest.mark.parametrize("position", range(3))
def test_forgetting_any_selected_edge_withholds_the_entire_chain(position, monkeypatch):
    from systems import fact_links

    with memory() as m:
        cards = chain()
        seed(m, cards)

        def forget_edge(*args, **kwargs):
            path = select_linked(*args, **kwargs)
            assert len(path.cards) == 3
            m.store.apply_forget("remove", [cards[position].id], [], "2026-07-05")
            return path

        monkeypatch.setattr(fact_links, "select_linked", forget_edge)
        assert read(m, IMPLICIT)[1] is None


def compact(card, **changes):
    return replace(card, event=None, atom_kind="other", predicate="record", **changes)


@pytest.mark.parametrize("mask", range(1, 8))
def test_compact_named_fields_join_typed_events_without_changing_the_cited_card(mask):
    cards = [compact(x) if mask & (1 << i) else x for i, x in enumerate(chain())]
    with memory() as m:
        seed(m, cards)
        before = [asdict(c) for c in m.store.all_cards()]
        _, selected, meta = read(m, EXPLICIT)
        assert meta["fact_route"] == "relation"
        assert [c.id for c in selected] == [c.id for c in cards]
        assert [c.event for c in selected] == [c.event for c in cards]
        assert [c.brief() for c in selected] == [c.brief() for c in cards]
        assert [asdict(c) for c in m.store.all_cards()] == before


@pytest.mark.parametrize("changes", [
    dict(atom_kind=""), dict(atom_kind="opinion"), dict(atom_kind="preference"), dict(kind="profile"),
    dict(kind="note"), dict(condition="待审批"), dict(subject="assistant"), dict(scope="family"),
    dict(predicate="salary"), dict(predicate="assistant_reply"), dict(assertion_type="plan"),
    dict(assertion_type="assistant_statement"), dict(atom_kind="event"),
])
def test_compact_query_never_reinterprets_a_different_record_type(changes):
    root, b = relation()
    first = replace(compact(root), **changes)
    first.content = f"{first.predicate}: {first.value}"
    assert not select_linked(RELATION, [first], [first, b], limit=3)


@pytest.mark.parametrize("value", [
    "观鸟节的协调人是陈沙", "观鸟节 | 协调人=陈沙 | 未最终核实", "观鸟节 | 协调人=陈沙 | 条件=临时",
    "观鸟节 | 协调人=陈沙 | 时间=2025年", "观鸟节 | 协调人=陈沙 | 状态=待核实",
    "观鸟节 | 协调人=陈沙 | 协调人=贾新", "观鸟节 | 协调人 = 陈沙",
    "观鸟节 | 协调人=陈沙 | 说明=并未确定", "观鸟节 | 协调人=陈沙 | 方案=不确定",
])
def test_compact_report_requires_clean_fields_and_preserved_qualifiers(value):
    root, b = relation()
    a = compact(root, value=value, content="record: " + value)
    assert not select_linked(RELATION, [a], [a, b], limit=4)


def test_conflict_between_compact_and_explicit_reports_is_not_a_unique_edge():
    a, b = relation()
    other = compact(event("other", 2, "观鸟节", "协调人=小虹"))
    assert not select_linked(RELATION, [a], [a, b, other], limit=3)
    assert not select_linked(RELATION, [a], [a, b, compact(b, id="another")], limit=3)


def test_compact_selection_requires_consistency_with_the_structured_payload():
    a, b = relation()
    for suffix in ("。", " [scope=other]", " [status=plan]", " | 没确认", " [condition=仅昨天]"):
        broken = compact(a, content=a.content + suffix)
        assert not select_linked(RELATION, [broken], [broken, b], limit=4)
    actual = compact(a, content=a.content + " [time=unknown]")
    assert select_linked(RELATION, [actual], [actual, b], limit=4)


@pytest.mark.parametrize("as_compact", [False, True])
@pytest.mark.parametrize("slot", [0, 1, 2])
@pytest.mark.parametrize("annotation", [
    "人事=已撤回", "任命=未最终核实", "资格=已取消", "来源=传言", "说明=仅供参考",
    "承诺=尚待确认", "approval=unverified", "assignment=withdrawn",
])
def test_provisional_relationship_is_not_promoted_or_hidden_during_conflict_checks(as_compact, slot, annotation):
    originals = chain()
    frame = originals[slot].event
    fields = [arg.render() for arg in frame.arguments]
    uncertain = event("other", 1, frame.focus, *fields, annotation)
    if as_compact:
        uncertain = compact(uncertain)
    cards = list(originals)
    cards[slot] = uncertain
    assert select_linked(EXPLICIT, cards, cards, limit=6) is None
    # A visible competing record with an explicit caveat also makes the
    # attribute ambiguous. It must not disappear during compact decoding.
    assert select_linked(EXPLICIT, originals, [*originals, uncertain], limit=6) is None


@pytest.mark.parametrize("scope", ["hypothetical", "fiction", "", None, "project:", "project:   "])
@pytest.mark.parametrize("as_compact", [False, True])
def test_same_unrecognized_scope_on_every_edge_is_not_evidence_of_a_shared_project(scope, as_compact):
    from lmem.memory.facts import fact_text

    cards = []
    for original in relation():
        value = original.value
        text = fact_text(dict(object=value, scope=scope, predicate="record"))
        card = replace(original, scope=scope, predicate="record", content=text)
        cards.append(compact(card) if as_compact else card)
    assert select_linked(RELATION, cards, cards, limit=4) is None


@pytest.mark.parametrize("subject", ["assistant", "Assistant", " ａｓｓｉｓｔａｎｔ ", " ", ""])
def test_an_unidentified_or_assistant_subject_cannot_confirm_both_halves(subject):
    cards = [replace(c, subject=subject) for c in relation()]
    assert select_linked(RELATION, cards, cards, limit=4) is None


@pytest.mark.parametrize("question", [
    "北岸两家门店的退票条件有何不同？", "云门 AB-3 和 ＡＢ.３ 各有几台？",
    "长青工作室的 QZ_58 型灯具每晚 15.75 元吗？", "多少千克和 kg？", "深圳 ㈱ ㌔ Ⅲ",
    "".join(chr(0x4e00 + n) for n in range(450)),
])
def test_query_matching_agrees_with_expanding_all_card_terms(question):
    from systems.fact_ranking import _features, _focus, _HAN, _matches

    query = _focus(question)
    han = {t for t in query if _HAN.match(t)}
    for value in (
        "北岸门店可退票，退票条件变更。", "北 岸 | 门 店 | 退，票条件", "", "一丁丂",
        "云门 AB-30 台，设备为 AB.3", "长青 QZ_580 需 15.750 元", "ＡＢ－３ 与 AB.３",
        "深圳株式会社 | 灯具=QZ_58 | 每晚=15.75元 | 单位=ＫＧ", question,
    ):
        assert _matches(value, han, query - han) == query & _features(value)


def test_neighbor_frequency_uses_all_admitted_cards_but_only_terms_shared_with_a_root():
    from systems.fact_ranking import _neighbors

    cards = [event(str(i), 0, "会馆", "值=待补") for i in range(6)]
    labels = ["松涧 长河", "松涧 雨林", "长河 雨林", "长河", "长河", "松涧"]
    texts = {c.id: s for c, s in zip(cards, labels, strict=True)}
    boosts = _neighbors(cards[:1], cards, texts, set(), lambda c: 1.0)
    # 长河 occurs four times and is too common. 雨林 occurs twice but
    # only outside the roots. A single shared pair contributes 0.12.
    assert dict(boosts) == {cards[1].id: 0.12, cards[5].id: 0.12}
    assert not _neighbors(cards[:1], cards, texts, {"松涧"}, lambda c: 1.0)


@pytest.mark.parametrize("question", [
    "In 北京大学第一附属医院, where was my appointment?",
    "After visiting 北京大学第一附属医院 what did I buy?",
    "北京大学第一附属医院 — has it moved?",
    "I visited 北京大学第一附属医院. How did I get there?",
    "About 北京大学第一附属医院，what’s the charge?",
    "我之前提过医院。\nFor 北京大学第一附属医院, when did I visit?",
])
def test_english_question_after_a_long_chinese_name_keeps_ordinary_retrieval(question):
    from systems.fact_links import chinese_request

    with memory(source_retention_minutes=0, source_recall=False) as m:
        deck = [event(str(i), 0, "北京大学第一附属医院" if i % 2 else "工作日记", f"地址=办公区{i}")
                for i in range(60)]
        seed(m, deck)
        # A pure fact export has no conversation labels. The optional scoped
        # route would drop the whole ordinary English result here.
        active, cards, meta = read(m, question, conversation_id="today")
        m.structured_retrieval = False
        base, ordinary, details = read(m, question, conversation_id="today")
        assert len(base.cards) == 24
        assert ordinary and cards == ordinary and active.cards == base.cards
        assert meta == details and not active.fact_route and not chinese_request(question)


@pytest.mark.parametrize("question", [
    "在青年艺术发展基金会，WHO-927 表格交给谁？",
    "在海洋科学中心，IS-041 型号多少钱？",
    "青年艺术发展基金会，Where Is My Mind 这本书是哪年出的？",
    "海洋科学中心，DO NOT DISTURB 指示牌要几个？",
    "What did we talk about?\n青年艺术发展基金会，展厅里有几盏灯？",
    "比较中央剧院的设备 QZ.WHO 和 QZ_WHAT",
])
def test_english_words_in_titles_or_identifiers_do_not_override_chinese_question(question):
    from systems.fact_links import chinese_request

    assert chinese_request(question)


def declining_memory(calls, **options):
    from lmem.llm.client import Completion, MockBackend
    from systems.interactive import InteractiveMemory, LLMChoice
    from systems.runner import ABSTAIN

    class Decline(MockBackend):
        def complete(self, *, schema, extra, user, **kwargs):
            calls.append((extra["reader_stage"], user))
            answer = schema(answer=ABSTAIN, abstained=True)
            return Completion(text=answer.model_dump_json(), data=answer, usage={"completion_tokens": 20})

    # The mock protocol itself suppresses retries. Exercise the real policy
    # with a local backend and enough budget for a second request.
    choice = LLMChoice(protocol="openai", model="test", api_key="placeholder")
    return InteractiveMemory(choice, backend=Decline(), verify=False, source_excerpts=False,
                             touch_on_answer=False, store_path=":memory:", **options)


@pytest.mark.parametrize("prefix", ["Will", "Might", "Shall", "Must", "Won’t"])
def test_english_auxiliary_with_a_han_title_keeps_the_clipped_answer_and_retry(prefix):
    q = f"{prefix} 北京大学第三医院 reopen by June?"
    actual = event("notice", 0, "北京大学第三医院", "Operations resume — May 20", reply=True)
    answer = replace(actual, predicate="reopen", content="reopen: " + actual.value)
    others = [event(f"other-{i}", 0, "北京大学第三医院",
                    ("June payment" if i < 4 else "Quarterly dues") + f" — ${i + 100}", reply=True)
              for i in range(58)]
    calls = []
    with declining_memory(calls, source_recall=False, source_retention_minutes=0, evidence_tokens=160) as m:
        seed(m, [answer, *others])
        base, ordinary, baseline = read(m, q)
        assert ordinary and "Operations resume — May 20" in build_prompt(ordinary, q, None)
        assert m.answer(q)["meta"]["retried"] and len(calls) == 2
        initial = list(calls)
        calls.clear()
        m.structured_retrieval = True
        active, chosen, meta = read(m, q)
        assert not active.fact_route and active.cards == base.cards
        assert meta == baseline and chosen == ordinary
        assert build_prompt(chosen, q, None) == build_prompt(ordinary, q, None)
        assert m.answer(q)["meta"]["retried"] and calls == initial


@pytest.mark.parametrize("question", [
    "Will Smith 是哪一年到音乐节演出的？",
    "May 在长青工作室负责什么？",
    "IS-041 型号在海洋科学中心卖多少钱？",
    "Will the shop open?\n谈到隐竹时，你还建议用什么干燥温度？",
])
def test_english_name_or_device_at_the_start_of_a_chinese_question(question):
    from systems.fact_links import chinese_request

    assert chinese_request(question)


@pytest.mark.parametrize("retention", [0, 30, None])
@pytest.mark.parametrize("allow_recall", [True, False, None])
@pytest.mark.parametrize("route", ["relation", "episode", "focus"])
def test_abstention_on_structured_evidence_does_not_fetch_text_or_resubmit_a_partial_packet(
        monkeypatch, retention, allow_recall, route):
    from systems.runner import ABSTAIN

    calls = []

    def unexpected(*args, **kwargs):
        pytest.fail("Structured selection must not escalate to the source archive")

    if route == "focus":
        claim, rest = crowded()
        question, deck = TOPIC, [claim, *rest]
    else:
        question, deck = (EXPLICIT, chain()) if route == "relation" else (PAIR, records())
    with declining_memory(calls, structured_retrieval=True, source_recall=True,
                          source_retention_minutes=retention) as m:
        seed(m, deck)
        monkeypatch.setattr(m, "_recall_detail", unexpected)
        monkeypatch.setattr(m.sources, "recallable_content", unexpected)
        result = m.answer(question, use_source_recall=allow_recall)
        assert result["meta"]["fact_route"] == route
        assert result["answer"] == ABSTAIN and len(calls) == 1
        assert not result["meta"].get("retried") and not result["meta"].get("source_recall_attempted")
