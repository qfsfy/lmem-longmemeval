"""On-demand assistant fields must survive zero retention without bypassing grounding."""
from dataclasses import replace
import json
import re

import pytest

from lmem.llm.client import Completion, MockBackend
from lmem.memory.fact_context import recent_facts
from lmem.memory.schema import MemoryCard, Session, Turn
from lmem.memory.sources import SourceRevisionChanged
from systems.interactive import InteractiveMemory, LLMChoice
from systems.zh_recovery import Detail, Details, _field

TEXT = "月台票成人每张18.5元。儿童票每张九元。"
SOURCE = Session("s", "2026-03-02", [
    Turn("user", "查一下月台票，不用记这段私人备注。"),
    Turn("assistant", TEXT),
    Turn("user", "还得再想一想。"),
], conversation_id="here")
PRICE = dict(id=0, name="成人", attribute="单价", value="18.5元", limits=["每张"])
CHILD = dict(id=1, name="儿童票", attribute="单价", value="九元", limits=["每张"])


class Assistant(MockBackend):
    def __init__(self, rows=(PRICE, CHILD), finish="stop", items=None):
        self.rows = list(rows)
        self.finish = finish
        self.items = items
        self.requests = []
        self.interrupt = lambda _: None

    def complete(self, *, schema, **kw):
        assert kw["task"] == "extract"
        self.requests.append(kw)
        self.interrupt(schema)
        if schema is Details:
            data = schema(rows=self.rows)
            return Completion(text=data.model_dump_json(), data=data, finish_reason=self.finish)
        size = len(re.findall(r" id=T[0-9]+\]", kw["user"]))
        replies = [
            dict(turn=i, topic="票种", items=self.items or [t["content"]], quote=t["content"][:3])
            for i, t in enumerate(kw["extra"]["turns"][-size:]) if t["role"] == "assistant"
        ]
        data = schema(atoms=[], replies=replies)
        return Completion(text=data.model_dump_json(), data=data)


def memory(backend, *, on=True, minutes=0, **kw):
    return InteractiveMemory(LLMChoice("mock"), store_path=":memory:", backend=backend,
                             source_retention_minutes=minutes, source_recall=False,
                             recover_zh_replies=on, **kw)


@pytest.mark.parametrize("derived_only", [False, True])
def test_provenance_without_persisting_message(derived_only):
    backend = Assistant()
    with memory(backend, derived_only=derived_only) as m:
        result = m.ingest_session(SOURCE)
        assert result["atoms_accounted"] == result["atoms_extracted"] == 2
        assert result["atoms_skipped_source_copy"] == result["input"]["recovered_replies"] == 1
        assert result["input"]["model_calls"] == len(backend.requests) == 2
        extra = backend.requests[-1]
        assert extra["fast_fail"] and extra["max_tokens"] <= 1280 and "extra" not in extra
        assert json.loads(extra["user"]) == [{"id": 0, "text": "月台票成人每张18.5元"},
                                              {"id": 1, "text": "儿童票每张九元"}]
        card, = m.store.all_cards()
        assert card.assertion_type == "assistant_statement" and card.subject == "assistant"
        assert card.turn_start == card.turn_end == 1 and not card.event.items
        assert {"18.5元", "九元"} == {f.value for f in card.event.arguments}
        assert all("每张" in f.role for f in card.event.arguments)
        assert all(q not in str(card.to_row()) for q in TEXT.rstrip("。").split("。"))
        refs = m.sources.reference_locations(card.id)
        assert len(refs) == 2
        assert all(ref["role"] == "assistant" and ref["turn_index"] == 1 for ref in refs)
        assert not m.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()
        assert not m.store.conn.execute("SELECT 1 FROM pending_inputs WHERE quote<>''").fetchone()
        assert TEXT not in str(result)


@pytest.mark.parametrize("text", [
    "This is an individual comparison of two sizes of cabin for our winter break.",
    "受付時間はこちらのページで確認できます。",
    "訂單：驗證碼123456，密码不会公开，请妥善保管。",
    "一号是大包，二号是小包，具体数字在 https://shop.invalid",
    "1. 北厅需要三十元的订金。2. 东厅需要四十。",
    "普通票价格是否确定为十五元？",
    "短语" * 200,
])
def test_other_languages_sensitive_lists_questions_and_long_turns_skip(text):
    backend = Assistant()
    with memory(backend) as m:
        m.ingest_session(replace(SOURCE, turns=[Turn("assistant", text)]))
        assert len(backend.requests) == 1


@pytest.mark.parametrize("options", [{"on": False}, {"detailed_events": True}])
def test_not_implicitly_enabled_or_stacked(options):
    backend = Assistant()
    with memory(backend, **options) as m:
        m.ingest_session(SOURCE)
        assert len(backend.requests) == 1


def test_not_triggered_by_admissible_or_salvaged_digest():
    for items in [["月台票：两档"], ["月台票：两档", TEXT]]:
        backend = Assistant(items=items)
        with memory(backend) as m:
            m.ingest_session(SOURCE)
            assert len(backend.requests) == 1
            assert m.store.all_cards()


def test_one_call_for_at_most_three_blocked_turns():
    backend = Assistant(rows=[])
    source = replace(SOURCE, turns=[Turn("assistant", TEXT + f"本期批次为{i}。") for i in range(5)])
    with memory(backend) as m:
        result = m.ingest_session(source)
        assert result["input"]["reply_recovery_turns"] == 3
        assert len(backend.requests) == 2 and not m.store.all_cards()


@pytest.mark.parametrize("edits", [
    dict(id=-1), dict(id=1), dict(id=12), dict(name="儿童票"),
    dict(value="8.5元"), dict(value="5元"), dict(attribute="每人只要1元"),
    dict(value="17.5元"), dict(name="候车室"), dict(value="18.5"),
    dict(limits=["每张", "周五"]), dict(value="每张18.5元", name="每张"), dict(value="成人每张18.5元"),
    dict(name="儿童票", id=4), dict(value="18.5元", name="未知商家"),
])
def test_fabricated_or_incomplete_claim_does_not_land(edits):
    with memory(Assistant(rows=[dict(PRICE, **edits)])) as m:
        result = m.ingest_session(SOURCE)
        assert result["input"]["recovered_replies"] == 0
        assert not m.store.all_cards()


@pytest.mark.parametrize("text,value", [
    ("预计需要三十五分钟", "五分钟"), ("用时约35分钟", "35分钟"),
    ("不含餐费二十元", "二十元"), ("报价含税1,500元", "500元"),
    ("总价22.5万元", "22.5"), ("最低气温为-3℃", "3℃"),
    ("施工窗口是10:15到11:30", "15"), ("合计费用为28元", "28"),
    ("初次报价为25至35元", "35元"), ("月卡最高是58元", "58元"),
    ("上门时间是周四", "四"), ("交货日在3月17日", "17日"),
    ("面试定在6月20日下午3点", "3点"), ("单价为40元/人", "40元"),
    ("A店15元，B店50元", "15元，B店50元"),
    ("耗时三十五分钟", "三十五分"), ("保修期三个月", "三个"),
    ("折扣为百分之十五", "十五"), ("补贴比例为三分之二", "二"),
    ("活动是上午八点半", "上午八点"), ("开始时间为九点一刻", "九点"),
    ("全程一小时三十分", "一小时"), ("每箱24罐", "24"),
    ("人数为三十人以内", "三十人"), ("面试定在下周三", "周三"),
    ("报价30多万元", "30"), ("净重7斤8两", "7斤"),
    ("票价30元，不含往返", "30元"), ("费用是每晚350元起", "350元"),
])
def test_whole_quantities_only(text, value):
    assert _field(Detail(id=0, name="", attribute="内容", value=value, limits=[]), text) is None


@pytest.mark.parametrize("value", [
    "三十五分钟", "三个月", "百分之十五", "三分之二", "上午八点半", "九点一刻",
    "一小时三十分", "下周三", "30多万元", "7斤8两", "两千平方米", "32摄氏度",
])
def test_intact_compound_quantity_is_supported(value):
    row = Detail(id=0, name="", attribute="内容", value=value, limits=[])
    assert _field(row, "完整信息为" + value).value == value


@pytest.mark.parametrize("failure", ["timeout", "length", "malformed", "budget"])
def test_recovery_does_not_change_primary_status_or_trigger_fallback(failure, monkeypatch):
    backend = Assistant(finish="length" if failure == "length" else "stop")
    if failure == "timeout":
        def interrupt(schema):
            if schema is Details:
                raise TimeoutError(TEXT)
        backend.interrupt = interrupt
    elif failure == "malformed":
        backend.rows = [dict(PRICE, id=True)]
    elif failure == "budget":
        monkeypatch.setattr("systems.zh_recovery.remaining_request_budget", lambda _: 0.1)
    with memory(backend) as m:
        result = m.ingest_session(SOURCE)
        assert result["extract_status"] == "ok" and not result["degraded_to"]
        assert len(backend.requests) == (1 if failure == "budget" else 2)
        assert not m.store.all_cards() and TEXT not in str(result)


@pytest.mark.parametrize("moment", ["before", "during"])
def test_revalidate_retention_before_both_call_and_publish(moment):
    backend = Assistant()
    with memory(backend, minutes=30) as m:
        def expire(schema):
            if (schema is Details) == (moment == "during"):
                with m.store.write_connection():
                    m.store.conn.execute("UPDATE archive.source_retention SET expires_at=0")
                m.sources.expire_due()
        backend.interrupt = expire
        result = m.ingest_session(SOURCE)
        assert len(backend.requests) == (2 if moment == "during" else 1)
        assert not m.store.all_cards()
        assert result["atoms_extracted"] == result["atoms_accounted"]


def test_changed_revision_during_call_cannot_be_published():
    backend = Assistant()
    with memory(backend, minutes=30) as m:
        def interrupt(schema):
            if schema is Details:
                m.capture_source_session(replace(SOURCE, turns=[Turn("assistant", "新修订")]))
        backend.interrupt = interrupt
        with pytest.raises(SourceRevisionChanged):
            m.ingest_session(SOURCE)
        assert not m.store.all_cards()


def test_soft_forget_blocks_a_second_extraction_and_purge_blocks_replay():
    backend = Assistant()
    with memory(backend, minutes=30) as m:
        m.ingest_session(SOURCE)
        card, = m.store.all_cards()
        m.store.apply_forget("hide", [card.id], [], SOURCE.date)
        backend.requests.clear()
        result = m.ingest_session(SOURCE)
        assert len(backend.requests) == 1 and result["cards_added"] == 0
        m.sources.purge_session("s", preview=False)
        assert m.ingest_session(SOURCE)["extract_status"] == "purged"
        assert len(backend.requests) == 1


@pytest.mark.parametrize("minutes", [0, 30, None])
def test_live_or_expired_replay_never_pays_twice_for_a_stored_reply(minutes):
    backend = Assistant()
    with memory(backend, minutes=minutes) as m:
        assert m.ingest_session(SOURCE)["input"]["recovered_replies"] == 1
        assert m.ingest_session(SOURCE)["cards_added"] == 0
        assert len(backend.requests) == 3


def test_full_store_does_not_evict_the_existing_fact():
    backend = Assistant()
    with memory(backend, capacity=1) as m:
        m.ingest_session(SOURCE)
        existing, = m.store.all_cards()
        other = replace(SOURCE, session_id="second")
        result = m.ingest_session(other)
        assert result["cards_evicted"] == result["cards_added"] == 0
        assert result["input"].get("reply_recovery_calls", 0) == 0
        assert len(backend.requests) == 3
        assert result["atoms_accounted"] == result["atoms_extracted"]
        assert [c.id for c in m.store.all_cards()] == [existing.id]


@pytest.mark.parametrize("keep_recovery", [True, False])
def test_later_primary_facts_take_capacity_back_from_details(keep_recovery):
    with memory(Assistant(), capacity=1) as m:
        m.ingest_session(SOURCE)
        detail, = m.store.all_cards()
        assert detail.is_reply_detail
        m.recover_zh_replies = keep_recovery
        m.store.touch([detail.id], "2026-03-03")
        later = Session("later", "2026-03-03", [Turn("user", "我平时比较喜欢泡红茶喝。")])
        claim = dict(kind="preference", predicate="tea", subject="user", object="红茶",
                     importance=0.15, date="", scope="personal")
        outcome = m.atoms.add_atom_with_status(claim, later)
        kept, = m.store.all_cards()
        assert outcome["cards_evicted"] == 1
        assert kept.value == "红茶" and not kept.is_reply_detail


def test_primary_fact_cannot_be_deduplicated_into_a_hidden_detail():
    with memory(Assistant(), capacity=1) as m:
        m.ingest_session(SOURCE)
        detail, = m.store.all_cards()
        claim = dict(kind="event", predicate=detail.predicate, subject="assistant",
                     assertion_type="assistant_statement", object=detail.value, _event=detail.event.as_dict(),
                     importance=0.8, date="", scope=detail.scope, turn_start=1, turn_end=1)
        m.recover_zh_replies = False
        first = m.atoms.add_atom_with_status(claim, SOURCE)
        primary, = m.store.all_cards()
        assert not primary.is_reply_detail and primary.value == detail.value
        assert first["card_id"] == primary.id
        assert m.atoms.add_atom_with_status(claim, SOURCE)["status"] == "deduped"
        assert "九元" in str(m.search("儿童票"))


def _packet(m, text, *, conversation=""):
    ev, selected, _ = m._select_answer_evidence(text, None, None, None, False,
                                               conversation_id=conversation)
    return ev, selected or []


@pytest.mark.parametrize("minutes", [0, 30, None])
def test_only_named_details_are_visible_to_the_reader(minutes):
    with memory(Assistant(), minutes=minutes) as m:
        m.ingest_session(SOURCE)
        card, = m.store.all_cards()
        assert card.is_reply_detail
        assert not recent_facts(m.store, Session("next", "2026-03-03", [Turn("user", "第二个呢？")],
                                                conversation_id="here"))
        assert not m.recall_for_host("你上次给过哪些时间安排？")
        assert not _packet(m, "儿童票的价格", conversation="another")[1]
        assert not _packet(m, "你刚才说的第二个儿童票选项呢？", conversation="here")[1]
        ev, hits = _packet(m, "儿童票的价格", conversation="here")
        assert len(ev.reply_details) == len(hits) == 1
        assert hits[0].id == card.id and hits[0].value == hits[0].event.render()
        for text in (hits[0].content, str(m.recall_for_host("儿童票每张多少钱")), str(m.search("儿童票"))):
            assert "九元" in text and "每张" in text and "18.5元" not in text
        assert m.store.get(card.id) == replace(card, retrieval_count=card.retrieval_count + 1)
        assert not m.search("儿童票", valid_at="2026-02-01", known_at="2026-02-01")
        m.store.apply_forget("redact", [card.id], [], "2026-03-08")
        assert not m.search("儿童票") and not m.recall_for_host("儿童票")


def test_revised_turn_cannot_be_recalled_by_the_old_name():
    with memory(Assistant()) as m:
        m.ingest_session(SOURCE)
        assert m.recall_for_host("儿童票")
        changed = replace(SOURCE, turns=[Turn("user", "新的问题"), Turn("assistant", "新的回复。")])
        m.capture_source_session(changed)
        assert not m.recall_for_host("儿童票")
        assert not m.search("儿童票")


def test_supplements_cannot_change_ordinary_ranking_or_steal_its_budget():
    with memory(Assistant()) as m:
        for n, value in enumerate(["城北有家儿童票务站", "儿童剧演出时间为周二", "票价表本周更新", "公交卡"]):
            m.store.add_card(MemoryCard(kind="atom", id=f"c{n}", content=value, value=value,
                                        predicate="notes", session_id=f"x{n}", valid_from="2026-03-02",
                                        observed_at="2026-03-02"))
        def snapshot():
            out = []
            for query in ("成人展览票价", "儿童票的价格", "儿童剧的时间"):
                ev, cs = _packet(m, query)
                out.append((ev.bm25_top, [c.id for c in ev.cards if not c.is_reply_detail],
                            [c.content for c in cs if not c.is_reply_detail]))
            return out
        before = snapshot()
        m.ingest_session(SOURCE)
        assert before == snapshot()
        assert _packet(m, "儿童票的价格")[1][-1].is_reply_detail
        m.evidence_tokens = 80
        assert not any(c.is_reply_detail for c in _packet(m, "儿童票的价格")[1])


def test_disabled_reopen_does_not_replay_supplements(tmp_path):
    path = str(tmp_path / "isolated.sqlite3")
    with InteractiveMemory(LLMChoice("mock"), backend=Assistant(), store_path=path,
                           recover_zh_replies=True, source_retention_minutes=0) as m:
        m.ingest_session(SOURCE)
        assert m.recall_for_host("儿童票")
    with InteractiveMemory(LLMChoice("mock"), backend=Assistant(), store_path=path,
                           source_retention_minutes=0) as m:
        assert not m.recall_for_host("儿童票")
        assert not m.search("儿童票")
        assert m.search("儿童票", include_invalid=True)


@pytest.mark.parametrize("text,name,value", [
    ("甲站收费12元乙站收费18元", "甲站", "18元"),
    ("果茶和花茶分别是15元和20元", "花茶", "15元"),
    ("峰谷各收32元，平原各收55元", "峰谷", "55元"),
    ("中段订票90元，南段订票120元", "南段", "90元"),
])
def test_do_not_pair_names_and_prices_from_different_offers(text, name, value):
    item = Detail(id=0, name=name, attribute="单价", value=value, limits=[])
    assert _field(item, text) is None


def test_foreign_history_is_never_sent_to_the_supplement():
    backend = Assistant()
    with memory(backend, minutes=30) as m:
        old = Session("other", "2026-03-01", [Turn("assistant", "隔壁店的报价每张30元。")],
                      conversation_id="here")
        m.capture_source_session(old)
        m.ingest_session(SOURCE)
        assert len(backend.requests) == 2
        assert old.turns[0].content in backend.requests[0]["user"]
        assert json.loads(backend.requests[-1]["user"]) == [{"id": 0, "text": "月台票成人每张18.5元"},
                                              {"id": 1, "text": "儿童票每张九元"}]


def test_flag_must_be_explicit():
    with pytest.raises(ValueError, match="recover_zh_replies"):
        memory(Assistant(), on="false")


def test_second_reading_must_not_extend_name_into_verb():
    text = "青玉售五十元。详细报价和退货方式将在发货当天通过快递通知单告知。"
    row = dict(id=0, name="青玉售", attribute="单价", value="五十元", limits=[])
    backend = Assistant(rows=[row], items=["青玉 | 单价=五十元 | " + text.split("。")[1]])
    with memory(backend) as m:
        result = m.ingest_session(replace(SOURCE, turns=[Turn("assistant", text)]))
        assert result["input"]["reply_recovery_calls"] == 1
        assert result["input"]["recovered_replies"] == 0
        assert not m.store.all_cards()


def test_subsequent_subject_cannot_own_a_preceding_amount():
    row = Detail(id=0, name="火车", attribute="单价", value="四元", limits=[])
    for joiner in ("", "、", "，", "。"):
        assert _field(row, "轮渡四元" + joiner + "火车九元") is None


def test_repeated_text_is_not_a_unique_turn_anchor():
    backend = Assistant()
    with memory(backend) as m:
        m.ingest_session(replace(SOURCE, turns=[Turn("assistant", TEXT)] * 2))
        assert len(backend.requests) == 1
        assert not m.store.all_cards()


@pytest.mark.parametrize("text,value", [
    ("秋卡比春卡贵25元", "25元"), ("秋卡与春卡共需25元", "25元"),
    ("秋卡费用低于25元", "25元"), ("秋卡距离20千米", "20千米"),
    ("秋卡门票25.8美元", "25.8"), ("秋卡价格GBP30", "30"),
    ("秋卡每月减免25元", "25元"), ("秋卡原价128元现价98元", "128元"),
    ("秋卡周末门票十五元", "十五元"), ("平日秋卡售价25元", "25元"),
    ("秋卡每盒特价5元", "5元"), ("秋卡9元一套", "9元"),
])
def test_recovered_amount_does_not_become_an_unqualified_price(text, value):
    row = dict(id=0, name="秋卡", attribute="价格", value=value, limits=[])
    full = text + "。具体信息还可以到接待服务窗口核实。"
    with memory(Assistant(rows=[row])) as m:
        result = m.ingest_session(replace(SOURCE, turns=[Turn("assistant", full)]))
        assert result["input"]["reply_recovery_calls"] == 1
        assert result["input"]["recovered_replies"] == 0
        assert not any(c.is_reply_detail for c in m.store.all_cards())


@pytest.mark.parametrize("prefix,value,tail,limits", [
    ("门票低于", "120港币", "", ["低于"]),
    ("学生门票为", "49.8英镑", "", ["学生"]),
    ("标价", "39 EUR", "", []),
    ("收费", "人民币80元", "", []),
    ("周末票价为", "二十五元", "", ["周末"]),
    ("", "9元", "一套", ["一套"]),
    ("", "20元/人", "", []),
])
def test_intact_qualified_price_and_currency(prefix, value, tail, limits):
    row = Detail(id=0, name="南塔", attribute="价格", value=value, limits=limits)
    field = _field(row, "南塔" + prefix + value + tail)
    assert field and field.value == value
    assert all(term in field.role for term in ("南塔", *limits))


@pytest.mark.parametrize("value,tail,limits", [
    ("20 USD", " per day", ["per day"]),
    ("30 EUR", " PER MONTH", ["PER MONTH"]),
    ("USD 35", " for 3 nights", ["for 3 nights"]),
    ("$40", " before tax", ["before tax"]),
    ("22元", " per person before tax", ["per person", "before tax"]),
    ("19 USD", "起", ["起"]),
    ("18 USD", " 起", ["起"]),
])
def test_mixed_measurements_keep_the_entire_basis_or_abstain(value, tail, limits):
    text = "南塔收费" + value + tail
    row = Detail(id=0, name="南塔", attribute="价格", value=value, limits=limits)
    field = _field(row, text)
    assert field and field.value == value and all(term in field.role for term in limits)
    for omitted in limits:
        partial = [term for term in limits if term != omitted]
        assert _field(row.model_copy(update={"limits": partial}), text) is None


@pytest.mark.parametrize("tail,limits", [
    (" per month", ["per"]), (" for 3 nights", ["3 nights"]),
    (" before tax", ["tax"]), (", before tax", []), ("，per day", []),
])
def test_mixed_price_rejects_incomplete_or_detached_conditions(tail, limits):
    row = Detail(id=0, name="南塔", attribute="价格", value="29 USD", limits=limits)
    assert _field(row, "南塔标价29 USD" + tail) is None


@pytest.mark.parametrize("name,amount", [
    ("ABＣ", "3 GB"), ("ＡB-134", "3 ＧＢ"), ("AB", "3 GB"),
])
def test_mixed_identifier_and_unit_are_intact_in_english_followup(name, amount):
    text = f"{name}提供{amount}存储空间，供本次现场活动使用。"
    good = dict(id=0, name=name, attribute="容量", value=amount, limits=[])
    rows = [dict(good, value="3"), good]
    if name != "AB":
        rows.append(dict(good, name=name[:2]))
    with memory(Assistant(rows=rows)) as m:
        m.ingest_session(replace(SOURCE, turns=[Turn("assistant", text)]))
        card, = m.store.all_cards()
        field, = card.event.arguments
        assert field.role == name + "·容量" and field.value == amount
        query = f"What is the capacity of {name}?"
        assert amount in _packet(m, query, conversation="here")[1][0].content
        if name != "AB":
            assert not _packet(m, "What is the capacity of AB?", conversation="here")[1]


def test_rejected_price_does_not_discard_an_independent_valid_price():
    text = "东场比西场多付二十元。北场每人39.6欧元。更多信息可向现场工作人员咨询。"
    rows = [dict(id=0, name="东场", attribute="价格", value="二十元", limits=[]),
            dict(id=1, name="北场", attribute="价格", value="39.6欧元", limits=[])]
    with memory(Assistant(rows=rows)) as m:
        result = m.ingest_session(replace(SOURCE, turns=[Turn("assistant", text)]))
        assert result["input"]["recovered_replies"] == 1
        card, = [c for c in m.store.all_cards() if c.is_reply_detail]
        field, = card.event.arguments
        assert field.value == "39.6欧元" and field.role == "北场·价格（每人）"
        assert "东场" not in str(card.to_row())
        assert not m.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()


@pytest.mark.parametrize("minutes", [0, 30, None])
def test_longer_name_owns_its_own_attributes_without_suppressing_explicit_comparison(minutes):
    text = "观云馆门票每人28元。观云馆东厅门票每人15元。详细规则还可以在售票窗口进一步咨询。"
    rows = [dict(id=i, name=k, attribute="价格", value=v, limits=["每人"])
            for i, (k, v) in enumerate([("观云馆", "28元"), ("观云馆东厅", "15元")])]
    with memory(Assistant(rows=rows), minutes=minutes) as m:
        m.ingest_session(replace(SOURCE, turns=[Turn("assistant", text)]))
        query = "观云馆东厅的门票多少钱？"
        for result in (_packet(m, query, conversation="here")[1], m.search(query), m.recall_for_host(query)):
            assert "15元" in str(result) and "每人" in str(result) and "28元" not in str(result)
        for query in ("比较观云馆和观云馆东厅的门票", "观云馆东厅与观云馆哪个便宜？"):
            hits = str(_packet(m, query)[1])
            assert "15元" in hits and "28元" in hits
        original, = [c for c in m.store.all_cards() if c.is_reply_detail]
        assert len(original.event.arguments) == 2


def _detail_card(*names):
    from lmem.memory.events import Argument, EventFrame

    frame = EventFrame("答复要点", tuple(Argument(k + "·价格（每人）", f"{i + 22}元")
                                      for i, k in enumerate(names)))
    return MemoryCard(id="detail", kind="atom", predicate="assistant_reply", subject="assistant",
                      assertion_type="assistant_statement", atom_kind="reply_detail",
                      session_id="s1", valid_from="2026-02-05", observed_at="2026-02-05", event=frame,
                      content="记录 " + frame.render(), value=frame.render())


@pytest.mark.parametrize("names,query,expected", [
    (("花桥", "花桥站", "新花桥站"), "新花桥站", ["24元"]),
    (("花桥", "花桥站", "新花桥站"), "花桥和新花桥站", ["22元", "24元"]),
    (("东枫林", "枫林苑"), "东枫林苑", []),
    (("东枫林", "枫林苑"), "东枫林苑还是东枫林", ["22元"]),
    (("座位B2", "座位Ｂ２"), "座位B2的价格", []),
    (("北场", "北场座位B2"), "北场座位Ｂ２多少钱？", ["23元"]),
    (("B7馆", "B8馆"), "XB7馆多少钱？", []),
    (("西园", "西园南门"), "西园南门、西园南门", ["23元"]),
])
def test_fact_only_store_only_returns_unambiguous_name_spans(names, query, expected):
    from lmem.memory.store import MemoryStore
    from systems.retrieval import hybrid_retrieve

    with MemoryStore(":memory:") as store:
        card = _detail_card(*names)
        store.add_card(card)
        hits = hybrid_retrieve(store, None, query, None, read_reply_details=True).reply_details
        assert [a.value for c in hits for a in c.event.arguments] == expected
        assert all(c.value == c.event.render() and c.value in c.content for c in hits)
        assert not hybrid_retrieve(store, None, query, None, conversation_id="here",
                                   read_reply_details=True).reply_details
        assert not hybrid_retrieve(store, None, query, None).cards
        assert store.get(card.id) == card


@pytest.mark.parametrize("partial", [
    "CREATE TABLE source_heads(session_id TEXT)",
    "INSERT INTO source_storage_mode VALUES(1, 1)",
    "INSERT INTO source_archive_binding VALUES(1,'missing',1)",
])
def test_a_damaged_repository_is_not_a_standalone_export(partial):
    from lmem.memory.store import MemoryStore
    from systems.zh_recovery import matched_details

    with MemoryStore(":memory:") as store:
        card = _detail_card("东岭")
        store.add_card(card)
        with store.write_connection():
            store.conn.execute(partial)
        assert not matched_details(store, "东岭", [card])


def test_overlapping_names_do_not_allow_picking_between_distinct_cards():
    from lmem.memory.store import MemoryStore
    from systems.zh_recovery import matched_details

    with MemoryStore(":memory:") as store:
        cards = [_detail_card("云山"), replace(_detail_card("云山民宿"), id="another")]
        for card in cards:
            store.add_card(card)
        assert not matched_details(store, "云山民宿", cards)


@pytest.mark.parametrize("minutes", [0, 30, None])
def test_rechecking_a_stale_candidate_requires_only_provenance_and_forget_metadata(minutes):
    import sqlite3

    from systems.zh_recovery import matched_details

    def deny_text(op, table, column, database, trigger):
        if op == sqlite3.SQLITE_READ and (database == "archive" or table in {"source_messages", "pending_inputs"}):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    with memory(Assistant(), minutes=minutes) as m:
        m.ingest_session(SOURCE)
        card, = m.store.all_cards()

        def visible():
            m.store.conn.set_authorizer(deny_text)
            try:
                return matched_details(m.store, "儿童票", [card], "here")
            finally:
                m.store.conn.set_authorizer(None)

        assert visible()
        m.store.apply_forget("hide", [card.id], [], "2026-03-08")
        assert not visible()
        m.store.restore_forget_cards("hide")
        assert visible()
        m.sources.purge_session("s", preview=False)
        assert not visible()


@pytest.mark.parametrize("minutes", [0, 30, None])
def test_reply_detail_cannot_change_conversation_by_relabeling_a_revision(minutes):
    from systems.zh_recovery import matched_details

    with memory(Assistant(), minutes=minutes) as m:
        m.ingest_session(SOURCE)
        card, = m.store.all_cards()
        assert matched_details(m.store, "儿童票", [card], "here")
        m.capture_source_session(replace(SOURCE, conversation_id="away"))
        for scope in ("away", "here", ""):
            assert not matched_details(m.store, "儿童票", [card], scope)
        m.capture_source_session(replace(SOURCE, turns=[*SOURCE.turns, Turn("user", "谢谢。")]))
        assert matched_details(m.store, "儿童票", [card], "here")
        assert not matched_details(m.store, "儿童票", [card], "away")


@pytest.mark.parametrize("options", [{}, {"link_zh_states": True}, {"recover_zh_replies": True}])
def test_supplement_cannot_reopen_another_conversations_source(tmp_path, options):
    class Retrieve(Assistant):
        def complete(self, *, schema, **kw):
            self.requests.append(kw)
            data = schema(atoms=[dict(predicate="paid", object="Atlas", date="", kind="event",
                                      quote="Atlas", importance=.7, action="retrieve")])
            return Completion(text=data.model_dump_json(), data=data)

    path = str(tmp_path / "memory.db")
    opts = dict(store_path=path, source_retention_minutes=30, source_recall=False)
    text = "Atlas票价25元。详情可以向主办方的服务窗口进一步核实。"
    src = replace(SOURCE, turns=[Turn("assistant", text)])
    rows = [dict(id=0, name="Atlas", attribute="价格", value="25元", limits=[])]
    with InteractiveMemory(LLMChoice("mock"), backend=Assistant(rows), recover_zh_replies=True, **opts) as m:
        m.ingest_session(src)
        detail, = m.store.all_cards()
        assert detail.is_reply_detail
    with InteractiveMemory(LLMChoice("mock"), backend=Retrieve(), **opts, **options) as m:
        request = Session("q", "2026-03-03", [Turn("user", "I paid for Atlas at the box office.")],
                          conversation_id="another")
        m.ingest_session(request)
        assert all(text not in call["user"] for call in m.backend.requests)
        assert len(m.backend.requests) == 1
        assert not m.sources.lookup("Atlas", request, card_ids=[detail.id])
        assert m.store.get(detail.id) == detail  # Still manageable and erasable.


def test_supplement_is_excluded_before_lexical_and_dense_history_ranking(monkeypatch):
    with memory(Assistant(), minutes=30) as m:
        m.ingest_session(SOURCE)
        detail, = m.store.all_cards()
        other = MemoryCard(id="other", kind="atom", content="儿童票", valid_from="2026-03-01")
        m.store.add_card(other)
        seen = []
        original = m.store.rank_lexical

        def rank(query, k, by_id):
            seen.append(set(by_id))
            return original(query, k, by_id)

        class Dense:
            def search(self, query, allowed, k):
                seen.append(set(allowed))
                return [(detail.id, 1.0)]

        monkeypatch.setattr(m.store, "rank_lexical", rank)
        request = Session("q", "2026-03-03", [Turn("user", "What was the price?")])
        for index in (None, Dense()):
            assert not m.sources.lookup("儿童票", request, index=index)
        assert seen == [{other.id}] * 3


@pytest.mark.parametrize("minutes", [0, 30, None])
def test_reset_rejects_in_flight_detail_even_when_source_tables_are_empty(minutes):
    from systems.zh_recovery import matched_details

    with memory(Assistant(), minutes=minutes) as m:
        m.ingest_session(SOURCE)
        card, = m.store.all_cards()
        assert matched_details(m.store, "儿童票", [card])
        m.reset()
        assert not matched_details(m.store, "儿童票", [card])


def test_fact_only_export_must_still_own_the_exact_candidate():
    from lmem.memory.store import MemoryStore
    from systems.zh_recovery import matched_details

    with MemoryStore(":memory:") as store:
        card = _detail_card("Atlas")
        assert not matched_details(store, "Atlas", [card])
        store.add_card(card)
        assert matched_details(store, "Atlas", [card])
        for stale in (replace(card, session_id="other"), replace(card, content="old " + card.content),
                      replace(card, observed_at="2026-03-09")):
            assert not matched_details(store, "Atlas", [stale])
        store.apply_forget("erase", [card.id], [], "2026-03-08")
        assert not matched_details(store, "Atlas", [card])


@pytest.mark.parametrize("long_name", ["AB-134", "AB.134", "AB_Alpha", "5-AB", "X－ＡＢ．3"])
def test_english_identifiers_are_checked_before_resolving_card_ambiguity(long_name):
    from lmem.memory.store import MemoryStore
    from systems.retrieval import hybrid_retrieve

    with MemoryStore(":memory:") as store:
        def hits(query):
            return [c.id for c in hybrid_retrieve(store, None, query, None, read_reply_details=True).reply_details]

        store.add_card(_detail_card("AB"))
        question = f"What is the price of {long_name}?"
        assert not hits(question)
        assert hits("Tell me about AB.") == ["detail"]
        assert hits("AB - is it affordable?") == ["detail"]
        store.add_card(replace(_detail_card(long_name), id="long"))
        assert hits(question) == ["long"]
        assert not hits(f"Compare AB and {long_name}")
        assert not hits(f"What about {long_name}.7?")


def test_separate_mentions_of_two_identifiers_on_the_same_card_survive():
    from lmem.memory.store import MemoryStore
    from systems.zh_recovery import matched_details

    with MemoryStore(":memory:") as store:
        card = _detail_card("AB", "AB-134")
        store.add_card(card)
        assert matched_details(store, "Compare AB with AB-134.", [card]) == [card]
        only, = matched_details(store, "How about AB-134?", [card])
        assert [f.value for f in only.event.arguments] == ["23元"]


@pytest.mark.parametrize("condition", [
    "per person", "members only", "for 3 nights", "before tax", "excluding fees",
    "ｐｅｒ ｄａｙ", "ＭＥＭＢＥＲＳ ＯＮＬＹ", "after 6pm", "weekends only",
])
def test_omitted_english_price_conditions_cannot_be_hidden_by_punctuation(condition):
    row = Detail(id=0, name="南塔", attribute="价格", value="29元", limits=[])
    for comma in (" ", "，", ", "):
        for text in ("南塔票价29元" + comma + condition, condition + comma + "南塔票价29元"):
            assert _field(row, text) is None
            kept = _field(row.model_copy(update={"limits": [condition]}), text)
            if comma == " ":
                assert kept and condition in kept.role
            else:
                assert not kept


def test_unrelated_english_context_does_not_replace_a_price_or_link_it_to_a_subject():
    row = Detail(id=0, name="", attribute="价格", value="29元", limits=[])
    text = "南塔提供WiFi票价29元"
    assert _field(row, text).value == "29元"
    assert not _field(row.model_copy(update={"name": "南塔"}), text)
    assert not _field(row, "VIP 票价29元")
