"""Numbered choices in colloquial Chinese, including mismatched measure words."""
import json

import pytest

from lmem.llm.client import Completion, MockBackend
from lmem.memory.fact_context import followup_facts
from lmem.memory.schema import Session, Turn
from systems.evidence import budget_evidence, host_fact, option_hint
from systems.interactive import InteractiveMemory, LLMChoice


CASES = [
    ("家", "住宿", "陶岸酒店 月桂客栈 远山公寓"),
    ("本", "图书", "春天的渡口 南山旧影 风里的船"),
    ("部", "影片", "南风小镇 十月初雨 西北风筝"),
    ("门", "课程", "基础素描 周末水彩 风景写生"),
    ("台", "相机", "星幕微单 远望单反 和风卡片机"),
    ("辆", "新车", "白色轿车 蓝色越野车 绿色旅行车"),
    ("套", "住宅", "花语公寓 河滨小院 星湖别苑"),
    ("件", "上衣", "亚麻衬衫 蓝色卫衣 防风夹克"),
    ("首", "乐曲", "九月的晚霞 青色雨滴 海岛清晨"),
    ("款", "耳机", "清音入耳 山雨头戴 沐光挂耳"),
    ("条", "线路", "沿江骑行 环湖绿道 老城小巷"),
    ("种", "茶叶", "碧螺春 西湖龙井 安吉白茶"),
]


class MissingFollowup(MockBackend):
    def __init__(self, topic, names, atom):
        self.topic, self.names, self.atom = topic, names, atom

    def complete(self, *, task, schema, extra, **kwargs):
        assert task == "extract"
        if extra["turns"][0]["role"] == "assistant":
            # Deliberately out of source order and lengthy enough to exercise clipping.
            items = [self.names[i] + " / " + "简" * 60 for i in (1, 2, 0)]
            reply = dict(turn=0, topic=self.topic, items=items, quote=self.names[0])
            data = schema(atoms=[], replies=[reply])
        else:
            data = schema(atoms=[self.atom] if self.atom else [], replies=[])
        return Completion(data=data, text=data.model_dump_json())


def prior(case=CASES[0], *, atom=None, minutes=0):
    _, topic, labels = case
    names = labels.split()
    listing = topic + "\n" + "\n".join(f"{i+1}. **{n}** — {i+7}分" for i, n in enumerate(names))
    m = InteractiveMemory(LLMChoice("mock"), store_path=":memory:", source_retention_minutes=minutes,
                          source_recall=False, backend=MissingFollowup(topic, names, atom))
    m.ingest_session(Session("prior", "2028-02-25", [Turn("assistant", listing)], conversation_id="topic"))
    c, = m.store.all_cards()
    assert c.event.section_labels == (tuple(names),)
    if minutes == 0:
        assert not m.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()
    return m


def follow(text, conversation="topic"):
    return Session("new", "2028-03-01", [Turn("user", text)], conversation_id=conversation)


def new_cards(m):
    return [c for c in m.store.all_cards() if c.session_id == "new"]


@pytest.mark.parametrize("case", CASES)
def test_measure_word_preserves_original_number_for_write_and_read(case):
    unit, _, labels = case
    target = labels.split()[1]
    with prior(case) as m:
        c, = m.store.all_cards()
        question = f"你刚才推荐的第二{unit}是什么？"
        assert target in option_hint(c, question)
        shown, _ = budget_evidence([c], question, per_card_tokens=235)
        assert len(shown) == 1 and target in shown[0].content and shown[0].content != c.content
        assert target in host_fact(c, question, limit=220)
        m.ingest_session(follow(f"我昨天选了第二{unit}。"))
        card, = new_cards(m)
        assert card.value == target and card.event_time == "2028-02-29"
        assert card.id in m.store.fact_dependents([c.id])


@pytest.mark.parametrize("text,predicate,day", [
    ("我昨天把第二家订了。", "booked", "2028-02-29"),
    ("我昨儿订了第二家。", "booked", "2028-02-29"),
    ("我昨天预订了第二家酒店。", "booked", "2028-02-29"),
    ("我订了第２个。", "booked", ""),
    ("我把第二家选了。", "decision", ""),
    ("我把最后一家选择了。", "decision", ""),
    ("昨儿个我把第二家预订了。", "booked", "2028-02-29"),
])
def test_object_first_booking_stays_bound_to_user_evidence(text, predicate, day):
    with prior() as m:
        c, = m.store.all_cards()
        m.ingest_session(follow(text))
        card, = new_cards(m)
        target = "远山公寓" if "最后" in text else "月桂客栈"
        assert (card.event.focus, card.predicate, card.event_time) == (target, predicate, day)
        assert card.id in m.store.fact_dependents([c.id])
        assert not m.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()


@pytest.mark.parametrize("text", [
    "他昨天把第二家订了。", "我把第二家订了？", "我打算订第二家。", "我没把第二家订了。",
    "我会把第二家订了。", "我差点订了第二家。", "我把第二家和第一家都订了。", "我订了倒数第二家。",
    "我把第二家酒店的车订了。", "我昨天订了第二家餐馆。", "我姐姐把第二家订了。", "我和同学订了第二家。",
    "我把第三家换成了第二家。", "我把第二家订了，但又取消了。", "我把第二家订了……",
    "我选了第二台。", "我买了第二本。", "我选了第二部分。", "我预订了第二场。", "我预订了第二家人的房间。",
])
def test_no_inference_for_wrong_subject_polarity_quantity_or_type(text):
    with prior() as m:
        c, = m.store.all_cards()
        m.ingest_session(follow(text))
        assert not m.store.fact_dependents([c.id])
        assert not ({x.value for x in new_cards(m)} & set(CASES[0][2].split()))


def test_no_incompatible_context_hint_or_clipping_for_ordinary_numbered_nouns():
    with prior(CASES[1]) as m:
        c, = m.store.all_cards()
        context = followup_facts(m.store, follow("我昨天预订了第二家。"))
        assert not any("mentioned_item" in json.loads(line) for _, line in context)
        for question in ("第十二部分讲什么？", "第二本身有什么含义？", "第一家人说什么？", "第二个自然月呢？"):
            assert not option_hint(c, question)
            assert budget_evidence([c], question)[0] == [c]


def test_mixed_names_and_multiple_targets():
    with prior(("台", "相机", "Orbit-X2 银河V3 Cobalt-6")) as m:
        c, = m.store.all_cards()
        hint = option_hint(c, "第一和第三台各多少钱？")
        assert "Orbit-X2" in hint and "Cobalt-6" in hint and "银河V3" not in hint
        assert not budget_evidence([c], "第一和第三台各多少钱？", per_card_tokens=235)[0]
        m.ingest_session(follow("我把第二台买了。"))
        card, = new_cards(m)
        assert card.value == "银河V3"


def test_no_extra_ordinal_card_when_the_model_already_extracted_the_item():
    text = "我昨天预订了第二家。"
    atom = dict(kind="event", predicate="booked_room", object="月桂客栈 | 房间=大床",
                date="2028-02-29", quote=text, antecedents=["F0"], importance=0.7)
    with prior(atom=atom) as m:
        m.ingest_session(follow(text))
        card, = new_cards(m)
        assert "月桂客栈" in card.value and "房间=大床" in card.value


@pytest.mark.parametrize("minutes", [0, 30, None])
@pytest.mark.parametrize("text", ["我昨天把第二家预订了。", "我昨天选了第二家。", "我昨天订了第二本。"])
def test_new_shortcuts_do_not_consult_the_transcript_or_replay_after_erasure(minutes, text, monkeypatch):
    with prior(minutes=minutes) as m:
        monkeypatch.setattr(m.sources, "context_for", lambda *a, **kw: pytest.fail("read previous text"))
        turn = follow(text)
        m.ingest_session(turn)
        if "本" in text:
            assert not new_cards(m)
        else:
            c, = new_cards(m)
            assert c.event.focus == "月桂客栈"
        m.sources.purge_session(turn.session_id, preview=False)
        m.ingest_session(turn)
        assert not new_cards(m)


@pytest.mark.parametrize("mode", ["other", "forgotten", "mixed", "unclear"])
def test_fronted_object_needs_a_matching_visible_list_in_the_same_conversation(mode):
    case = {"mixed": ("家", "酒店推荐", "东山酒店 江南餐厅 西河宾馆"),
            "unclear": ("家", "周边", "东山 南台 西河")}.get(mode, CASES[0])
    with prior(case) as m:
        c, = m.store.all_cards()
        if mode == "forgotten":
            m.store.apply_forget("hide", [c.id], [], "2028-02-26")
        m.ingest_session(follow("我把第二家酒店订了。", "other" if mode == "other" else "topic"))
        assert not new_cards(m)


@pytest.mark.parametrize("topic", ["书目", "精选书单", "年度新书", "儿童绘本", "旧书清单", "文集", "书店"])
def test_subject_of_the_list_cannot_be_inferred_from_a_shared_character(topic):
    case = ("本", topic, "青鸟 白马 花鹿")
    with prior(case) as m:
        m.ingest_session(follow("我前天买了第二本。"))
        if topic == "书店":
            assert not new_cards(m)
        else:
            card, = new_cards(m)
            assert (card.event.focus, card.event_time) == ("白马", "2028-02-28")


@pytest.mark.parametrize("text,focus", [
    ("第二本", "市区图书馆"), ("第二本", "书房家具"), ("第二本", "书签"),
    ("第二件衣服", "行李"), ("第二家餐厅", "住宿"), ("第二张车票", "照片"),
])
def test_reject_mismatched_noun_even_when_the_classifier_is_the_same(text, focus):
    from lmem.memory.chinese_choice import compatible

    assert not compatible(text, focus, ("甲", "乙"))


def test_recommendation_in_source_cannot_be_reused_verbatim_as_a_topic():
    from lmem.memory.source_copy import SourceCopyGuard

    guard = SourceCopyGuard(Session("a", "2028-02-25", [Turn("assistant", "推荐书单\n1. 青鸟\n2. 白马")]))
    assert guard.matches({"object": "推荐书单"})


@pytest.mark.parametrize("topic,position,action,valid", [
    ("Hotel booking apps", "第二家酒店", "我昨天预订了第二家酒店。", False),
    ("Book clubs", "第二本", "我买了第二本。", False),
    ("Camera bags", "第二台相机", "我把第二台相机买了。", False),
    ("Movie theaters", "第二部电影", "我选了第二部电影。", False),
    ("酒店管理系统", "第二家酒店", "我昨天预订了第二家酒店。", False),
    ("Restaurants and hotels", "第二家酒店", "我昨天预订了第二家酒店。", False),
    ("Recommended hotels", "第二家酒店", "我昨天预订了第二家酒店。", True),
    ("Hotel recommendations", "第二家酒店", "我昨天预订了第二家酒店。", True),
    ("Guide books", "第二本", "我买了第二本。", True),
])
def test_a_category_must_describe_the_items_not_modify_another_noun(topic, position, action, valid):
    with prior(("", topic, "Willow Acorn Birch")) as m:
        listing, = m.store.all_cards()
        assert ("Acorn" in option_hint(listing, position + "是什么？")) == valid
        m.ingest_session(follow(action))
        assert any(c.value == "Acorn" for c in new_cards(m)) == valid
        assert bool(m.store.fact_dependents([listing.id])) == valid


def test_english_titles_must_independently_support_the_category():
    from lmem.memory.chinese_choice import compatible

    assert compatible("第二家酒店", "Top picks", ("Bee Hotel", "Fir Hotel"))
    assert not compatible("第二家酒店", "Top picks", ("Bee Hotel", "Fir Hotel Suites App"))
    assert not compatible("第二本", "Top picks", ("A Book Club", "Book Fair"))
