"""Only exact participant identities may acquire an implicit provenance edge."""

from types import SimpleNamespace
import json
import pytest
from lmem.llm.client import Completion, MockBackend
from lmem.memory.fact_context import carried_entities
from lmem.memory.schema import Session, Turn
from systems.interactive import InteractiveMemory, LLMChoice
from systems.write import _ground_with_context
from lmem.memory.grounding import contextual_episodes


def context(facts):
    return [
        (str(i), json.dumps(dict(subject="user", value="object", fields=fields), ensure_ascii=False))
        for i, fields in enumerate(facts)
    ]


@pytest.mark.parametrize(
    "role,name,later",
    [
        ("borrower", "Lina Mora", "She paid it back."),
        ("recipient", "Kaito", "He called first."),
        ("sender", "Léa", "She has not replied."),
        ("owner", "Finch Group", "They confirmed it."),
        ("operator", "Mali", "She will call back."),
        ("承租人", "胡可", "她还了钥匙。"),
        ("出借人", "林浩", "他先打了电话。"),
        ("经办人", "小艾", "她说明天寄出。"),
        ("收件人", "余帆", "他已经签收了。"),
    ],
)
def test_promoted_participant_is_an_exact_antecedent(role, name, later):
    contexts = context([[f"{role}={name}"], [f"{role}={name} Ren"], ["when=" + name]])
    ep = SimpleNamespace(context_spans=[], spans=[SimpleNamespace(text=later)])
    atom = dict(subject=name, object="keys")
    assert [pair for label, pair in carried_entities(atom, ep, contexts)] == contexts[:1]
    ep.spans[0].text = name + " " + later
    assert not list(carried_entities(atom, ep, contexts))


@pytest.mark.parametrize(
    "field",
    [
        "weather=Sunny",
        "month=May",
        "when=May",
        "colour=Rose",
        "fee=24 USD",
        "size=XL",
        "price=40 dollars",
        "condition=Leo",
        "时间=小雨",
        "duration=4 days",
    ],
)
def test_values_are_not_participant_names(field):
    name = field.split("=")[1]
    ep = SimpleNamespace(context_spans=[], spans=[SimpleNamespace(text="They asked for help.")])
    assert not list(carried_entities(dict(subject=name, object="parcel"), ep, context([[field]])))
    assert not list(carried_entities(dict(subject="user", object=name), ep, context([["sender=" + name]])))


def test_two_roles_never_choose_a_prior_statement_by_recency():
    ctx = context([["owner=Kim"], ["sender=Kim"]])
    (ep,) = contextual_episodes(Session("a", "2027-03-01", [Turn("user", "She paid the fee yesterday.")]))
    item = dict(predicate="paid", subject="Kim", object="fee", quote="paid the fee", kind="event")
    assert _ground_with_context(item, ep, ctx) == (None, "ambiguous_antecedent")
    data, reason = _ground_with_context(dict(item, antecedents=["F1"]), ep, ctx)
    assert data["_fact_dependencies"] == ctx[1:]


@pytest.mark.parametrize("derived", [True, False])
@pytest.mark.parametrize("compact", [True, False])
def test_purge_tracks_participant_even_if_model_omitted_handle(derived, compact):
    first = "I sent a padded envelope to Mei Lu on Thursday."
    second = "She picked it up yesterday."

    class Script(MockBackend):
        def __init__(self):
            self.calls = 0

        def complete(self, *, task, schema, user, **kw):
            self.calls += 1
            if self.calls == 1:
                atom = dict(
                    predicate="sent", object="envelope", fields=["recipient=Mei Lu"], quote="padded envelope"
                )
                if compact:
                    atom["object"] += " | " + atom.pop("fields")[0]
            else:
                assert "recipient=Mei Lu" in user and first not in user
                atom = dict(predicate="collected", object="parcel", subject="Mei Lu", quote="picked it up")
            data = schema(atoms=[dict(atom, kind="event", date="", importance=0.8)])
            return Completion(text=data.model_dump_json(), data=data)

    backend = Script()
    with InteractiveMemory(
        LLMChoice("mock"),
        backend=backend,
        source_retention_minutes=0,
        derived_only=derived,
        store_path=":memory:",
    ) as memory:
        for sid, day, t in [("sent", "2027-02-25", first), ("collected", "2027-03-01", second)]:
            status = memory.ingest_session(Session(sid, day, [Turn("user", t)], conversation_id="X"))
            assert status["extract_status"] == "ok"
            assert not memory.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()
        before, after = sorted(memory.store.all_cards(), key=lambda c: c.observed_at)
        assert after.subject == "Mei Lu" and after.event_time == "2027-02-28"
        assert memory.store.fact_dependents([before.id]) == {after.id: [before.id]}
        memory.sources.purge_session(before.session_id, preview=False)
        assert not memory.store.all_cards() and backend.calls == 2


@pytest.mark.parametrize(
    "name,prior,match",
    [
        ("An Li", "An-Li", False),
        ("K.I.", "K I", False),
        ("Van Hel", "Van Hél", False),
        ("Mei", "Mei Lu", False),
        ("Mei Lu", " Mei  Lu ", True),
        ("Renée", "RENE\u0301E", True),
        ("小林", "小 林", False),
        ("林可", "林可", True),
        ("Ａｎ", "an", True),
        ("they", "they", False),
        ("她们", "她们", False),
        ("assistant", "assistant", False),
        ("user", "user", False),
        ("X", "X", False),
        ("400", "400", False),
    ],
)
def test_participant_must_be_a_complete_identity(name, prior, match):
    ep = SimpleNamespace(context_spans=[], spans=[SimpleNamespace(text="Called first.")])
    matches = list(
        carried_entities(dict(subject=name, object="sleeve"), ep, context([["recipient=" + prior]]))
    )
    assert bool(matches) == match


@pytest.mark.parametrize("role", ["付款人", "收款人", "签收人", "退还人", "领用人", "联系人", "委托人", "人物", "操作人"])
def test_mandarin_person_role_is_traced_only_for_the_whole_name(role):
    atom = dict(subject="欧阳慧", object="归还押金")
    facts = context([[f"{role}=欧阳慧"], [f"{role}=欧阳慧心"], [f"{role}=欧阳慧和林云"]])
    ep = SimpleNamespace(context_spans=[], spans=[SimpleNamespace(text="她还了押金。")])
    assert [pair for _, pair in carried_entities(atom, ep, facts)] == facts[:1]
    ep.spans[0].text = "欧阳慧说押金已退。"
    assert not list(carried_entities(atom, ep, facts))


def test_promoted_payment_actor_is_erased_with_their_source():
    class Script(MockBackend):
        def complete(self, *, task, schema, extra, **kw):
            text = extra["turns"][0]["content"]
            if "许安斐" in text:
                row = dict(predicate="deposit", object="器材押金 | 收款人=许安斐", quote="收款人是许安斐")
            else:
                row = dict(predicate="returned", subject="许安斐", object="押金 | 金额=80元", quote="退了80元")
            result = schema(atoms=[dict(row, kind="event", importance=0.8, date="")])
            return Completion(text=result.model_dump_json(), data=result)

    with InteractiveMemory(LLMChoice("mock"), store_path=":memory:", backend=Script(),
                           source_retention_minutes=0, source_recall=False) as m:
        for sid, text in [("first", "器材押金的收款人是许安斐。"), ("next", "她退了80元。")]:
            m.ingest_session(Session(sid, "2028-07-03", [Turn("user", text)], conversation_id="m"))
            assert not m.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()
        parent, child = m.store.all_cards()
        assert child.subject == "许安斐" and child.id in m.store.fact_dependents([parent.id])
        m.sources.purge_session("first", preview=False)
        assert not m.store.all_cards()


def grounded_person(text, name, *, quote=None, speaker="user", **changes):
    from systems.write import _event_fields

    source = Session("s", "2027-04-01", [Turn(speaker, text)])
    ep, = contextual_episodes(source)
    data = dict(kind="event", subject=name, predicate="rehearsed", object="合唱排练",
                quote=quote or text, date="", importance=0.6)
    data.update(changes)
    result, why = _ground_with_context(_event_fields(data), ep, [])
    assert result, why
    assert result["quote"] == data["quote"]
    return result


@pytest.mark.parametrize("relation,name,word", [
    ("同事", "余学明", "刚参加"), ("同学", "顾滢", "已经参加"), ("妈妈", "钟美玲", "昨儿参加"),
    ("舅舅", "贺石", "参加"), ("堂妹", "杨羽", "今天参加"), ("老师", "Noemi", "参加"),
    ("表哥", "谢雨", "负责"), ("室友", "林岚", "，也去了"),
])
def test_keep_explicit_relationship_without_renaming_the_actor(relation, name, word):
    text = f"我的{relation}{name}{word}合唱排练。"
    atom = grounded_person(text, name)
    assert atom["subject"] == name and f"与用户关系={relation}" in atom["object"]
    assert text not in atom["object"] and atom["_event"]["focus"] == "合唱排练"


@pytest.mark.parametrize("text,actor", [
    ("同学说我堂妹杨羽参加了排练。", "杨羽"),
    ("她的堂妹杨羽参加了排练。", "杨羽"), ("我堂妹杨羽桐参加了排练。", "杨羽"),
    ("我堂妹的同学杨羽参加了排练。", "杨羽"), ("我朋友说她妹妹杨羽参加了。", "杨羽"),
    ("我叫杨羽，也参加了排练。", "杨羽"), ("我的堂妹去看杨羽排练。", "杨羽"),
    ("我堂妹杨羽参加了排练。", "user"), ("我堂妹杨羽参加了排练。", "杨"),
    ("假如我堂妹杨羽参加了排练。", "杨羽"), ("我堂妹杨羽参加排练了吗？", "杨羽"),
    ("“我堂妹杨羽参加了排练。”", "杨羽"), ("我堂妹杨羽没说她参加过。", "杨羽"),
    ("我堂妹杨羽和她姐姐参加了排练。", "她姐姐"),
    ("我同事的姐姐昨天参加了排练。", "的姐姐"), ("我的室友他们参加了排练。", "他们"),
    ("我同事今天参加了排练。", "今天"), ("我同事昨天刚参加了排练。", "昨天"),
    ("我的同学Assistant参加了排练。", "Assistant"),
])
def test_never_guess_a_family_relation_or_attach_it_to_a_different_person(text, actor):
    assert "与用户关系" not in grounded_person(text, actor)["object"]


def test_never_take_a_relationship_from_another_source_or_outside_the_checked_quote():
    text = "我同事余学明参加了排练。"
    assert "与用户关系" not in grounded_person(text, "余学明", speaker="assistant")["object"]
    assert "与用户关系" not in grounded_person(text, "余学明", quote="余学明参加了排练")["object"]
    assert "与用户关系" not in grounded_person(text, "余学明", assertion_type="plan")["object"]
    reported = "他说：“" + text + "”"
    assert "与用户关系" not in grounded_person(reported, "余学明", quote=text)["object"]
    for end in ("宁参加了排练。", "参加排练了吗？"):
        prefix = "我的表妹宁静"
        assert "与用户关系" not in grounded_person(prefix + end, "宁静", quote=prefix)["object"]


@pytest.mark.parametrize("detailed", [True, False])
@pytest.mark.parametrize("prior", [True, False])
def test_chinese_pronoun_prompt_separates_fact_handles_and_literals(detailed, prior):
    from lmem.config import ModelConfig
    from systems.write import extract_atoms_with_status

    prompts = []

    class Backend(MockBackend):
        def complete(self, *, schema, system, user, **kw):
            prompts.append((system, user))
            row = dict(kind="event", predicate="sent", object="文件", quote="寄了文件",
                       date="", importance=.8, source_ids=["T0"])
            data = schema(atoms=[row])
            return Completion(text=data.model_dump_json(), data=data)

    session = Session("s", "2027-04-03", [Turn("user", "她寄了文件。")])
    result = extract_atoms_with_status(Backend(), ModelConfig(), session, detailed_events=detailed,
                                       fact_context=context([["收款人=许安斐"]]) if prior else [])
    (system, user), = prompts
    assert ("F0 " in user) == prior
    assert ("antecedents 只填" in system) == prior
    assert ("代词的前文依据用 supporting_quotes" in system) != prior
    assert ("禁止在 supporting_quotes 里写 F" in system) == prior
    assert result.atoms[0]["subject"] == "user" and "许安斐" not in result.atoms[0]["object"]


def test_reference_format_error_cannot_turn_a_summary_into_a_quote():
    episode, = contextual_episodes(Session("s", "2027-04-03", [Turn("user", "她寄了文件。")]))
    earlier = context([["付款人=许安斐"]])
    data = dict(kind="event", subject="许安斐", predicate="sent", object="文件", quote="寄了文件",
                date="", importance=.8, source_ids=["T0"], antecedents=["F0"])
    citation = {"source_id": "F0", "quote": "付款人=许安斐"}
    invalid = dict(data, supporting_quotes=[citation])
    assert _ground_with_context(invalid, episode, earlier) == (None, "unknown_support_source")
    assert _ground_with_context(dict(data, antecedents=["T0"]), episode, earlier) == (None, "unknown_antecedent")
    good, _ = _ground_with_context(data, episode, earlier)
    assert good["_fact_dependencies"] == earlier and len(good["source_refs"]) == 1


@pytest.mark.parametrize("extra,keep", [
    ("你知道住处离车站多远吗？", True), ("司机还没到。", True), ("我朋友也许明天参加。", True),
    ("不对，刚才叫错人了。", False), ("我记错了，沈莹是我邻居。", False),
    ("她不是我同事。", False), ("更正一下，我俩是校友。", False),
])
def test_an_unrelated_second_sentence_does_not_override_an_explicit_name(extra, keep):
    opening = "我同事沈莹昨天参加了排练"
    result = grounded_person(opening + "。" + extra, "沈莹", quote=opening)
    assert ("与用户关系=同事" in result["object"]) == keep
    assert extra not in result["object"]
