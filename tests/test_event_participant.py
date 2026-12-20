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
