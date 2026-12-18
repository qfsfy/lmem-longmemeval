"""Rules must not publish a guessed title after erasure or detach it from its source."""

import pytest
from lmem.memory.schema import Session, Turn
from lmem.llm.client import MockBackend, Completion
from systems.interactive import InteractiveMemory, LLMChoice

menus = (
    ("Green:", ["Grape", "Olive", "Mint"]),
    ("Blue:", ["Indigo", "Cobalt", "Sky"]),
)


def menu(groups):
    lines = []
    for head, names in groups:
        lines.append(head)
        for i, name in enumerate(names, 1):
            lines.append(f"{i}. **{name}** — {i + 5} packs")
    items = [head + " / " + "; ".join(reversed(names)) for head, names in reversed(groups)]
    return "\n".join(lines), items


class Empty(MockBackend):
    def __init__(self, items, extra=()):
        self.items = items
        self.calls = 0
        self.extra = extra

    def complete(self, *, task, schema, **kw):
        self.calls += 1
        assert task == "extract"
        if self.calls == 1:
            data = schema(
                atoms=[], replies=[dict(turn=0, topic="Swatches", items=self.items, quote="Cobalt")]
            )
        else:
            assert "packs" not in kw["user"]
            data = schema(atoms=list(self.extra))
        return Completion(data=data, text=data.model_dump_json())


def example(follow, *, derived=False, other=False, drop=False, extra=(), forget=False):
    text, items = menu(menus)
    if drop:
        items = [v.replace("Olive", "") for v in items]
    m = InteractiveMemory(
        LLMChoice("mock"),
        backend=Empty(items, extra),
        source_retention_minutes=0,
        store_path=":memory:",
        derived_only=derived,
    )
    try:
        m.ingest_session(Session("samples", "2028-02-26", [Turn("assistant", text)], conversation_id="X"))
        (initial,) = m.store.all_cards()
        assert initial.event.layout
        if forget:
            m.sources.purge_session(initial.session_id, preview=False)
        report = m.ingest_session(
            Session("purchased", "2028-03-01", [Turn("user", follow)], conversation_id="Y" if other else "X")
        )
        assert not m.store.conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()
        assert m.backend.calls == 2
        assert report["atoms_accounted"] == report["atoms_extracted"]
        later = [c for c in m.store.all_cards() if c.session_id == "purchased"]
        return m, initial, later
    except BaseException:
        m.close()
        raise


@pytest.mark.parametrize(
    "text,value,day",
    [
        ("I bought the second option in group 1 yesterday.", "Olive", "2028-02-29"),
        ("I picked the third item in the first section two days ago.", "Mint", "2028-02-28"),
        ("I booked the 2nd option from the 1st group on 2028-02-21.", "Olive", "2028-02-21"),
        ("I bought the last item in group #1 last night.", "Mint", "2028-02-29"),
        ("我前天买了第１组第二个。", "Olive", "2028-02-28"),
        ("I ordered the first choice from the second group.", "Indigo", ""),
        ("I booked the last one in group 2.", "Sky", ""),
        ("我选了第二组的第二个。", "Cobalt", ""),
        ("前天我已经买了第一组的第二个。", "Olive", "2028-02-28"),
        ("我昨天订购了第2组的第1项。", "Indigo", "2028-02-29"),
    ],
)
def test_single_rule_event_can_resolve_one_prior_argument(text, value, day):
    m, initial, later = example(text)
    with m:
        (c,) = later
        assert c.kind == "fact"
        assert c.value == value and c.event_time == day and c.event.focus == value
        assert m.store.fact_dependents([initial.id]) == {c.id: [initial.id]}
        assert {r["session_id"] for r in m.sources.reference_locations(c.id)} == {"purchased", "samples"}
        m.sources.purge_session("samples", preview=False)
        assert not m.store.all_cards()


@pytest.mark.parametrize(
    "text",
    [
        "We chose the second option in group 1.",
        "I decided to the second option in group 1.",
        "I bought the second option in group 1...",
        "I bought the 2st option in group 1.",
        "I bought the 3nd option in group 1.",
        "I bought the 3rd option in the 1th group.",
        "I bought the 1st option in the 2nd group two days after that.",
        "I bought the second option in group 1 0 days ago.",
        "I bought the second option in group 1 later today.",
        "我买了第一组第二个……",
        "我们昨天选了第一组第二个。",
        "我昨天买了第一组第二个和第三个。",
        "I wanted the second option in group 1.",
        "I would have bought the second option in group 1.",
        "I didn't buy the second option in group 1.",
        "She bought the second option in group 1.",
        "I bought the second option in group 1 if the price drops.",
        "I bought the second option in group 1?",
        "I bought the second and third options in group 1.",
        "I bought the second option in group 1 or group 2.",
        "I bought the second option in group 1 two months before launch.",
        "I bought the second option in group 1. I lost the receipt.",
        "I spent the second option in group 1.",
        "I bought a ticket for the second option in group 1.",
        "I bought the second option in group 1 on hold.",
        "I bought the second option.",
        "I bought the second option in group 4.",
        "I bought the eighth option in group 1.",
        "I bought the second option in group 1 tomorrow.",
        "If I bought the first option in group 1, she would like it.",
        "如果我买了第一组的第二个，就送给她。",
        "我没买第一组的第二个。",
        "小雨买了第一组的第二个。",
        "我想买第一组的第二个。",
        "我选了第一组的第二个吗？",
        "我选了第一组的第二个和第三个。",
        "我买了第一组和第二组的第一个。",
        "去年我买了第一组的第二个送给小刘。",
    ],
)
def test_no_selection_from_ambiguous_or_qualified_phrasing(text):
    m, initial, later = example(text)
    with m:
        assert all(n not in c.value for c in later for _, names in menus for n in names)
        assert not m.store.fact_dependents([initial.id])


@pytest.mark.parametrize("opts", [{"forget": True}, {"drop": True}, {"other": True}, {"derived": True}])
def test_lost_or_unavailable_antecedent_is_not_reconstructed(opts):
    m, initial, later = example("I bought the second option in group 1 yesterday.", **opts)
    with m:
        assert not any("Olive" in c.value for c in later)
        assert not m.store.fact_dependents([initial.id])


def test_existing_model_claim_is_not_overwritten_by_the_resolver():
    text = "I bought the second option in group 1 yesterday."
    extra = [
        dict(
            kind="event", predicate="bought", object="Swatch set", date="", importance=0.65, quote="I bought"
        )
    ]
    m, _, later = example(text, extra=extra)
    with m:
        (c,) = later
        assert c.value == "Swatch set"


def test_forgetting_prior_reply_also_forgets_the_resolved_fact():
    m, initial, later = example("I ordered the second choice of group 1 yesterday.")
    with m:
        (resolved,) = later
        assert resolved.value == "Olive"
        m.store.apply_forget("undo", [initial.id], [], "2028-03-02")
        assert m.store.get(resolved.id).forgotten


def test_replaying_same_reference_does_not_create_duplicate_facts():
    text = "I ordered the second choice of group 1 yesterday."
    m, initial, later = example(text)
    with m:
        (resolved,) = later
        status = m.ingest_session(
            Session("purchased", "2028-03-01", [Turn("user", text)], conversation_id="X")
        )
        assert status["cards_added"] == 0
        assert {c.id for c in m.store.all_cards()} == {initial.id, resolved.id}
        assert m.store.fact_dependents([initial.id]) == {resolved.id: [initial.id]}


def test_deferred_selection_is_not_published_by_a_fallback():
    text = "I ordered the second choice of group 1 yesterday."
    atom = dict(
        kind="event",
        predicate="bought",
        object="Color sample",
        date="",
        quote="I ordered",
        action="defer",
        importance=0.5,
    )
    m, initial, later = example(text, extra=[atom])
    with m:
        assert not m.store.fact_dependents([initial.id])
        assert not later
