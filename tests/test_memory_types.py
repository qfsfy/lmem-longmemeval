"""Existing cards get read-time types and participate in the same evidence budget."""

import json
import sqlite3

import pytest

from lmem.memory.memory_types import memory_type, rank_memory_types, refers_to_working_memory
from lmem.memory.schema import CARD_COLUMNS, MemoryCard, Session, Turn
from lmem.memory.store import MemoryStore
from scripts.benchmark_memory_types import compare
from scripts.benchmark_frozen_types import _reindex, _split, rankings, retrieval, sample60
from scripts.frozen_oracle import load_packets
from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
from systems.prompts import build_prompt
from systems.query import analyze_query_rules
from systems.write import atom_to_card


def test_existing_card_shapes_and_type_priority():
    fact = MemoryCard("atom", "Usual home is Seoul", predicate="lives_in", value="Seoul",
                      event_time="2024-01-01")
    event = MemoryCard("atom", "Visited the Seoul observatory", predicate="visited",
                       value="Seoul observatory", event_time="2024-01-02")
    unknown = MemoryCard("note", "Unstructured note")
    assert [memory_type(card) for card in (fact, event, unknown)] == [
        "semantic", "episodic", "unclassified",
    ]
    current = "Where do I live now?"
    past = "When did I visit the Seoul observatory?"
    neutral = "Seoul observatory"
    assert rank_memory_types([event, fact, unknown], current, analyze_query_rules(current)) == [
        fact, event, unknown,
    ]
    assert rank_memory_types([fact, event, unknown], past, analyze_query_rules(past)) == [
        event, fact, unknown,
    ]
    assert rank_memory_types([unknown, fact, event], neutral, analyze_query_rules(neutral)) == [
        unknown, fact, event,
    ]


def test_opt_in_types_on_the_same_archive_and_existing_cards():
    with InteractiveMemory(store_path=":memory:", llm=LLMChoice(protocol="mock"),
                           embed=EmbedChoice(tier="none"), source_excerpts=True,
                           evidence_tokens=350, touch_on_answer=False) as memory:
        day = "2024-03-01"
        memory.capture_source_session(Session("session", day, [
            Turn("user", "I like the copper compass best."),
        ]))
        memory.store.add_card(MemoryCard("atom", "Favorite tool is my copper compass",
                                         predicate="likes", value="copper compass", valid_from=day,
                                         observed_at=day))
        question = "Which compass is my favorite?"
        old = memory.answer(question)
        assert all("memory_type" not in evidence for evidence in old["evidence"])

        memory.typed_memory = True
        result = memory.answer(question)
        assert [item["memory_type"] for item in result["evidence"]] == ["semantic", "episodic"]
        assert [item["memory_type"] for item in memory.search(question)] == ["semantic", "episodic"]
        assert {item["id"] for item in result["evidence"]} == {item["id"] for item in old["evidence"]}
        assert result["meta"]["evidence_estimated_tokens"] <= 350

        archived = result["evidence"][1]
        assert archived["source_refs"][0]["turn_index"] == 0


def test_working_window_limits_age_and_number_of_selected_turns():
    with InteractiveMemory(store_path=":memory:", llm=LLMChoice(protocol="mock"),
                           embed=EmbedChoice(tier="none"), source_excerpts=True,
                           typed_memory=True, touch_on_answer=False) as memory:
        turns = [Turn("user", "That code again was obsolete.")]
        turns.extend(Turn("user", f"Checkpoint {turn}") for turn in range(1, 7))
        memory.capture_source_session(Session("recent", "2024-03-01", turns,
                                             conversation_id="current"))

        results = memory.search("What was that code again?", conversation_id="current")

        assert [(item["memory_type"], item["turn_start"]) for item in results] == [
            ("working", 6), ("working", 5), ("episodic", 0),
        ]


def test_extractor_subtypes_survive_reopen_and_temporal_reads(tmp_path):
    session = Session("source", "2024-04-02")
    event = atom_to_card(dict(kind="event", predicate="completed", object="catalogue"), session)
    preference = atom_to_card(dict(kind="preference", predicate="usual_tea", object="oolong",
                                   date="2024-04-01"), session)
    path = str(tmp_path / "typed.sqlite3")
    with MemoryStore(path) as store:
        for card in (event, preference):
            assert card.kind == "atom"
            store.add_card(card)
    with MemoryStore(path) as store:
        assert store.get(event.id).atom_kind == "event"
        assert store.get(preference.id).atom_kind == "preference"
        types = {c.id: memory_type(c) for c in store.temporal_cards("2024-04-10", "2024-04-10")}
        assert types == {event.id: "episodic", preference.id: "semantic"}


def test_previous_card_schema_gains_empty_subtype_without_changing_identity(tmp_path):
    path = str(tmp_path / "previous.sqlite3")
    old = MemoryCard("atom", "visited: Seoul", predicate="visited", value="Seoul")
    # Freeze the pre-subtype boundary even as new optional columns are appended.
    assert CARD_COLUMNS[28:30] == ("atom_kind", "event_data")
    cols = CARD_COLUMNS[:28]
    row = old.to_row()[:len(cols)]
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE cards(id TEXT PRIMARY KEY," + ",".join(cols[1:]) + ")")
        db.execute("INSERT INTO cards VALUES(" + ",".join("?" * len(cols)) + ")", row)
    db.close()
    assert MemoryCard.from_row(row).atom_kind == ""
    assert MemoryCard.from_row(row).event is None
    for _ in range(2):
        with MemoryStore(path) as store:
            restored = store.get(old.id)
            assert restored.atom_kind == "" and restored.content == old.content
            assert memory_type(restored) == "episodic"


@pytest.mark.parametrize("text", [
    "Which slide did we discuss earlier?", "What time did you just say?",
    "Who did we mention a moment ago?", "上一条消息的收件人是谁？", "上文提到的样品编号是哪个？",
])
def test_nearby_references_include_question_forms(text):
    assert refers_to_working_memory(text)


@pytest.mark.parametrize("text", [
    "What did we discuss earlier this year?", "Which folders did we mention last month?",
    "What did they just say?", "去年开会时提到的那个产品是什么？", "我以前住在哪？",
])
def test_historical_or_third_party_references_do_not_select_working_memory(text):
    assert not refers_to_working_memory(text)


def test_weak_type_signals_do_not_displace_more_specific_or_unrelated_evidence():
    event = MemoryCard("atom", "Learned rhythm guitar", atom_kind="event")
    other = MemoryCard("profile", "My favorite museum")
    partial = MemoryCard("profile", "My favorite guitar")
    exact = MemoryCard("profile", "My favorite rhythm guitar")
    note = MemoryCard("note", "Unclassified")
    question = "What is my favorite rhythm guitar?"
    for cards in ([event, other], [event, partial], [note, exact]):
        assert rank_memory_types(cards, question, analyze_query_rules(question)) == cards
    neutral = "How many guitar lessons have I taken?"
    assert rank_memory_types([exact, event], neutral, analyze_query_rules(neutral)) == [exact, event]
    for question in ("What is my favorite?", "What did I like best about rhythm guitar?"):
        pair = [event, MemoryCard("profile", "My favorite is rhythm guitar")]
        assert rank_memory_types(pair, question, analyze_query_rules(question)) == pair


def test_only_one_adjacent_pair_can_move_and_only_at_the_head():
    cards = [MemoryCard("profile" if i % 2 else "event", f"Orchard tea {i}") for i in range(12)]
    question = "Which orchard tea is my favorite?"
    result = rank_memory_types(cards, question, analyze_query_rules(question))
    assert result == [cards[1], cards[0], *cards[2:]]
    query = "我现在住哪里？"
    home = MemoryCard("atom", "lives_in: Suzhou", predicate="lives_in", value="Suzhou")
    assert rank_memory_types([cards[0], home], query, analyze_query_rules(query)) == [home, cards[0]]


def test_type_information_never_opens_the_archive_on_its_own():
    with InteractiveMemory(store_path=":memory:", llm=LLMChoice("mock"), embed=EmbedChoice("none"),
                           typed_memory=True, source_excerpts=False, touch_on_answer=False) as memory:
        memory.capture_source_session(Session("archived", "2024-03-01",
                                              [Turn("assistant", "The launch code was Cedar.")],
                                              conversation_id="current"))
        q = "What was that launch code again?"
        assert not memory.search(q, conversation_id="current")
        assert not memory.answer(q, conversation_id="current")["evidence"]
        memory.source_excerpts = True
        assert not memory.search(q, conversation_id="current", use_source_excerpts=False)
        assert not memory.answer(q, conversation_id="current", use_source_excerpts=False)["evidence"]


@pytest.mark.parametrize("allow_excerpts", [False, True])
def test_offline_comparison_uses_the_same_gold_positions_and_one_store_per_question(allow_excerpts):
    row = {
        "question": "Where do I live in Oslo?", "question_date": "2025/04/01",
        "haystack_sessions": [[{"role": "user", "content": "I live in Oslo.", "has_answer": True}]],
        "haystack_session_ids": ["answer_1"], "haystack_dates": ["2024/03/01"],
    }
    report = compare([row], source_excerpts=allow_excerpts)
    assert report["questions"] == report["gold_turns"] == report["cards"] == 1
    assert report["card_gold_available"] == report["questions_with_card_gold"] == 1
    assert set(report["arms"]) == {"off", "legacy", "local"}
    for arm in report["arms"].values():
        assert arm["search_gold"] == arm["evidence_gold"] == 1
        assert arm["search_first_hits"] == arm["evidence_first_hits"] == 1
        assert arm["evidence_first_gained"] == arm["evidence_first_lost"] == 0


def test_typed_head_uses_topic_speaker_and_quantity_without_replacing_members():
    advice = MemoryCard("note", "buy 4 red mugs", subject="assistant", assertion_type="assistant_statement")
    profile = MemoryCard("profile", "I like red objects", predicate="likes", value="red")
    actual = MemoryCard("event", "bought: 3 red mugs", predicate="bought", value="3 red mugs")
    plan = MemoryCard("atom", "planned: 8 red mugs", predicate="planned", value="8 red mugs",
                      assertion_type="plan")
    unknown = MemoryCard("note", "uncategorized")
    cards = [advice, profile, unknown, plan, actual] + [MemoryCard("profile", "red") for _ in range(7)]
    q = "How many red mugs did I buy?"
    ordered = rank_memory_types(cards, q, analyze_query_rules(q))
    assert ordered[0] == actual
    assert ordered[2] == unknown and ordered[8:] == cards[8:]
    assert {c.id for c in ordered[:8]} == {c.id for c in cards[:8]}
    q = "How many red mugs did you recommend?"
    assert rank_memory_types([actual, advice], q, analyze_query_rules(q))[0] == advice


def test_working_focus_is_only_for_a_narrow_answer():
    with InteractiveMemory(store_path=":memory:", llm=LLMChoice("mock"), embed=EmbedChoice("none"),
                           typed_memory=True, source_excerpts=True, touch_on_answer=False) as memory:
        for key, value in (("here", "Iris"), ("elsewhere", "Elm")):
            memory.capture_source_session(Session(key, "2026-02-01", [
                Turn("assistant", "That code again is " + value),
            ], conversation_id=key))
        q = "What was that code again?"
        assert {c["session_id"] for c in memory.search(q, conversation_id="here")} == {"here", "elsewhere"}
        result = memory.answer(q, conversation_id="here")
        assert [c["session_id"] for c in result["evidence"]] == ["here"]
        comparison = memory.answer("Compare that code again with the other code.", conversation_id="here")
        assert {c["session_id"] for c in comparison["evidence"]} == {"here", "elsewhere"}


@pytest.mark.parametrize(("query", "hint"), [
    ("Can you suggest a bag for my camera?", "new suggestion"),
    ("请推荐一些适合我的茶", "new suggestion"),
    ("What was my previous address?", "past state"),
    ("Where do I live now?", "latest confirmed"),
    ("How many towns have I visited?", "distinct occurrences"),
])
def test_typed_hints_are_opt_in_and_do_not_modify_numbered_evidence(query, hint):
    card = MemoryCard("profile", "likes: photography", valid_from="2026-01-01")
    kind = analyze_query_rules(query)["qtype"]
    original = build_prompt([card], query, None, kind)
    typed = build_prompt([card], query, None, kind, typed_memory=True)
    assert hint in typed and hint not in original
    assert typed.split("Memories:\n")[1] == original.split("Memories:\n")[1]


def test_frozen_facts_require_exact_render_and_unambiguous_source(tmp_path):
    data = tmp_path / "example.json"
    folder = tmp_path / "questions" / "test"
    folder.mkdir(parents=True)
    row = {"question_id": "test", "question": "Where do I live?", "question_date": "2025/02/02",
           "haystack_session_ids": ["answer_x"],
           "haystack_dates": ["2025/01/01"],
           "haystack_sessions": [[{"content": "I live in Kyoto. Tea. Tea.", "role": "user", "has_answer": True}]]}
    data.write_text(json.dumps([row]), encoding="utf8")
    base = 'lives_in: Kyoto [time=unknown] — "'
    texts = [base + 'I live in Kyoto"', base + 'Tea"', base + 'I live', base + 'absent"',
             'lives_in: I live in Kyoto [time=unknown] — "I live in Kyoto"']
    packet = {"cards": [MemoryCard("profile", text, session_id="answer_x", predicate="lives_in").brief(i)
                        for i, text in enumerate(texts, 1)]}
    path = folder / "answer-evidence.json"
    path.write_text(json.dumps(packet), encoding="utf8")
    [(r, old, facts)] = load_packets(data, tmp_path)
    assert len(old) == len(texts) and len(facts) == 1
    assert facts[0].content == "lives_in: Kyoto [time=unknown]" and facts[0].value == "Kyoto"
    assert facts[0].session_id.startswith("s_")
    score = retrieval([(r, old, facts)], 2, [])
    assert all(v["first_hits"] == v["available"] == 1 for v in score["arms"].values())
    for groups in _reindex(row, facts).values():
        assert all([c.id for c in ordered] == [facts[0].id] for ordered in groups.values())
    assert rankings({"question": r["question"]}, facts) == rankings({**r, "answer": "bogus"}, facts)
    packet["cards"][0]["turn_end"] = 4
    path.write_text(json.dumps(packet), encoding="utf8")
    with pytest.raises(ValueError, match="source range"):
        list(load_packets(data, tmp_path))


def test_replay_reader_sampling_is_deterministic_and_disjoint():
    cases = [({"question_id": f"{g}_{i}{suffix}", "question_type": str(g)}, [], [])
             for g in range(6) for i in range(30) for suffix in (("", "_abs") if g < 4 else ("",))]
    dev, test = _split(cases)
    assert (dev, test) == _split(reversed(cases))
    sample = list(sample60(test))
    assert len(sample) == 60 and not any(p in dev for p in sample)
    assert sum(p[0]["question_id"].endswith("_abs") for p in sample) == 12


def test_working_fixture_can_replay_previous_algorithm():
    from scripts.benchmark_working_memory import measure_arm, measure_facts, measure_legacy

    before, after = measure_legacy(), measure_arm(True)
    assert before["metrics"]["hit_at_1"] == 9
    assert after["metrics"]["hit_at_1"] == 12
    assert all(item["distractor_rank"] is None for item in after["followups"].values())
    assert not any(case["working_items"] for case in after["controls"].values())
    facts = measure_facts()
    assert [facts[arm]["first"] for arm in ("off", "legacy", "on")] == [6, 6, 12]
