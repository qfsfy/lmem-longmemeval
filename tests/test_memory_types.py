"""Existing cards get read-time types and participate in the same evidence budget."""

from lmem.memory.memory_types import memory_type, rank_memory_types
from lmem.memory.schema import MemoryCard, Session, Turn
from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
from systems.query import analyze_query_rules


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
