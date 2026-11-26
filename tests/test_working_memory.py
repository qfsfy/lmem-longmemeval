"""Working evidence is scoped and obeys the ordinary source visibility rules."""

import pytest

from lmem.memory.schema import MemoryCard, Session, Turn
from lmem.memory.strength import DecayConfig
from lmem.runtime import FallbackConfig, ResilienceConfig
from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice


FOLLOWUP = "What was that code again?"
RECENT_DAY = "2024-10-07"


@pytest.fixture
def memory():
    with InteractiveMemory(
        llm=LLMChoice(protocol="mock"), embed=EmbedChoice(tier="none"),
        fallback=FallbackConfig(), resilience=ResilienceConfig(), decay_cfg=DecayConfig(),
        verify=False, touch_on_answer=False, typed_memory=True, source_excerpts=True,
    ) as memory:
        yield memory


@pytest.fixture(params=["answer", "search"])
def read(request, memory):
    if request.param == "answer":
        return lambda query, **options: memory.answer(query, **options)["evidence"]
    return memory.search


def archive(memory, session_id, conversation_id, content, day=RECENT_DAY):
    memory.capture_source_session(Session(
        session_id, day, [Turn("assistant", content)], conversation_id=conversation_id,
    ))


def working(items):
    return [item for item in items if item.get("memory_type") == "working"]


def test_working_evidence_requires_known_conversation_and_preserves_global_quotes(memory, read):
    archive(memory, "ours", "project", "The group will enter using Alder-Finch.")
    archive(memory, "theirs", "other-project", "That code again is Birch-Heron.", "2024-10-08")

    scoped = working(read(FOLLOWUP, conversation_id="project"))
    assert {item["session_id"] for item in scoped} == {"ours"}
    assert "Alder-Finch" in scoped[0]["content"]
    assert not working(read(FOLLOWUP))
    assert not working(read(FOLLOWUP, conversation_id="unknown"))

    standalone = read("Birch-Heron", conversation_id="project")
    assert not working(standalone)
    assert any(item["session_id"] == "theirs" and item["memory_type"] == "episodic"
               for item in standalone)


def test_working_evidence_respects_historical_cutoff(memory, read):
    archive(memory, "earlier", "project", "The code we entered was Maple-Moth.", "2024-10-01")
    archive(memory, "later", "project", "The code we entered was Spruce-Swan.")

    early = read(FOLLOWUP, conversation_id="project", known_at="2024-10-03")
    assert {item["session_id"] for item in working(early)} == {"earlier"}
    assert all(item["session_id"] != "later" for item in early)
    assert not working(read(FOLLOWUP, conversation_id="project", as_of="2024-09-30"))


def test_working_evidence_respects_source_forget_barriers(memory, read):
    archive(memory, "record", "project", "The code we entered was Opal-Kite.")
    card = MemoryCard(kind="fact", content="Project code: Opal-Kite", predicate="project_code",
                      value="Opal-Kite", session_id="record", valid_from=RECENT_DAY,
                      observed_at=RECENT_DAY)
    memory.store.add_card(card)
    before = read(FOLLOWUP, conversation_id="project")
    assert any("Opal-Kite" in item["content"] for item in working(before))
    memory.store.apply_forget("forgot-code", [card.id], [(card.id, "Opal-Kite")], "2024-10-08")

    for cutoff in ({}, {"known_at": RECENT_DAY}):
        after = read(FOLLOWUP, conversation_id="project", **cutoff)
        assert not working(after)
        assert all("Opal-Kite" not in item["content"] for item in after)
    historical = read(FOLLOWUP, conversation_id="project", as_of=RECENT_DAY)
    assert not working(historical)
    assert all(item["kind"] != "source_excerpt" for item in historical)
