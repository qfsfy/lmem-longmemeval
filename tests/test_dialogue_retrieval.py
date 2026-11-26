import json
from pathlib import Path

import pytest

from lmem.memory.dialogue_ranking import rank_dialogue
from lmem.memory.schema import Session, Turn
from lmem.runtime import RuntimeConfig
from lmem.settings import ConfigValidationError, schema_document, validate_document
from systems.interactive import InteractiveMemory


def seed(mem, key, messages, date="2024-01-01"):
    mem.capture_source_session(Session(key,date,[Turn(role,text) for role,text in messages]))


@pytest.mark.parametrize("question,expected", [
    ("How many ceramic molds did I have?", "user"),
    ("What did you recommend about ceramic molds?", "assistant"),
])
def test_role_and_adjacent_turn_use_the_original_speaker_and_offset(question,expected):
    with InteractiveMemory(source_excerpts=True, excerpt_ranking="dialogue") as mem:
        texts=[("assistant","What about the ceramic molds? I recommend the small tray."),
               ("user","I actually counted 18 in the first tray and 12 in the second.")]
        seed(mem,"kiln",texts)
        selected=mem.search(question,k=1)
        assert len(selected)==1
        ref,=selected[0]["source_refs"]
        role,raw=texts[ref["turn_index"]]
        assert expected==role==ref["role"] and raw[ref["start"]:ref["end"]]==selected[0]["content"]


def test_session_spread_preserves_a_second_relevant_source():
    def window(mid,sid,turn):
        return (mid,sid,"2024-03-01",turn,"user",sid+"rev",0,12,"I counted 30")
    windows={"a":window("a","morning",0),"b":window("b","morning",4),"c":window("c","evening",0)}
    scores=[("a",1.),("b",.98),("c",.80)]
    assert rank_dialogue("How many readings did I record altogether?",windows,scores,list(windows))[:2]==["a","c"]


@pytest.mark.parametrize("ranking", ["passage","dialogue"])
def test_wide_profile_keeps_short_histories_partial_even_when_search_only_requests_two(ranking):
    with InteractiveMemory(source_excerpts=True, excerpt_ranking=ranking, excerpt_limit=12,
                           evidence_tokens=2400) as mem:
        messages=[("user","My ferry log uses brass tags."),("assistant","I can organize the ferry log.")]
        seed(mem,"ferry",messages)
        for records in (mem.search("ferry log",k=2),mem.answer("ferry log")["evidence"]):
            assert len(records)==1 and records[0]["content"] in [t for _,t in messages]


def test_no_future_or_purged_neighbor_is_used_for_dialogue_expansion():
    with InteractiveMemory(source_excerpts=True, excerpt_ranking="dialogue",excerpt_limit=12) as mem:
        seed(mem,"past",[("assistant","Do you have a lap counter?"),("user","I measured forty lengths yesterday.")])
        seed(mem,"future",[("assistant","Do you have a lap counter?"),("user","I measured sixty lengths today.")],"2099-01-01")
        assert {r["session_id"] for r in mem.search("How many lap counter lengths?",as_of="2024-02-01")}=={"past"}
        mem.purge_session("past",preview=False)
        assert not mem.answer("How many lap counter lengths?",as_of="2024-02-01")["evidence"]


@pytest.mark.parametrize("override",[{"excerpt_ranking":"auto"},{"excerpt_limit":15},{"excerpt_limit":0},{"excerpt_limit":True}])
def test_kernel_and_shared_json_reject_invalid_values(override):
    with pytest.raises(ValueError):
        InteractiveMemory(**override)
    with pytest.raises(ConfigValidationError):
        validate_document({"memory":override})


def test_shared_config_reaches_public_product_and_schema():
    root=Path(__file__).resolve().parents[1]
    doc=validate_document({"storage":{"path":":memory:"},"memory":{"source_excerpts":True,
        "excerpt_limit":12,"excerpt_ranking":"dialogue","evidence_tokens":2400}})
    with RuntimeConfig.from_document(doc,env={}).create_memory() as mem:
        assert (mem.excerpt_ranking,mem.excerpt_limit,mem.evidence_tokens)==("dialogue",12,2400)
    default=validate_document({})["memory"]
    assert (default["excerpt_ranking"],default["excerpt_limit"])==("passage",6)
    assert json.loads((root/"src/lmem/schemas/config.schema.json").read_text(encoding="utf8"))==schema_document()
