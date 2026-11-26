import re
import json
from importlib.resources import files

import pytest
from lmem.memory.schema import Session,Turn
from systems.interactive import InteractiveMemory


def corpus():
    sessions=[]
    for day in range(1,4):
        turns=[]
        for turn in range(11):
            speaker="assistant" if turn%2 else "user"
            rows=[f"{index}. The instrument calibration unit {day*100+turn*10+index} uses the amber marker before the workshop inspection."
                  for index in range(1,18)]
            turns.append(Turn(speaker,"\n".join(rows)))
        sessions.append(Session("work-"+str(day),f"2025-02-{day:02}",turns))
    return sessions


def test_fusion_preserves_numbered_primary_quotes_and_supplement_offsets():
    source=corpus();lookup={s.session_id:s for s in source}
    with InteractiveMemory(source_excerpts=True,excerpt_ranking="dialogue",excerpt_limit=12,
                           evidence_tokens=2400,avoid_full_source_sessions=True,touch_on_answer=False) as mem:
        for s in source:mem.capture_source_session(s)
        q="Which instrument calibration units did you recommend for the workshop inspection?"
        base=mem.answer(q,as_of="2025-02-05")["evidence"]
        mem.excerpt_ranking="dialogue_fused";mem.excerpt_limit=16;mem.evidence_tokens=3200
        out=mem.answer(q,as_of="2025-02-05")
        items=out["evidence"];by_turn={}
        assert len(base)==12 and len(base)<len(items)<=16
        assert items[:12]==base
        for i,item in enumerate(items):
            ref,=item["source_refs"];mid=(ref["session_id"],ref["turn_index"])
            if i>=12:assert mid in by_turn
            by_turn.setdefault(mid,[]).append((ref["start"],ref["end"]))
            original=lookup[mid[0]].turns[mid[1]]
            assert item["content"]==original.content[ref["start"]:ref["end"]]
            assert ref["role"]==original.role and len(item["content"])<=480
        assert len(by_turn)==len(base)
        for (sid,turn),intervals in by_turn.items():
            intervals.sort()
            assert len(intervals)<=3
            for (_,end),(begin,_) in zip(intervals,intervals[1:]):
                tokens=re.finditer(r"[a-zA-Z0-9]+|[^\W_]",lookup[sid].turns[turn].content)
                assert end<begin and any(end<=t.start() and t.end()<=begin for t in tokens)
        assert out["meta"]["evidence_estimated_tokens"]<=3200


def test_narrow_search_keeps_existing_guard_on_one_short_turn():
    with InteractiveMemory(source_excerpts=True,excerpt_ranking="dialogue_fused",excerpt_limit=16,
                           evidence_tokens=3200) as mem:
        s=Session("short","2024-02-03",[Turn("user","My utility case is orange.")]);mem.capture_source_session(s)
        for records in (mem.search("utility case",k=3),mem.answer("utility case")["evidence"]):
            assert len(records)==1
            assert records[0]["content"]!=s.turns[0].content


def test_no_hidden_turn_reappears_through_siblings():
    with InteractiveMemory(source_excerpts=True,excerpt_ranking="dialogue_fused",excerpt_limit=16,
                           evidence_tokens=3200) as mem:
        source=corpus()
        for s in source:mem.capture_source_session(s)
        mem.purge_session(source[0].session_id,preview=False)
        found=mem.answer("How many instrument calibration units did I record?",as_of="2025-02-02")["evidence"]
        assert found and {i["session_id"] for i in found}=={source[1].session_id}


def test_installed_preset_validates_and_reaches_kernel_without_changing_daily_defaults():
    from lmem.settings import ConfigValidationError, validate_document
    from lmem.runtime import RuntimeConfig
    preset = json.loads(files("lmem").joinpath("presets", "bge16.json").read_text(encoding="utf8"))
    preset["storage"] = {"path": ":memory:"}
    cfg = RuntimeConfig.from_document(preset, env={})
    assert cfg.embed_tier == "small"
    with cfg.create_memory(embed_tier="none") as mem:
        assert (mem.excerpt_ranking, mem.excerpt_limit, mem.evidence_tokens) == ("dialogue_fused", 16, 3200)
        assert mem.source_excerpts and mem.avoid_full_source_sessions and not mem.touch_on_answer
    default = validate_document({})["memory"]
    assert (default["source_excerpts"], default["excerpt_limit"], default["excerpt_ranking"]) == (False, 6, "passage")
    with pytest.raises(ConfigValidationError):
        validate_document({"memory": {"excerpt_limit": 16}})


@pytest.mark.parametrize("word", ["counterweight", "A7b24", "青石碑"])
def test_gap_is_a_complete_original_token_when_anchor_splits_a_word(word):
    from lmem.memory.context_slices import disjoint_part, whole_word_bounds
    text=("record the calibrated brass unit and " * 3) + word + (" reminder line goes here" * 4)
    middle=text.index(word)+1
    bounds=whole_word_bounds(text)
    left=disjoint_part((0,middle), [(middle,middle+1)],bounds)
    right=disjoint_part((middle+1,len(text)),[(middle,middle+1)],bounds)
    assert left and right
    whole=list(re.finditer(r"[a-zA-Z0-9]+|[^\W_]",text))
    for a,b in ((left[1],middle),(middle+1,right[0])):
        assert any(a<=t.start() and t.end()<=b for t in whole)
