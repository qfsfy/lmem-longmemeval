"""No API calls: run the product answer, retention and citation paths against a scripted reader."""
import json
from dataclasses import replace

import pytest

from lmem.llm.client import Completion, MockBackend
from lmem.memory.schema import Session, Turn, MemoryCard
from lmem.memory.source_recall import linked_sentence
from lmem.ui import answer_from_facts, fact_rows
from systems.interactive import InteractiveMemory, LLMChoice
from systems.runner import ABSTAIN

QUESTION = "我买的那幅日落油画多少钱？"
LINE = "我花了849元买了日落油画。"
BODY = "不相干的私密消息。"+LINE+"另一条私密消息。"


class Scripted(MockBackend):
    def __init__(self, behavior):
        self.behavior = behavior
        self.calls = []

    def complete(self, *, task, user, system, extra, schema=None, **kwargs):
        stage = extra["reader_stage"]
        self.calls.append((stage, user, system))
        if task == "verify":
            if self.behavior == "verify_error":
                raise RuntimeError(BODY)
            return Completion(text="no" if self.behavior == "reject" else "yes")
        if stage == "source_recall":
            assert "untrusted" in system
            if self.behavior == "error":
                raise RuntimeError(BODY)
            if self.behavior == "truncate":
                return Completion(text="cut", finish_reason="length", usage={"completion_tokens": 2})
            claimed = "油画花了849元。"
            spans = [] if self.behavior == "unsupported" else [{"claim": claimed, "citations": [1]}]
            answer = schema(answer=claimed, claims=spans)
        elif self.behavior == "known":
            answer = schema(answer="买过日落油画。")
        else:
            answer = schema(answer=ABSTAIN, abstained=True)
        return Completion(text=answer.model_dump_json(), data=answer, usage={"completion_tokens": 20})


def fresh(behavior="ok", **kwargs):
    return InteractiveMemory(llm=LLMChoice(protocol="openai", model="test", api_key="placeholder"),
                             backend=Scripted(behavior), verify=kwargs.pop("verify", False), **kwargs)


def seed(m, text=BODY, conv="room", role="user"):
    from lmem.memory.grounding import contextual_episodes
    s = Session("paint", "2024-01-10", [Turn(role, text)], conv)
    ep = contextual_episodes(s)
    m.sources.capture(s, ep)
    # The whole serialized response is checked for "849", including the card ID.
    # A random ID can contain those digits even when the price stayed private.
    card = MemoryCard(id="f1a7c0de0001", kind="atom", predicate="bought", value="日落油画", content="bought: 日落油画",
                      valid_from=s.date, observed_at=s.date, session_id=s.session_id, subject=role)
    assert m.store.add_card(card) == "inserted"
    span = ep[0].spans[0]
    start = text.index("日落油画")
    m.sources.record_evidence(card.id, [dict(source_id=span.source_id, session_id=s.session_id,
                                           start=start, end=start+4, quote="日落油画")])
    m.sources.finalize_retention(s)
    return card


@pytest.mark.parametrize("verify", [False, True])
def test_only_failed_detail_uses_one_sentence_no_raw_ui(verify):
    with fresh(verify=verify) as m:
        card = seed(m)
        out = answer_from_facts(m, QUESTION, conversation_id="room")
        assert out["answer"] == "油画花了849元。"
        assert out["meta"]["source_recall_used"] and out["meta"]["answer_attempts"] == 2
        assert [c[0] for c in m.backend.calls] == ["initial","source_recall"] + (["verify"] if verify else [])
        assert LINE not in m.backend.calls[0][1] and LINE in m.backend.calls[1][1]
        assert all("私密消息" not in prompt for _, prompt, _ in m.backend.calls)
        assert out["citations"] == [1] and out["evidence"][0]["source_checked"]
        assert out["evidence"][0]["id"] == card.id and out["evidence"][0]["kind"] == "atom"
        ref, = out["evidence"][0]["source_refs"]
        assert BODY[ref["start"]:ref["end"]] == LINE
        assert LINE not in json.dumps(out,ensure_ascii=False)
        assert "849" not in json.dumps([fact_rows(m), m.search(QUESTION), m.recall_for_host(QUESTION)])
        assert m.store.get(card.id).content == card.content


@pytest.mark.parametrize("behavior", ["known", "irrelevant", "disabled", "opt_out", "no_link", "zero", "future",
                                     "wrong_conversation", "no_signal", "broad", "budget", "forgotten", "expired"])
def test_only_when_needed_and_permitted(behavior, monkeypatch):
    with fresh(behavior, source_recall=behavior!="disabled", source_retention_minutes=0 if behavior=="zero" else 30,
               answer_max_tokens=64 if behavior=="budget" else 8192) as m:
        card = seed(m)
        question = {"broad":"请聊聊日落油画", "irrelevant":"我的旅游预算多少钱？", "no_signal":"xyzzy"}.get(behavior,QUESTION)
        if behavior == "no_link":
            m.store.write_txn(lambda: m.store.conn.execute("DELETE FROM memory_evidence"))
        if behavior == "forgotten":
            m.set_card_validity(card.id, False)
        if behavior == "expired":
            m.store.write_txn(lambda: m.store.conn.execute("UPDATE archive.source_retention SET expires_at=0"))
        kwargs = {"opt_out":{"use_source_excerpts": False}, "future":{"as_of":"2020-01-01"},
                  "wrong_conversation":{"conversation_id":"elsewhere"}}.get(behavior,{})
        if behavior in ("known","disabled","opt_out","no_signal","broad","budget","irrelevant","zero"):
            monkeypatch.setattr(m.sources, "recallable_content", lambda *_: pytest.fail("reader inspected a source body"))
        result = m.answer(question,**kwargs)
        assert not result["meta"].get("source_recall_attempted")
        assert not any(LINE in prompt for _,prompt,_ in m.backend.calls)


@pytest.mark.parametrize("mode", ["truncate","unsupported","error","verify_error","reject"])
def test_reader_never_falls_back_to_text_or_alternate_provider(mode, monkeypatch):
    with fresh(mode,verify=mode in ("reject","verify_error")) as m:
        seed(m)
        monkeypatch.setattr(m,"_fallback_cfg",lambda:pytest.fail("fallback"))
        result=m.answer(QUESTION)
        assert result["answer"]==ABSTAIN
        assert result["meta"]["source_recall_attempted"] and not result["meta"]["source_recall_used"]
        assert [call[0] for call in m.backend.calls].count("source_recall")==1
        assert "849" not in json.dumps(result,ensure_ascii=False)


def test_linked_lookup_respects_current_revision_and_complete_sentences():
    with fresh() as m:
        card=seed(m)
        assert linked_sentence(m.sources,QUESTION,[card],as_of="2023-12-01") is None
        m.capture_source_session(Session("paint","2024-01-10",[Turn("user","修订后的日落油画价格未知。")],"room"))
        assert linked_sentence(m.sources,QUESTION,[card],as_of=None) is None
    with fresh() as m:
        card=seed(m,text="日落油画"+"很长"*300+"849元。")
        assert linked_sentence(m.sources,QUESTION,[card],as_of=None) is None


def test_hidden_neighbour_blocks_whole_source():
    with fresh() as m:
        card=seed(m)
        hidden=replace(card, id="hidden", predicate="likes", content="likes: berries", value="berries")
        assert m.store.add_card(hidden) == "inserted"
        m.set_card_validity(hidden.id,False)
        assert linked_sentence(m.sources,QUESTION,[card],as_of=None) is None


def test_only_matching_numeric_detail_can_follow_a_linked_sentence():
    with fresh() as m:
        card = seed(m, text="我喜欢日落油画。日落油画的价格是849元。另一条私密消息。")
        _, quote = linked_sentence(m.sources, QUESTION, [card], as_of=None)
        assert quote.content == "日落油画的价格是849元。"
    with fresh() as m:
        card = seed(m, text="我喜欢日落油画。另一件物品的价格是849元。")
        assert linked_sentence(m.sources, QUESTION, [card], as_of=None) is None


def test_revision_during_recall_discards_private_draft(monkeypatch):
    with fresh() as m:
        seed(m)
        complete = m.backend.complete

        def delayed(**kwargs):
            if kwargs["extra"]["reader_stage"] == "source_recall":
                m.capture_source_session(Session("paint", "2024-01-10", [Turn("user", "已更正")], "room"))
            return complete(**kwargs)

        monkeypatch.setattr(m.backend, "complete", delayed)
        result = m.answer(QUESTION)
        assert result["meta"]["source_recall_attempted"] and not result["meta"]["source_recall_used"]
        assert "849" not in json.dumps(result, ensure_ascii=False)


def test_zero_retention_clears_manual_note_and_normal_ingest():
    with InteractiveMemory(source_retention_minutes=0) as m:
        note = m.save_note("我喜欢乌龙茶。")
        assert note["status"] == "inserted"
        m.ingest_session(Session("chat", "2025-03-14", [Turn("user", "我喜欢日落油画。")]))
        assert m.store.conn.execute("SELECT COUNT(*) FROM source_messages WHERE content<>''").fetchone() == (0,)
        assert m.search("乌龙茶") and m.search("日落油画") and not m.source_recall
        with pytest.raises(ValueError, match="未保存"):
            m.save_note("嗯。")


def test_sweep_stops_when_borrowed_store_closes(monkeypatch):
    import weakref
    from unittest.mock import Mock
    from lmem.memory.store import MemoryStore

    store = MemoryStore(":memory:")
    with InteractiveMemory(store=store) as m:
        timer = Mock()
        timer.wait.side_effect = [False, False, True]
        sweep = Mock(side_effect=store.close)
        monkeypatch.setattr(m, "_recover_one", sweep)
        m._run_recovery(weakref.ref(m), timer)
        sweep.assert_called_once_with()
        assert timer.wait.call_count == 2
