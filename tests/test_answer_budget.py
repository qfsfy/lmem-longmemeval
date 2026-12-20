"""The evidence packet and the generated-token allowance are independent."""
import time

import pytest

from lmem.config import HarnessConfig
from lmem.llm.client import Completion, operation_deadline
from lmem.memory.schema import MemoryCard
from lmem.pipeline.generator import AnswerObj
from lmem.runtime import FallbackConfig, ResilienceConfig, RuntimeConfig
from lmem.settings import ConfigValidationError, validate_document
from systems.interactive import InteractiveMemory, LLMChoice


QUESTION = "What color is my kayak?"
FACT = "My kayak is orange."


class Reader:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.calls = []

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    @property
    def limits(self):
        return [c["model_cfg"].max_tokens for c in self.calls]


def answer(count=40, finish="stop", text=FACT):
    obj = AnswerObj(answer=text, claims=[{"claim": text, "citations": [1]}])
    return Completion(text=obj.model_dump_json(), data=obj, finish_reason=finish,
                      usage={"prompt_tokens": 200, "completion_tokens": count})


def memory(backend, *, options=None, verify=False, fallback=None, **kwargs):
    choice = LLMChoice("openai", "test", "http://unused.invalid", extra_body=options or {})
    m = InteractiveMemory(llm=choice, backend=backend, verify=verify,
                          fallback=fallback or FallbackConfig(), **kwargs)
    m.store.add_card(MemoryCard(id="one", session_id="s", content=FACT, kind="fact"))
    return m


def test_small_answer_does_not_expand_extraction_verification_or_retrieval():
    backend = Reader(answer(), Completion(text="NO", finish_reason="length"))
    with memory(backend, verify=True) as m:
        result = m.answer(QUESTION)
        assert m._model_cfg("extract").max_tokens == 800
        assert m._degrade_until == 0
    meta = result["meta"]
    assert result["answer"] == FACT and result["generated"]
    assert backend.limits == [1024, 400]
    assert meta["answer_attempts"] == 1 and not meta["answer_retried"]
    assert meta["answer_max_tokens"] == 8192 and meta["evidence_budget_tokens"] == 6000
    assert meta["reader_verification"]["initial"] == "unavailable"


@pytest.mark.parametrize("first", [
    Completion(finish_reason="length"),
    Completion(reasoning_only=True),
    answer(1024, "length", "A cut-off but parseable draft."),
])
def test_incomplete_drafts_retry_once_on_the_same_packet_and_report_usage(first):
    backend = Reader(first, answer(6400))
    with memory(backend) as m:
        out = m.answer(QUESTION)
        assert m._degrade_until == 0
    a, b = backend.calls
    assert a["user"] == b["user"] and a["extra"]["evidence"] == b["extra"]["evidence"]
    assert backend.limits == [1024, 7168]
    assert [call["extra"]["answer_timeout_s"] for call in backend.calls] == [15, 30]
    assert out["answer"] == FACT and out["citations"] == [1]
    meta = out["meta"]
    assert meta["answer_attempts"] == 2 and meta["answer_retried"]
    assert meta["usage"]["completion_tokens"] == 6400 + first.usage.get("completion_tokens", 0)
    assert bool(meta.get("answer_usage_incomplete")) == (not first.usage)


def test_truncated_round_degrades_without_disabling_the_next_question():
    backend = Reader(Completion(finish_reason="length"), answer(7168, "length"), answer())
    with memory(backend) as m:
        out = m.answer(QUESTION)
        assert backend.limits == [1024, 7168] and m._degrade_until == 0
        assert out["llm_status"] == "answer_token_limit" and "预算" in out["meta"]["warning"]
        assert not out["generated"] and out["citation_status"] == "retrieval"
        assert not out["citations"] and FACT in out["answer"]
        assert m.answer(QUESTION)["generated"]
        assert backend.limits[-1] == 1024


def test_plain_empty_result_does_not_trigger_speculative_length_retry():
    backend = Reader(Completion(finish_reason="stop"))
    with memory(backend) as m:
        out = m.answer(QUESTION)
        assert m._degrade_until == 0
    assert backend.limits == [1024]
    assert out["llm_status"] == "empty_completion" and not out["generated"]


def test_primary_and_fallback_share_allowance_and_preserve_smaller_provider_cap():
    primary = Reader(Completion(finish_reason="length", usage={"completion_tokens": 128}))
    backup = Reader(answer(2048))
    fb = FallbackConfig(True, "openai", "http://unused.invalid", "backup",
                        extra_body={"reasoning_effort": "medium"})
    with memory(primary, fallback=fb, options={"max_completion_tokens": 128}) as m:
        m._fallback_instance = backup
        out = m.answer(QUESTION)
        assert m._degrade_until == 0
    assert out["degraded_to"] == "fallback" and out["generated"]
    assert primary.limits == [128] and backup.limits == [8192 - 128]
    assert out["meta"]["usage"]["completion_tokens"] == 2176


def test_failed_primary_allows_backup_its_own_bounded_retry():
    primary = Reader(ConnectionError())
    backup = Reader(Completion(finish_reason="length"), answer())
    fb = FallbackConfig(True, "openai", "http://unused.invalid", "backup")
    with memory(primary, fallback=fb) as m:
        m._fallback_instance = backup
        out = m.answer(QUESTION)
    assert out["degraded_to"] == "fallback" and out["generated"]
    assert backup.limits == [1024, 7168]


def test_explicit_thinking_and_revision_share_the_same_generation_limit():
    backend = Reader(answer(2600), Completion(text="NO entity | kayak"),
                     answer(120), Completion(text="YES"))
    with memory(backend, options={"thinking": {"type": "enabled"}}, answer_max_tokens=3000,
                verification_strategy="claims", verify=True) as m:
        out = m.answer(QUESTION)
    assert backend.limits == [3000, 400, 400, 400]
    assert out["meta"]["usage"] == {"completion_tokens": 2720, "prompt_tokens": 400}
    assert out["meta"]["reader_verification"]["revision"] == "accepted"


def test_harness_honors_explicit_yaml_limit_and_never_accepts_partial_json():
    cfg = HarnessConfig(backend="openai")
    cfg.flash.max_tokens = 250
    backend = Reader(answer(250, "length"))
    with memory(backend, harness_config=cfg) as m:
        out = m.answer(QUESTION)
        assert m._degrade_until == 0
    assert backend.limits == [250]
    assert out["llm_status"] == "answer_token_limit" and not out["generated"]


def test_deadline_prevents_second_request_and_does_not_trip_circuit():
    class TimedReader(Reader):
        def complete(self, **kwargs):
            operation_deadline.set(time.monotonic() - 1)
            return super().complete(**kwargs)

    backend = TimedReader(Completion(finish_reason="length"))
    with memory(backend) as m:
        out = m.answer(QUESTION)
        assert m._degrade_until == 0
    assert not out["meta"]["answer_retried"] and operation_deadline.get() is None
    assert len(backend.calls) == 1 and out["llm_status"] == "operation_budget_exhausted"


def test_in_flight_timeout_does_not_cool_down_a_slow_thinking_model():
    class Slow(Reader):
        def complete(self, **kwargs):
            time.sleep(.03)
            raise ConnectionError("ReadTimeout")

    with memory(Slow(), answer_timeout_s=.01, options={"reasoning_effort": "high"}) as m:
        out = m.answer(QUESTION)
        assert out["llm_status"] == "operation_budget_exhausted"
        assert m._degrade_until == 0 and not out["generated"]


@pytest.mark.parametrize("use_backup", [False, True])
def test_expired_verification_never_opens_primary_or_backup_circuit(use_backup):
    class SlowVerification(Reader):
        def complete(self, **kwargs):
            if kwargs["task"] == "verify":
                operation_deadline.set(time.monotonic() - 1)
                raise ConnectionError("ReadTimeout")
            return super().complete(**kwargs)

    reader = SlowVerification(answer(), answer())
    backup = FallbackConfig(enabled=use_backup, protocol="mock")
    with memory(Reader() if use_backup else reader, verify=True, fallback=backup) as m:
        if use_backup:
            m._degrade_until = time.time() + 100
            m._fallback_instance = reader
        for _ in range(2):
            out = m.answer(QUESTION)
            assert out["answer"] == FACT and out["generated"]
            assert out["meta"]["reader_verification"]["initial"] == "unavailable"
        assert not getattr(m, "_fallback_retry_at", 0)
        assert use_backup or m._degrade_until == 0


@pytest.mark.parametrize("override,expected", [(None, 3), (75, 75)])
def test_answer_timeout_is_local_and_shorter_user_limits_are_honored(override, expected):
    backend = Reader(answer())
    with memory(backend, options={"reasoning_effort": "low"}, answer_timeout_s=override,
                resilience=ResilienceConfig(llm_timeout_s=3)) as m:
        assert m.answer(QUESTION)["generated"]
        assert backend.calls[0]["extra"]["answer_timeout_s"] == expected
        assert backend.fast_fail_timeout_s == 3 and operation_deadline.get() is None


def test_json_budget_and_timeout_reach_kernel():
    cfg = RuntimeConfig.from_document({"storage": {"path": ":memory:"},
                                       "memory": {"answer_max_tokens": 13000, "answer_timeout_s": 70}}, env={})
    with cfg.create_memory() as m:
        assert (m.answer_max_tokens, m.answer_timeout_s, m.evidence_tokens) == (13000, 70, 6000)
    for field, value in (("answer_max_tokens", True), ("answer_max_tokens", 63),
                         ("answer_max_tokens", 65537), ("answer_timeout_s", 0),
                         ("answer_timeout_s", 601), ("answer_timeout_s", False)):
        with pytest.raises(ConfigValidationError, match=field):
            validate_document({"memory": {field: value}})
