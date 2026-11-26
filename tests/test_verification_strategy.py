"""CPU-only contract for both public verification strategies."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import pytest

from lmem.config import HarnessConfig, load_config
from lmem.llm.client import BaseBackend, Completion
from lmem.memory.schema import MemoryCard
from lmem.pipeline.generator import AnswerObj
from lmem.pipeline.harness import MemoryHarness
from lmem.runtime import FallbackConfig, RuntimeConfig
from lmem.settings import ConfigValidationError, default_document, schema_document, validate_document
from systems.interactive import InteractiveMemory, LLMChoice
from systems.prompts import LEGACY_VERIFY_SYSTEM, VERIFY_SYSTEM
from systems.runner import ABSTAIN


ROOT = Path(__file__).resolve().parents[1]
QUESTION = "What color is the linen sleeve on my instrument case?"
DRAFT = "The linen sleeve is brown."


class Backend(BaseBackend):
    def __init__(self, verdict="YES"):
        self.verdict = verdict
        self.calls = []

    def complete(self, *, task, user, system, extra=None, **kwargs):
        ids = [x["id"] for x in (extra or {}).get("evidence", [])]
        self.calls.append((task, system, user, ids))
        if task == "verify":
            if self.verdict == "error":
                raise ConnectionError("offline test")
            return Completion(text=self.verdict)
        obj = AnswerObj(answer=DRAFT, confidence=0.9,
                        claims=[{"claim": DRAFT, "citations": [1]}])
        return Completion(text=obj.model_dump_json(), data=obj)


def seed(mem):
    for i, text in enumerate(["My instrument case has a brown linen sleeve.",
                              "A label on my instrument case lists repairs to the brass latch."]):
        mem.store.add_card(MemoryCard(id=str(i), session_id=str(i), content=text, kind="fact",
                                      valid_from="2023-01-01", observed_at="2023-01-01"))


def core(backend, **kwargs):
    return InteractiveMemory(llm=LLMChoice("openai", "scripted", "http://127.0.0.1:1/v1"),
                             backend=backend, verify=True, touch_on_answer=False,
                             fallback=FallbackConfig(enabled=False), **kwargs)


def test_override_leaves_first_draft_and_evidence_identical_and_does_not_leak():
    b = Backend()
    with core(b, verification_strategy="legacy") as mem:
        seed(mem)
        batches = []
        for expected, override in [("legacy", {}), ("claims", {"verification_strategy": "claims"}),
                                   ("legacy", {})]:
            b.calls.clear()
            result = mem.answer(QUESTION, as_of="2024-01-01", **override)
            review = result["meta"]["reader_verification"]
            assert (review["strategy"], review["initial"], review["revision"]) == (expected, "accepted", "not_attempted")
            assert result["answer"] == DRAFT and result["citations"] == [1]
            batches.append((b.calls.copy(), result["evidence"]))
        left, mid, right = batches
        assert left == right and left[1] == mid[1] and left[0][0] == mid[0][0]
        assert len(left[0]) == len(mid[0]) == 2
        assert left[0][1][1] == LEGACY_VERIFY_SYSTEM and mid[0][1][1] == VERIFY_SYSTEM
        assert len(left[0][1][3]) == 2 and len(mid[0][1][3]) == 1
        assert mem.verification_strategy == "legacy"


@pytest.mark.parametrize("strategy,kind,stages", [
    ("legacy", "retrieval", ["generate", "verify"]),
    ("claims", "abstain", ["generate", "verify", "generate", "verify"]),
])
def test_rejected_evidence_list_and_typed_revision(strategy, kind, stages):
    b = Backend("NO entity | instrument case")
    with core(b, verification_strategy=strategy) as mem:
        seed(mem)
        result = mem.answer(QUESTION, as_of="2024-01-01")
        assert [c[0] for c in b.calls] == stages
        assert (result["generated"], result["citation_status"], result["citations"]) == (False, kind, [])
        assert result["meta"]["reader_verification"]["initial"] == "rejected"
        if strategy == "legacy":
            assert result["degraded_to"] == "evidence" and "[1]" in result["answer"]
        else:
            assert result["degraded_to"] == ""
            assert result["meta"]["unsupported_question_part"] == "instrument case"


@pytest.mark.parametrize("strategy", ["legacy", "claims"])
def test_disabled_and_service_failure_do_not_turn_into_acceptance(strategy):
    b = Backend("error")
    with core(b, verification_strategy=strategy) as mem:
        seed(mem)
        mem.verify = False
        skipped = mem.answer(QUESTION, as_of="2024-01-01")
        assert skipped["meta"]["reader_verification"]["initial"] == "not_run"
        assert [c[0] for c in b.calls] == ["generate"]
        mem.verify = True
        failure = mem.answer(QUESTION, as_of="2024-01-01")
        assert failure["answer"] == DRAFT and failure["generated"]
        assert failure["meta"]["reader_verification"]["initial"] == "unavailable"
        assert mem._degrade_until > 0
        next_result = mem.answer(QUESTION)
        assert next_result["degraded_to"] == "evidence"
        assert [c[0] for c in b.calls] == ["generate", "generate", "verify"]


@pytest.mark.parametrize("strategy", ["legacy", "claims"])
def test_shared_json_schema_and_runtime_reach_kernel(strategy):
    doc = default_document()
    doc["storage"]["path"] = ":memory:"
    doc["memory"].update(verification_strategy=strategy)
    result = validate_document(doc)
    cfg = RuntimeConfig.from_document(result, env={})
    with cfg.create_memory() as mem:
        assert mem.verification_strategy == strategy
        assert mem.answer("Empty?")["meta"]["reader_verification"]["strategy"] == strategy
    schema = json.loads((ROOT / "src/lmem/schemas/config.schema.json").read_text(encoding="utf8"))
    assert schema_document() == schema
    assert schema["$defs"]["MemoryDocument"]["properties"]["verification_strategy"]["enum"] == ["legacy", "claims"]
    example = json.loads((ROOT / "configs/lmem.example.json").read_text(encoding="utf8"))
    assert validate_document(example)["memory"]["verification_strategy"] in ("legacy", "claims")


def test_invalid_strategy_stops_before_reads_or_model_calls():
    b = Backend()
    with core(b) as mem, pytest.raises(ValueError, match="verification_strategy"):
        mem.answer(QUESTION, verification_strategy="AUTO")
    assert b.calls == []
    with pytest.raises(ConfigValidationError, match="verification_strategy"):
        validate_document({"memory": {"verification_strategy": "auto"}})
    with pytest.raises(ValueError, match="verification_strategy"):
        HarnessConfig(verification_strategy="auto")


def test_omitted_settings_preserve_legacy_for_existing_installations():
    assert validate_document({})["memory"]["verification_strategy"] == "legacy"
    assert HarnessConfig().verification_strategy == "legacy"
    assert json.loads((ROOT / "configs/lmem.example.json").read_text(encoding="utf8"))["memory"]["verification_strategy"] == "legacy"
    assert load_config(ROOT / "configs/default.yaml").verification_strategy == "legacy"
    with core(Backend()) as mem:
        assert mem.verification_strategy == "legacy"
    with core(Backend(), harness_config=HarnessConfig(verification_strategy="claims")) as mem:
        assert mem.verification_strategy == "claims"


def test_overlapping_requests_keep_their_own_review_policy():
    barrier = Barrier(2, timeout=4)

    class Simultaneous(Backend):
        def complete(self, **kwargs):
            if kwargs["task"] == "generate":
                barrier.wait()
            return super().complete(**kwargs)

    b = Simultaneous()
    with core(b, verification_strategy="claims") as mem, ThreadPoolExecutor(max_workers=2) as pool:
        seed(mem)
        jobs = [pool.submit(mem.answer, QUESTION, as_of="2024-01-01", verification_strategy=policy)
                for policy in ("legacy", "claims")]
        reviews = [job.result()["meta"]["reader_verification"] for job in jobs]
        assert [(r["strategy"], r["scope"]) for r in reviews] == [
            ("legacy", "whole_packet"), ("claims", "cited_claims")]
        assert sorted(c[1] for c in b.calls if c[0] == "verify") == sorted([LEGACY_VERIFY_SYSTEM, VERIFY_SYSTEM])


def test_both_policies_share_abstention_retry_and_evidence_packet():
    class Retry(Backend):
        def complete(self, **kwargs):
            result = super().complete(**kwargs)
            if kwargs["extra"]["reader_stage"] == "initial":
                abstain = AnswerObj(answer=ABSTAIN, abstained=True)
                return Completion(text=abstain.model_dump_json(), data=abstain)
            return result

    batches = []
    for policy in ("legacy", "claims"):
        b = Retry()
        with core(b, verification_strategy=policy) as mem:
            seed(mem)
            for i in range(12):
                mem.store.add_card(MemoryCard(id="noise"+str(i), kind="fact", content=f"Docking log {i}.",
                                              session_id="other", valid_from="2023-01-01", observed_at="2023-01-01"))
            out = mem.answer(QUESTION, as_of="2024-01-01")
            assert out["meta"]["retried"] and out["meta"]["recovered"]
            assert [c[0] for c in b.calls] == ["generate", "generate", "verify"]
            batches.append((b.calls[:2], out["evidence"]))
    assert batches[0] == batches[1]


@pytest.mark.parametrize("citation,scope_length", [(2, 1), (999, 2)])
def test_claim_format_error_does_not_assign_a_new_source(citation, scope_length):
    class Mismatched(Backend):
        def complete(self, **kwargs):
            response = super().complete(**kwargs)
            if kwargs["task"] == "generate":
                obj = AnswerObj(answer=DRAFT, confidence=0.9,
                                claims=[{"claim": "A brown sleeve.", "citations": [citation]}])
                return Completion(text=obj.model_dump_json(), data=obj)
            return response

    b = Mismatched("YES")
    with core(b, verification_strategy="claims") as mem:
        seed(mem)
        out = mem.answer(QUESTION)
    assert out["answer"] == DRAFT and out["citation_status"] == "unattributed"
    assert out["citations"] == [] and out["claim_citations"] == []
    assert len(b.calls[1][3]) == scope_length
    if citation == 2:
        assert b.calls[1][3] == [out["evidence"][1]["id"]]


def test_yaml_harness_keeps_legacy_gate_and_allows_local_override(tmp_path):
    path = tmp_path / "old.yaml"
    path.write_text("backend: mock\nstore_path: ':memory:'\nverification_strategy: legacy\n", encoding="utf8")
    b = Backend()
    with patch("lmem.pipeline.harness.make_backend", return_value=b):
        h = MemoryHarness(load_config(str(path)))
    try:
        h.core.verify = True
        seed(h.core)
        for policy, override in [("legacy", {}), ("claims", {"verification_strategy": "claims"}),
                                 ("legacy", {})]:
            b.calls.clear()
            result = h.answer(QUESTION, as_of="2024-01-01", **override)
            assert result.answer == DRAFT and result.gate_action == "pass"
            assert result.reader_verification["strategy"] == policy
            assert [c[0] for c in b.calls] == (["generate"] if policy == "legacy" else ["generate", "verify"])
        h.cfg.verification_strategy = "claims"
        assert h.answer(QUESTION).reader_verification["initial"] == "accepted"
    finally:
        h.close()
