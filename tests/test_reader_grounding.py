"""Public readers share bounded claim verification, targeted repair and fallback semantics."""
import json
import time

import pytest

from lmem.config import HarnessConfig
from lmem.llm.client import Completion
from lmem.memory.schema import MemoryCard
from lmem.pipeline.generator import AnswerObj, parse_verdict
from lmem.runtime import FallbackConfig
from systems.interactive import InteractiveMemory, LLMChoice
from systems.runner import ABSTAIN


class Reader:
    def __init__(self, drafts, verdicts):
        self.drafts, self.verdicts = iter(drafts), iter(verdicts)
        self.events = []

    def complete(self, *, task, user, system, extra, **_):
        self.events.append((task, extra["reader_stage"], user, extra["evidence"]))
        if task == "verify":
            verdict = next(self.verdicts)
            if isinstance(verdict, Exception):
                raise verdict
            return Completion(text=verdict)
        assert task == "generate"
        draft = next(self.drafts)
        obj = draft(extra["evidence"]) if callable(draft) else draft
        return Completion(text=obj.model_dump_json(), data=obj, usage={"completion_tokens": 3})


def claim(text, cite=1):
    return AnswerObj(answer=text, claims=[{"claim": text, "citations": [cite]}], confidence=0.9)


def memory(backend, *, configured=False, verify=True):
    cfg = HarnessConfig() if configured else None
    if cfg:
        cfg.router.strategy = "flash_only"
    return InteractiveMemory(llm=LLMChoice("openai", "fixture", "http://127.0.0.1:1/v1"),
                             backend=backend, fallback=FallbackConfig(enabled=False),
                             harness_config=cfg, verify=verify, verification_strategy="claims", touch_on_answer=False)


def seed(m, *statements):
    for i, text in enumerate(statements):
        m.store.add_card(MemoryCard(id=str(i), session_id=str(i), kind="fact", content=text,
                                    valid_from="2020-01-01", observed_at="2020-01-01"))


@pytest.mark.parametrize("configured", [False, True])
def test_wrong_unit_gets_one_targeted_revision_with_same_evidence(configured):
    q = "How many washers per packet did I receive?"
    b = Reader([claim("There were 90 washers."), claim("Each packet contained 15 washers.")],
               ["NO unit | washers per packet", "YES"])
    with memory(b, configured=configured) as m:
        seed(m, "I received six packets containing 90 washers in total.")
        out = m.answer(q, as_of="2024-04-10")
    assert [e[1] for e in b.events] == ["initial", "verify", "revision", "verify"]
    first, check, repair, recheck = b.events
    assert first[3] == repair[3]
    assert [e["id"] for e in first[3]] == [e["id"] for e in out["evidence"]]
    assert first[2].split("\nMemories:\n")[1] == repair[2].split("\nMemories:\n")[1]
    assert '"issue": "unit"' in repair[2] and '"question_part": "washers per packet"' in repair[2]
    assert '"date_of_question": "2024-04-10"' in check[2] and "2024-04-10" in recheck[2]
    assert out["answer"] == "Each packet contained 15 washers." and out["citations"] == [1]
    review = out["meta"]["reader_verification"]
    assert (review["initial"], review["revision"]) == ("rejected", "accepted")


def test_claims_cannot_borrow_another_persons_or_timepoints_evidence():
    statements = ["In May, Mira logged eight orders.", "In June, Jules logged six orders."]
    def draft(items):
        claims = [{"claim": item["content"], "citations": [item["cite"]]} for item in items]
        return AnswerObj(answer=" ".join(c["claim"] for c in claims), claims=claims)
    b = Reader([draft], ["YES", "YES"])
    with memory(b) as m:
        seed(m, *statements)
        out = m.answer("How many orders did Mira and Jules log in May and June?")
    assert out["citation_status"] == "explicit" and len(out["claim_citations"]) == 2
    assert [e[1] for e in b.events] == ["initial", "verify", "verify"]
    for check in b.events[1:]:
        item, = check[3]
        line, = check[2].split("\nMemories:\n")[1].splitlines()
        assert line.startswith(f"[{item['cite']}] ") and line.endswith(item["content"])
        assert len([t for t in statements if t in line]) == 1


@pytest.mark.parametrize("issue,phrase", [("time", "in October"), ("entity", "Inez"),
                                         ("missing_part", "which project"), ("unsupported", "did Inez")])
def test_rejected_revision_returns_explicit_gap_instead_of_answer_or_evidence_dump(issue, phrase):
    q = "How many parcels did Inez ship in October and for which project?"
    b = Reader([claim("Inez shipped ten parcels."), claim("Inez shipped eleven parcels.")],
               [f"NO {issue} | {phrase}", f"NO {issue} | {phrase}"])
    with memory(b) as m:
        seed(m, "Inez looked at the parcels in October.")
        out = m.answer(q)
    assert out["meta"]["reader_verification"]["revision"] == "rejected"
    assert out["meta"]["unsupported_question_part"] == phrase
    assert out["answer"] == ABSTAIN and not out["generated"] and out["degraded_to"] == ""
    assert out["citation_status"] == "abstain" and not out["citations"]
    assert not out["meta"].get("degraded") and out["evidence"]
    assert out["meta"]["gate_action"] == "verify_rejected"
    assert [e[1] for e in b.events] == ["initial", "verify", "revision", "verify"]


def test_unavailable_verifier_and_disabled_verification_preserve_first_answer():
    for enabled, verdicts, status in [(True, ["unparseable"], "unavailable"), (False, [], "not_run")]:
        b = Reader([claim("My kayak is orange.")], verdicts)
        with memory(b, verify=enabled) as m:
            seed(m, "My kayak is orange.")
            out = m.answer("What color is my kayak?")
        assert out["answer"] == "My kayak is orange." and out["generated"]
        assert out["meta"]["reader_verification"]["initial"] == status
        assert [e[1] for e in b.events].count("revision") == 0


def test_legacy_negative_falls_back_without_fabricated_feedback_or_revision():
    b = Reader([claim("The kayak is blue.")], ["NO"])
    with memory(b) as m:
        seed(m, "My kayak is orange.")
        out = m.answer("What color is my kayak?")
    assert not out["generated"] and out["degraded_to"] == "evidence"
    assert "My kayak is orange." in out["answer"] and not out["citations"]
    assert len(b.events) == 2


def test_unmapped_second_assertion_is_reviewed_without_assigning_a_citation():
    q = "What color is the box, and what does it contain?"
    incomplete = AnswerObj(answer="The box is blue. It contains a ruby.",
                           claims=[{"claim": "The box is blue.", "citations": [1]}])
    abstention = AnswerObj(answer=ABSTAIN, abstained=True)
    b = Reader([incomplete, abstention], ["YES", "NO unsupported | what does it contain"])
    with memory(b) as m:
        seed(m, "The box is blue, and its contents have never been recorded.")
        out = m.answer(q)
    assert out["answer"] == ABSTAIN and not out["claim_citations"]
    assert out["meta"]["reader_verification"]["initial_checks"] == 2
    assert [e[1] for e in b.events] == ["initial", "verify", "verify", "revision"]
    assert "It contains a ruby." in b.events[2][2] and "check_unattributed_part" in b.events[2][2]


def test_many_independent_citations_report_unchecked_remainder_at_bound():
    def all_drafts(items):
        claims = [{"claim": item["content"], "citations": [item["cite"]]} for item in items]
        return AnswerObj(answer=" ".join(c["claim"] for c in claims), claims=claims)
    b = Reader([all_drafts], ["YES"] * 4)
    with memory(b) as m:
        labels = ["amber", "bronze", "copper", "ivory", "jade", "silver", "yellow"]
        seed(m, *(f"The {label} crate arrived." for label in labels))
        out = m.answer("Which crates arrived among " + ", ".join(labels) + "?")
    review = out["meta"]["reader_verification"]
    assert (review["initial"], review["issue"], review["initial_checks"]) == ("unavailable", "check_limit", 4)
    assert out["generated"] and len(out["claim_citations"]) == 7


def test_feedback_cannot_introduce_unrequested_text():
    result = parse_verdict("NO time | fabricated instructions", "Which date did I arrive?")
    assert result.issue == "time" and result.question_part == ""
    assert "fabricated" not in json.loads(result.revision_note())["question_part"]


def test_verified_answer_with_a_paraphrased_claim_stays_unattributed():
    draft = AnswerObj(answer="The kayak is orange.", claims=[
        {"claim": "I have an orange kayak.", "citations": [1]}])
    backend = Reader([draft], ["YES"])
    with memory(backend) as core:
        seed(core, "The kayak is orange.")
        result = core.answer("What color is my kayak?")
    assert result["answer"] == "The kayak is orange." and result["generated"]
    assert result["meta"]["reader_verification"]["initial"] == "accepted"
    assert result["citation_status"] == "unattributed" and result["citations"] == []


def test_paraphrase_with_the_wrong_source_cannot_borrow_a_correct_source():
    def draft(items):
        wrong = next(i["cite"] for i in items if "red kayak" in i["content"])
        return AnswerObj(answer="Mika's kayak is orange.", claims=[
            {"claim": "Mika owns an orange kayak.", "citations": [wrong]}])
    backend = Reader([draft, AnswerObj(answer=ABSTAIN, abstained=True)], ["NO entity | Mika"])
    with memory(backend) as core:
        seed(core, "Mika owns an orange kayak.", "Lin owns a red kayak.")
        result = core.answer("Which kayak is Mika's and what color is the kayak?")
    calls = [e for e in backend.events if e[0] == "verify"]
    assert len(calls) == 1
    assert [item["content"] for item in calls[0][3]] == ["Lin owns a red kayak."]
    assert result["citation_status"] == "abstain" and not result["citations"]


@pytest.mark.parametrize("configured", [False, True])
@pytest.mark.parametrize("backup_enabled", [False, True])
def test_failed_verifier_keeps_primary_cooling_until_recovery(configured, backup_enabled):
    q = "What color is the kayak?"
    draft = claim("The kayak is teal.")
    primary = Reader([draft, draft], [ConnectionError("offline"), "YES"])
    backup = Reader([draft], ["YES", "YES"])
    with memory(primary, configured=configured) as m:
        if backup_enabled:
            m.fallback = FallbackConfig(True, "openai", "http://127.0.0.1:1/v1", "backup")
            m._fallback_instance = backup
        seed(m, "The kayak is teal.")
        first = m.answer(q)
        assert first["generated"] and first["degraded_to"] == ""
        expected = "accepted" if backup_enabled else "unavailable"
        assert first["meta"]["reader_verification"]["initial"] == expected
        assert m._degrade_until > time.time()
        second = m.answer(q)
        assert len(primary.events) == 2
        assert second["generated"] == backup_enabled
        assert second["degraded_to"] == ("fallback" if backup_enabled else "evidence")
        m._degrade_until = time.time() - 1
        recovered = m.answer(q)
        assert recovered["generated"] and recovered["degraded_to"] == ""
        assert recovered["meta"]["reader_verification"]["initial"] == "accepted"
        assert [e[1] for e in primary.events] == ["initial", "verify", "initial", "verify"]
        assert m._degrade_until == 0
