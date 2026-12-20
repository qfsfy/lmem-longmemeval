"""答案生成：证据打包 + 结构化输出（引用 / 置信度 / 弃权标记）。"""

from __future__ import annotations

import json
import re
from functools import partial
from dataclasses import dataclass
from pydantic import BaseModel, Field, StrictInt, ValidationError, field_validator
from typing import Optional

from ..config import ModelConfig
from ..llm.client import BaseBackend
from ..memory.schema import MemoryCard

from systems.prompts import GEN_SYSTEM_V3, SOURCE_QUOTE_INSTRUCTIONS, build_prompt, evidence_lines

GEN_SYSTEM = GEN_SYSTEM_V3

CLAIM_INSTRUCTIONS = (
    "\nReturn JSON with answer, claims, abstained, and confidence. Keep answer in the "
    "question's language without citation markers. For each factual conclusion, copy "
    "the entire sentence or clause from answer into claims[].claim and list ONLY the numbered memories "
    "supporting that conclusion in claims[].citations. If evidence is insufficient, "
    "abstain and leave claims empty."
)

REVISION_SYSTEM = (
    "Revise the answer using only the numbered memories. Match the requested person, object, "
    "time and quantity. Check units and operands. Answer each requested part, explicitly marking "
    "a part whose evidence is missing. Separate event dates from observation dates and suggestions "
    "from completed events. Use enough sentences for the requested answer. Keep original source "
    "numbers and cite only evidence that supports each complete factual conclusion."
)

REVISION_OUTPUT_RULES = (
    "\nReturn JSON with answer, claims, abstained and confidence. If any independent requested part "
    "is supported, answer it, name which requested parts remain unknown, and set abstained=false. "
    "For each supported factual conclusion, copy its entire clause verbatim into claims[].claim "
    "and list only its supporting original evidence numbers in claims[].citations. A statement of "
    "missing evidence need not be assigned a source. Set abstained=true and leave claims empty "
    "only when none of the requested parts can be answered."
)

_REPAIR_GUIDANCE = {
    "entity": "Match the specific subject, object and action in the question.",
    "time": "Match each requested time point and distinguish event and observation dates.",
    "unit": "Return the requested unit, distinguishing a total, a rate and a per-item value.",
    "calculation": "Check every operand against its evidence and recompute the requested result.",
    "missing_part": "Answer each requested part, stating which part cannot be determined.",
    "unsupported": "Separate supported facts from suggestions and unknowns.",
    "citation": "Cite only entries that support the entire associated factual clause.",
}


@dataclass(frozen=True)
class ReaderVerdict:
    quality: float
    issue: str = ""
    question_part: str = ""
    checks: int = 0

    @property
    def status(self):
        return {1.0: "accepted", 0.0: "rejected"}.get(self.quality, "unavailable")

    def revision_note(self):
        return json.dumps({"issue": self.issue, "check": _REPAIR_GUIDANCE[self.issue],
                           "question_part": self.question_part}, ensure_ascii=False)


def parse_verdict(text, question):
    first = (text or "").strip().splitlines()
    line = first[0].strip() if first else ""
    if line.lower().rstrip(".!") == "yes":
        return ReaderVerdict(1.0)
    if not re.match(r"no\b", line, re.I):
        return ReaderVerdict(0.5)
    problem, _, phrase = line[2:].partition("|")
    issue = problem.strip(" :.,<>[]!-").lower()
    phrase = phrase.strip(' "\'“”')
    # Only text actually requested by the user may be returned or passed into repair.
    span = re.search(re.escape(phrase), question, re.I) if phrase and len(phrase) <= 110 else None
    return ReaderVerdict(0.0, issue if issue in _REPAIR_GUIDANCE else "", span[0] if span else "")


def reader_checks(answer, count, as_of):
    """Isolate each cited evidence set; carry the original numbering across checks."""
    grouped = {}
    mapped = answer.supported_claims(count)
    for claim in mapped:
        key = tuple(sorted(claim["citations"]))
        grouped.setdefault(key, []).append(claim["claim"])
    for indices, claims in grouped.items():
        scope = "entire draft" if claims == [answer.answer] else claims
        yield indices, json.dumps({"date_of_question": as_of, "draft_answer": answer.answer,
                                   "check_these_claims": scope}, ensure_ascii=False)
    # A legacy draft can have no mappings, or it can have a second factual
    # clause with no citation. Check just the remainder against the packet;
    # this check never assigns that clause a source in the public result.
    remainder = answer.answer
    for text in sorted({claim["claim"] for claim in mapped}, key=len, reverse=True):
        remainder = remainder.replace(text, " ")
    words = re.findall(r"[^\W_]+", remainder.casefold())
    if mapped and all(w in {"and", "but", "or", "also", "however", "和", "及", "而", "且", "但"} for w in words):
        return
    if words:
        # A wording mismatch is a missing attribution, not a factual verdict.
        # Preserve every usable ID the model actually proposed for unmatched
        # clauses. An unrelated retrieved memory cannot validate a bad link.
        checked = {(claim["claim"], tuple(sorted(claim["citations"]))) for claim in mapped}
        proposed = {}
        for claim in answer.claims:
            refs = tuple(sorted({i for i in claim.citations if 1 <= i <= count}))
            if refs and (claim.claim.strip(), refs) not in checked:
                proposed.setdefault(refs, []).append(claim.claim)
        full = tuple(range(1, count + 1))
        if len(proposed) > 1:
            for refs, suggestions in proposed.items():
                yield refs, json.dumps({
                    "date_of_question": as_of, "draft_answer": answer.answer,
                    "suggested_wording": suggestions,
                    "check": "Check only what the draft actually asserts in common with this wording. "
                             "If asserted, these sources must support it. The wording adds no facts.",
                }, ensure_ascii=False)
        # With one proposed support set, check the actual words of the answer
        # directly against it. With no valid IDs, review the body using the
        # bounded packet while leaving the public citation list empty.
        packet = next(iter(proposed)) if len(proposed) == 1 else full
        yield packet, json.dumps({
            "date_of_question": as_of, "draft_answer": answer.answer,
            "check_unattributed_part": remainder.strip() if mapped else "entire draft",
        }, ensure_ascii=False)


def with_reader_feedback(prompt, verdict):
    head, marker, memories = prompt.partition("\nMemories:\n")
    return (head + "\nReview found a problem. Re-answer using the same memories and their original "
            "numbers. Correct the indicated part, or acknowledge missing evidence.\n"
            + verdict.revision_note() + marker + memories)


class ClaimCitation(BaseModel):
    claim: str
    citations: list[StrictInt]


class AnswerObj(BaseModel):
    answer: str = ""
    claims: list[ClaimCitation] = Field(default_factory=list)
    citations: list[int] = Field(default_factory=list)
    confidence: float = 0.5
    abstained: bool = False

    @field_validator("claims", mode="before")
    @classmethod
    def keep_well_formed_claims(cls, value):
        # A malformed citation affects that attribution, not the answer text.
        valid = []
        for item in value if isinstance(value, list) else ():
            try:
                valid.append(ClaimCitation.model_validate(item))
            except ValidationError:
                continue
        return valid

    def supported_claims(self, count: int) -> list[dict]:
        if self.abstained:
            return []
        claims = []
        for item in self.claims:
            claim = item.claim.strip()
            ids = list(dict.fromkeys(item.citations))
            if not claim or not ids or any(i < 1 or i > count for i in ids):
                continue
            # A matching name inside a longer assertion does not ground that assertion.
            boundaries = ".!?;,:。！？；，：\n"
            for match in re.finditer(re.escape(claim), self.answer):
                before = self.answer[:match.start()].rstrip(" \t")
                after = self.answer[match.end():].lstrip(" \t")
                if before and before[-1] not in boundaries:
                    continue
                if after and claim[-1] not in boundaries and after[0] not in boundaries:
                    continue
                claims.append({"claim": claim, "citations": ids})
                break
        return claims

    def claims_cover_answer(self, claims: list[dict]) -> bool:
        remaining = self.answer
        for text in sorted({item["claim"] for item in claims}, key=len, reverse=True):
            remaining = remaining.replace(text, "")
        return bool(claims) and not any(c.isalnum() for c in remaining)


def build_context(cards: list[MemoryCard], *, question: str = "") -> str:
    return "\n".join(evidence_lines(cards, question=question)) if cards else "(none)"


def generate_answer(
    backend: BaseBackend,
    model_cfg: ModelConfig,
    question: str,
    cards: list[MemoryCard],
    as_of: Optional[str] = None,
    qtype: str = "",
    *, evidence_budgeted: bool = False, fast_fail: bool = False, reader_feedback=None,
    answer_budget=None, typed_memory=False,
) -> AnswerObj:
    if not evidence_budgeted:
        from systems.evidence import budget_evidence
        cards, _ = budget_evidence(cards, question)
    evidence_briefs = [c.brief(cite=i + 1) for i, c in enumerate(cards)]
    user = build_prompt(cards, question, as_of, "" if reader_feedback else qtype,
                        typed_memory=typed_memory and not reader_feedback)
    if reader_feedback:
        user = with_reader_feedback(user, reader_feedback)
    quote_rules = SOURCE_QUOTE_INSTRUCTIONS if any(c.kind == "source_excerpt" for c in cards) else ""
    complete = backend.complete if answer_budget is None else partial(answer_budget.complete, backend)
    comp = complete(
        task="generate",
        model_cfg=model_cfg,
        system=(REVISION_SYSTEM if reader_feedback else GEN_SYSTEM) + quote_rules
               + (REVISION_OUTPUT_RULES if reader_feedback else CLAIM_INSTRUCTIONS),
        user=user,
        schema=AnswerObj,
        extra={"evidence": evidence_briefs, "question": question, "abstain_hint": not cards,
               "reader_stage": "revision" if reader_feedback else "initial"},
        fast_fail=fast_fail,
    )
    if comp.data is None:
        if fast_fail:
            raise ValueError("模型结构化输出无法解析")
        return AnswerObj(answer="生成失败：模型输出无法解析。", confidence=0.0, abstained=True)
    answer = comp.data
    answer.citations = list(dict.fromkeys(
        i for claim in answer.supported_claims(len(cards)) for i in claim["citations"]))
    return answer
