"""答案生成：证据打包 + 结构化输出（引用 / 置信度 / 弃权标记）。"""

from __future__ import annotations

from pydantic import BaseModel, Field
from typing import Optional

from ..config import ModelConfig
from ..llm.client import BaseBackend
from ..memory.schema import MemoryCard

from systems.prompts import GEN_SYSTEM_V3, build_prompt, evidence_lines

GEN_SYSTEM = GEN_SYSTEM_V3


class AnswerObj(BaseModel):
    answer: str = ""
    citations: list[int] = Field(default_factory=list)
    confidence: float = 0.5
    abstained: bool = False


def build_context(cards: list[MemoryCard]) -> str:
    return "\n".join(evidence_lines(cards)) if cards else "(none)"


def generate_answer(
    backend: BaseBackend,
    model_cfg: ModelConfig,
    question: str,
    cards: list[MemoryCard],
    as_of: Optional[str] = None,
    qtype: str = "",
    *, evidence_budgeted: bool = False, fast_fail: bool = False,
) -> AnswerObj:
    if not evidence_budgeted:
        from systems.evidence import budget_evidence
        cards, _ = budget_evidence(cards, question)
    evidence_briefs = [c.brief(cite=i + 1) for i, c in enumerate(cards)]
    user = build_prompt(cards, question, as_of, qtype)
    comp = backend.complete(
        task="generate",
        model_cfg=model_cfg,
        system=GEN_SYSTEM + (
            "\nReturn the AnswerObj JSON schema. Keep the answer itself citation-free; "
            "citations contains the supporting snippet numbers. confidence describes "
            "support for the answer; set abstained=true when the information is absent."
        ),
        user=user,
        schema=AnswerObj,
        extra={"evidence": evidence_briefs, "question": question, "abstain_hint": not cards},
        fast_fail=fast_fail,
    )
    if comp.data is None:
        if fast_fail:
            raise ValueError("模型结构化输出无法解析")
        return AnswerObj(answer="生成失败：模型输出无法解析。", confidence=0.0, abstained=True)
    answer = comp.data
    answer.citations = list(dict.fromkeys(
        i for i in answer.citations if 1 <= i <= len(cards)))
    return answer
