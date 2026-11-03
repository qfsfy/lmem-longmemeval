"""读取管线：查询分析 → 多路召回 → 证据打包 + 覆盖率评估。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from pydantic import BaseModel, Field

from ..config import ModelConfig
from ..llm.client import BaseBackend
from ..textutils import tokenize
from .schema import MemoryCard
from .store import MemoryStore


class QueryAnalysis(BaseModel):
    qtype: str = Field(default="single_session_user", description="题型分类")
    entities: list[str] = Field(default_factory=list)
    time_expressions: list[str] = Field(default_factory=list)
    subqueries: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)


@dataclass
class Evidence:
    cards: list[MemoryCard] = field(default_factory=list)
    coverage: float = 0.0
    analysis: Optional[QueryAnalysis] = None

    def briefs(self) -> list[dict]:
        return [c.brief(cite=i + 1) for i, c in enumerate(self.cards)]


class Retriever:
    def __init__(self, store: MemoryStore, backend: BaseBackend, flash_cfg: ModelConfig,
                 retriever_cfg) -> None:
        self.store = store
        self.backend = backend
        self.flash_cfg = flash_cfg
        self.cfg = retriever_cfg

    def analyze(self, question: str) -> QueryAnalysis:
        from systems.query import analyze_query_rules
        info = analyze_query_rules(question)
        return QueryAnalysis(qtype=info["qtype"],
                             keywords=list(dict.fromkeys(tokenize(question))))

    def retrieve(self, question: str, as_of: Optional[str] = None) -> Evidence:
        from systems.retrieval import hybrid_retrieve, evidence_coverage
        ev = hybrid_retrieve(self.store, None, question, as_of,
                             bm25_top_k=self.cfg.bm25_top_k,
                             profile_max=self.cfg.profile_max,
                             as_of_filter=self.cfg.as_of_filter)
        return Evidence(cards=ev.cards, coverage=evidence_coverage(ev),
                        analysis=QueryAnalysis(qtype=ev.info["qtype"],
                            keywords=list(dict.fromkeys(tokenize(question)))))

    @staticmethod
    def _coverage(hit_cards: list[MemoryCard]) -> float:
        # Retained for callers that already hold relevant lexical hits.
        return min(1.0, 0.45 + 0.05 * len(hit_cards)) if hit_cards else 0.0
