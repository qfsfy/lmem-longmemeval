"""Backward compatible Python API backed by the shared memory kernel."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional
from ..config import HarnessConfig, load_config
from ..llm.client import make_backend
from ..memory.schema import Session
from ..verification import VerificationStrategy


@dataclass
class HarnessAnswer:
    question: str
    answer: str
    citations: list[int] = field(default_factory=list)
    confidence: float = 0.0
    abstained: bool = False
    qtype: str = ""
    route: str = ""           # flash / flash->flagship
    model_used: str = ""
    gate_action: str = "pass"
    coverage: float = 0.0
    evidence: list[dict] = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)
    claim_citations: list[dict] = field(default_factory=list)
    reader_verification: dict = field(default_factory=dict)

    def meta_brief(self) -> dict:
        return {
            "qtype": self.qtype, "route": self.route, "model": self.model_used,
            "confidence": round(self.confidence, 2), "coverage": round(self.coverage, 2),
            "abstained": self.abstained, "gate": self.gate_action,
            "n_evidence": len(self.evidence), "timings_ms": self.timings_ms,
        }


class MemoryHarness:
    """Preserve result shapes while delegating behavior to one shared core."""

    def __init__(self, config: Optional[HarnessConfig] = None) -> None:
        from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
        from ..memory.strength import load_decay_config

        self.cfg = config or load_config()
        backend = make_backend(self.cfg)
        try:
            self.core = InteractiveMemory(
                llm=LLMChoice(protocol=self.cfg.effective_backend()),
                embed=EmbedChoice(tier="none"),
                backend=backend, owns_backend=True,
                store_path=self.cfg.store_path or ":memory:",
                space=self.cfg.space, verification_strategy=self.cfg.verification_strategy,
                model_config=self.cfg.flash, harness_config=self.cfg,
                decay_cfg=load_decay_config(base=self.cfg.retriever.decay),
            )
        except BaseException:
            backend.close()
            raise
        self.backend = self.core.backend
        self.store = self.core.store
        from ..memory.retriever import Retriever
        self.retriever = Retriever(self.store, self.backend, self.cfg.flash, self.cfg.retriever)

    def _sync_config(self) -> None:
        # The original facade permits modifying cfg between calls. Keep those
        # edits live without creating a second extraction/retrieval policy.
        self.core.harness_config = self.cfg
        self.core._injected_model_config = self.cfg.flash
        self.core.atoms.supersede_on_conflict = self.cfg.writer.supersede_on_conflict
        self.core.atoms._capacity_override = self.cfg.writer.capacity
        self.retriever.cfg = self.cfg.retriever
        self.retriever.flash_cfg = self.cfg.flash

    def add_session(self, session: Session) -> dict:
        self._sync_config()
        started = time.perf_counter()
        out = self.core.ingest_session(session)
        out["latency_ms"] = int((time.perf_counter() - started) * 1000)
        return out

    def add_text(self, text: str, session_id: Optional[str] = None,
                 date: Optional[str] = None) -> dict:
        from ..memory.schema import Turn
        from ..memory.timebase import today_iso
        from uuid import uuid4
        return self.add_session(Session(
            session_id=session_id or f"adhoc-{uuid4().hex}",
            date=date or today_iso(), turns=[Turn(role="user", content=text)],
        ))

    def answer(self, question: str, as_of: Optional[str] = None, *,
               valid_at: Optional[str] = None, known_at: Optional[str] = None,
               verification_strategy: VerificationStrategy | None = None) -> HarnessAnswer:
        self._sync_config()
        policy = self.cfg.verification_strategy if verification_strategy is None else verification_strategy
        result = self.core.answer(question, as_of=as_of, valid_at=valid_at, known_at=known_at,
                                  verification_strategy=policy)
        meta = result["meta"]
        return HarnessAnswer(
            question=question, answer=result["answer"],
            citations=result.get("citations", []),
            claim_citations=result.get("claim_citations", []),
            confidence=meta.get("confidence", 0.0),
            abstained=meta.get("abstained", False), qtype=meta.get("qtype", ""),
            route=meta.get("route", ""), model_used=meta.get("model_used", ""),
            gate_action=meta.get("gate_action", "pass"),
            coverage=meta.get("coverage", 0.0), evidence=result.get("evidence", []),
            timings_ms=meta.get("timings_ms", {}),
            reader_verification=meta.get("reader_verification", {}),
        )

    def stats(self) -> dict:
        return {**self.core.stats(), "backend": self.cfg.effective_backend(),
                "models": {"flash": self.cfg.flash.name,
                           "flagship": self.cfg.flagship.name},
                "router": self.cfg.router.strategy}

    def reset(self) -> None:
        self.core.reset()

    def close(self) -> None:
        self.core.close()

    def __enter__(self) -> "MemoryHarness":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
