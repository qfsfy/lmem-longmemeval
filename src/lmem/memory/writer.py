"""Compatibility functions for the shared grounded write pipeline."""
from __future__ import annotations
from ..config import ModelConfig
from ..llm.client import AnthropicMessagesBackend, BaseBackend, MockBackend
from .schema import MemoryCard, Session
from .store import MemoryStore


def delete_session_cards(store: MemoryStore, session_id: str) -> int:
    """会话级幂等清理的唯一实现（design §2.3 遗忘安全契约）：
    删除该会话旧卡、保留 forgotten 卡，防物理删除遗忘历史。

    放在写入管线层而非 store：store/forget 链路按测试契约
    （test_no_physical_delete_in_forget_chain）不得出现物理删卡语句。
    执行经 store.run_write（Bug1：进程内串行 + 跨进程锁竞争有界重试，
    写入风暴持锁时不再裸抛 OperationalError 丢清理）。
    """
    def _op() -> int:
        cur = store.conn.execute(
            "DELETE FROM cards WHERE session_id=? AND forget_request_id IS NULL",
            (session_id,))
        store.conn.commit()
        store._dirty = True
        return cur.rowcount
    return store.run_write(_op)


def extract_cards(backend: BaseBackend, model_cfg: ModelConfig,
                  session: Session) -> list[MemoryCard]:
    """Extract grounded cards without opening or mutating a memory store."""
    from systems.write import atom_to_card, extract_atoms_with_status
    result = extract_atoms_with_status(backend, model_cfg, session)
    return [atom_to_card(atom, session) for atom in result.atoms]


def apply_conflicts(store: MemoryStore, new_cards: list[MemoryCard], date: str,
                    supersede_on_conflict: bool = True) -> list[str]:
    """Apply the core's scoped conflict policy to cards already stored."""
    from systems.write import supersede_conflicts
    return supersede_conflicts(store, new_cards, date,
                               enabled=supersede_on_conflict)


def ingest_session(store: MemoryStore, backend: BaseBackend,
                   model_cfg: ModelConfig, session: Session,
                   supersede_on_conflict: bool = True) -> dict:
    """Use the same ingestion lifecycle as CLI, GUI, MCP and Python API.

    The caller retains ownership of its store and backend. Failed extraction
    keeps existing memories; source provenance and deferred inputs are retained.
    """
    from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
    with InteractiveMemory(
        llm=LLMChoice(protocol=("mock" if isinstance(backend, MockBackend)
                               else "anthropic" if isinstance(backend, AnthropicMessagesBackend)
                               else "openai")),
        embed=EmbedChoice(tier="none"), store=store, backend=backend,
        owns_store=False, owns_backend=False, model_config=model_cfg,
        decay_cfg=store.decay_cfg,
        supersede_on_conflict=supersede_on_conflict,
    ) as core:
        return core.ingest_session(session)
