"""稠密索引（中立模块）：card_id -> 归一化向量矩阵，embedder 可插拔。"""

from __future__ import annotations

import numpy as np

from lmem.memory.schema import MemoryCard


def _l2(mat: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(n, 1e-9)


class DenseIndex:
    """组内稠密索引；index=None 的调用方（V1/V4）不使用本类（纯词法降级）。"""

    def __init__(self, embedder=None) -> None:
        if embedder is None:
            from systems.embedders import make_embedder
            embedder = make_embedder()
        self.embedder = embedder
        self.ids: list[str] = []
        self.mat: np.ndarray | None = None

    def add(self, cards: list[MemoryCard]) -> None:
        if not cards:
            return
        texts = [c.content for c in cards]
        vecs = self.embedder.embed(texts)
        mat = _l2(np.array(vecs, dtype=np.float32))
        self.ids.extend(c.id for c in cards)
        self.mat = mat if self.mat is None else np.vstack([self.mat, mat])

    def search(self, question: str, allowed: set[str], k: int) -> list[tuple[str, float]]:
        if self.mat is None or not self.ids:
            return []
        q = _l2(np.array(list(self.embedder.query_embed([question])), dtype=np.float32))[0]
        sims = self.mat @ q
        order = np.argsort(-sims)
        out: list[tuple[str, float]] = []
        for idx in order:
            cid = self.ids[idx]
            if cid in allowed:
                out.append((cid, float(sims[idx])))
            if len(out) >= k:
                break
        return out
