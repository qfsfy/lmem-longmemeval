"""稠密索引（中立模块）：card_id -> 归一化向量矩阵，embedder 可插拔。"""

from __future__ import annotations

import numpy as np
import time

from lmem.memory.schema import MemoryCard


def _l2(mat: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(n, 1e-9)


class DenseIndex:
    """组内稠密索引；index=None 的调用方（V1/V4）不使用本类（纯词法降级）。"""

    def __init__(self, embedder=None, *, cooldown_s: float = 30.0) -> None:
        self._owns_embedder = embedder is None
        self._closed = False
        if embedder is None:
            from systems.embedders import make_embedder
            embedder = make_embedder()
        self.embedder = embedder
        self.ids: list[str] = []
        self.mat: np.ndarray | None = None
        self.last_error: str = ""
        self._retry_at = 0.0
        self.cooldown_s = cooldown_s

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.reset()
        if self._owns_embedder and self.embedder is not None:
            closer = getattr(self.embedder, "close", None)
            if closer is not None:
                closer()

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Dense index is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def reset(self) -> None:
        """清空向量与 id，且保持对象身份不变。

        评审：外部（ForgetService）会缓存本对象的引用；重建必须就地复位，
        替换新对象会让缓存方永久持有空索引（遗忘候选的稠密召回失效）。
        """
        self.ids = []
        self.mat = None
        self.last_error = ""
        self._retry_at = 0.0

    def add(self, cards: list[MemoryCard]) -> None:
        if self._closed:
            raise RuntimeError("Dense index is closed")
        if not cards:
            return
        texts = [c.content for c in cards]
        vecs = self.embedder.embed(texts)
        mat = np.array(vecs, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[0] != len(cards) or mat.shape[1] == 0 or not np.isfinite(mat).all():
            raise ValueError("Invalid embedding batch")
        mat = _l2(mat)
        combined = mat if self.mat is None else np.vstack([self.mat, mat])
        self.ids = self.ids + [c.id for c in cards]
        self.mat = combined
        self.last_error = ""

    def search(self, question: str, allowed: set[str], k: int) -> list[tuple[str, float]]:
        if self._closed:
            raise RuntimeError("Dense index is closed")
        if self.mat is None or not self.ids:
            return []
        if time.monotonic() < self._retry_at:
            return []
        try:
            vectors = np.array(list(self.embedder.query_embed([question])), dtype=np.float32)
            if (vectors.shape != (1, self.mat.shape[1]) or not np.isfinite(vectors).all()):
                raise ValueError("Invalid query embedding")
            q = _l2(vectors)[0]
            sims = self.mat @ q
            self.last_error = ""
            self._retry_at = 0.0
        except Exception as exc:
            self.last_error = type(exc).__name__
            self._retry_at = time.monotonic() + self.cooldown_s
            return []
        order = np.argsort(-sims)
        out: list[tuple[str, float]] = []
        for idx in order:
            cid = self.ids[idx]
            if cid in allowed:
                out.append((cid, float(sims[idx])))
            if len(out) >= k:
                break
        return out
