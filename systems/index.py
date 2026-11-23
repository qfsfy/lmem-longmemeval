"""稠密索引（中立模块）：card_id -> 归一化向量矩阵，embedder 可插拔。"""

from __future__ import annotations

import numpy as np
import os
import threading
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
            # Full Oracle histories can produce large document batches. The
            # model is healthy, but a fixed 15-second client timeout can cancel
            # a valid first GPU batch repeatedly and turn the run into errors.
            timeout_s = float(os.environ.get("EVAL_EMBED_TIMEOUT_S", "120"))
            if timeout_s <= 0:
                raise ValueError("EVAL_EMBED_TIMEOUT_S must be positive")
            embedder = make_embedder(timeout_s=timeout_s)
        self.embedder = embedder
        self._lock = threading.RLock()
        self._write_lock = threading.RLock()
        self.ids: list[str] = []
        self._contents: list[str] = []
        self.mat: np.ndarray | None = None
        self.last_error: str = ""
        self._retry_at = 0.0
        self.cooldown_s = cooldown_s

    def close(self) -> None:
        with self._write_lock, self._lock:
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
        with self._write_lock, self._lock:
            self.ids = []
            self._contents = []
            self.mat = None
            self.last_error = ""
            self._retry_at = 0.0

    def _embed(self, texts: list[str]) -> np.ndarray:
        if self._closed:
            raise RuntimeError("Dense index is closed")
        vecs = self.embedder.embed(texts)
        mat = np.array(vecs, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[0] != len(texts) or mat.shape[1] == 0 or not np.isfinite(mat).all():
            raise ValueError("Invalid embedding batch")
        return _l2(mat)

    def add(self, cards: list[MemoryCard]) -> None:
        if self.embedder is None or not cards:
            if self._closed:
                raise RuntimeError("Dense index is closed")
            return
        texts = [c.content for c in cards]
        with self._write_lock:
            mat = self._embed(texts)
            combined = mat if self.mat is None else np.vstack([self.mat, mat])
            with self._lock:
                self.ids = self.ids + [c.id for c in cards]
                self._contents = self._contents + texts
                self.mat = combined
                self.last_error = ""

    def sync(self, cards: list[MemoryCard]) -> None:
        """Replace the snapshot, embedding only new or changed content."""
        with self._write_lock:
            if self._closed:
                raise RuntimeError("Dense index is closed")
            keys = [(c.id, c.content) for c in cards]
            old = list(zip(self.ids, self._contents))
            if keys == old:
                return
            if not keys:
                self.reset()
                return
            vectors = dict(zip(old, self.mat)) if self.mat is not None else {}
            missing = [key for key in keys if key not in vectors]
            if missing:
                vectors.update(zip(missing, self._embed([text for _, text in missing])))
            matrix = np.stack([vectors[key] for key in keys])
            with self._lock:
                self.ids = [key[0] for key in keys]
                self._contents = [key[1] for key in keys]
                self.mat = matrix

    def search(self, question: str, allowed: set[str], k: int) -> list[tuple[str, float]]:
        with self._lock:
            if self._closed:
                raise RuntimeError("Dense index is closed")
            ids, mat = self.ids, self.mat
            if self.embedder is None or mat is None or not ids:
                return []
            if time.monotonic() < self._retry_at:
                return []
        try:
            vectors = np.array(list(self.embedder.query_embed([question])), dtype=np.float32)
            if (vectors.shape != (1, mat.shape[1]) or not np.isfinite(vectors).all()):
                raise ValueError("Invalid query embedding")
            q = _l2(vectors)[0]
            sims = mat @ q
            with self._lock:
                self.last_error = ""
                self._retry_at = 0.0
        except Exception as exc:
            with self._lock:
                self.last_error = type(exc).__name__
                self._retry_at = time.monotonic() + self.cooldown_s
            return []
        order = np.argsort(-sims)
        out: list[tuple[str, float]] = []
        for idx in order:
            cid = ids[idx]
            if cid in allowed:
                out.append((cid, float(sims[idx])))
            if len(out) >= k:
                break
        return out
