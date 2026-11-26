"""Read only precomputed public benchmark vectors using the product's exact cache keys."""
import sqlite3
import hashlib
from pathlib import Path

import numpy as np
from systems.embedders import LlamaCppEmbedder, ZhipuEmbedder


class FrozenPublicEmbedder:
    def __init__(self, tier, cache_dir=None):
        names = {"qwen4b": "llamacpp-qwen3-embedding-4b", "qwen8b": "llamacpp-qwen3-embedding-8b",
                 "zhipu": "embedding-3-1024d", "bge": "bge-small-en-v1.5"}
        self.name = names[tier]
        self.tier = tier
        root = Path(cache_dir) if cache_dir else Path(__file__).resolve().parents[1] / "runs/oracle-embedding-20261124"
        path = root if root.is_file() else root / ("bge-cache.sqlite3" if tier == "bge" else tier + ".sqlite3")
        uri = path.resolve().as_uri() + "?mode=ro"
        self.db = sqlite3.connect(uri, uri=True, check_same_thread=False)
        self.hits = {"doc": 0, "query": 0}
        self.misses = {"doc": 0, "query": 0}

    def _load(self, side, texts):
        out = []
        for text in texts:
            if self.tier == "bge":
                key = hashlib.sha256(text.encode()).hexdigest()
                row = self.db.execute("SELECT 384,vector FROM vec WHERE side=? AND key=?",
                                      ("d" if side == "doc" else "q", key)).fetchone()
            elif self.tier == "zhipu":
                key = ZhipuEmbedder._hash(self, text)
            else:
                exact = f"{LlamaCppEmbedder.QUERY_INSTRUCTION}\n{text}" if side == "query" else text
                key = LlamaCppEmbedder._hash(self, side, exact)
            if self.tier != "bge":
                row = self.db.execute("SELECT d,v FROM vec WHERE h=?", (key,)).fetchone()
            if row is None:
                self.misses[side] += 1
                raise LookupError(f"Missing {self.tier} {side} benchmark vector")
            vec = np.frombuffer(row[1], dtype=np.float32)
            if len(vec) != row[0] or not np.isfinite(vec).all():
                raise ValueError("Invalid benchmark vector")
            self.hits[side] += 1
            out.append(vec)
        return out

    def embed(self, texts):
        return self._load("doc", texts)

    def query_embed(self, texts):
        return self._load("query", texts)

    def close(self):
        self.db.close()
