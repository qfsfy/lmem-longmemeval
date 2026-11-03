"""可插拔语义向量后端（V6.1 修订）。

三个实现（EMBED_BACKEND 选择）：
- fastembed（默认，= V5 精确路径）：官方 fastembed bge-small-en-v1.5，与 V2/V3/V5
  全量结果完全同分布；其原生内存在分块 runner 下实测可完成全量（V3/V5 先例）。
- onnx：直连 ONNX + arena 关闭（MAX_LEN 192 / BATCH 32）——内存有界但截断与
  分词细节与 fastembed 存在分布差异，V6.0 全量 0.838 证明会损失检索质量，仅备用。
- onnx_sub：同上但子进程隔离（彻底防碎片增长），同样仅备用。
- zhipu：智谱 embedding-3 API（逐文本 sqlite 缓存）；当前 key 持续 RPM 过低
  （~17 向量/分钟）不足以全量，换高配额 key 即可启用。
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
import threading
from pathlib import Path
from lmem.listener.paths import asset_root, data_root

_CACHE_PATH = data_root() / "emb_cache.sqlite3"

# Model assets and writable inference caches have independent roots.
_DEFAULT_FASTEMBED_CACHE = asset_root() / ".models" / "fastembed"


def _fastembed_cache_dir() -> str:
    return os.environ.get("FASTEMBED_CACHE_PATH", str(_DEFAULT_FASTEMBED_CACHE))


class _ClosableEmbedder:
    """Lifecycle for resources owned by one embedder instance.

    The facade waits for its worker before closing; an external embedding server
    is borrowed infrastructure and is never stopped by this method.
    """
    def __init__(self) -> None:
        self._resource_lock = threading.RLock()
        self._closed = False

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Embedder is closed")

    def _init_cache(self) -> None:
        try:
            _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(_CACHE_PATH), check_same_thread=False)
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS vec(h TEXT PRIMARY KEY, d INTEGER, v BLOB)")
            self._db.commit()
        except BaseException:
            # Construction has already acquired an HTTP client. No caller can
            # close this instance if the subsequent cache initialization fails.
            try:
                self.close()
            except Exception:
                pass
            raise

    def close(self) -> None:
        with self._resource_lock:
            if self._closed:
                return
            self._closed = True
            failures = []
            for name in ("_db", "_client", "_m", "sess", "_tok"):
                resource = getattr(self, name, None)
                if resource is None:
                    continue
                setattr(self, name, None)
                closer = getattr(resource, "close", None)
                if closer is not None:
                    try:
                        closer()
                    except Exception as exc:
                        failures.append(exc)
            if failures:
                raise RuntimeError("Could not close all embedding resources") from failures[0]

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


class FastembedEmbedder(_ClosableEmbedder):
    """V5 精确路径：fastembed bge-small-en-v1.5（batch 256、512 截断，均与 V5 相同）。"""

    BATCH = 32  # batch 256 x seq512 的注意力瞬时分配 3.2GB/层, 会打出 9GB RSS 尖峰;
    # mask 感知 mean pooling 下批大小不影响结果, 降批安全

    def __init__(self) -> None:
        super().__init__()
        from fastembed import TextEmbedding
        self._m = TextEmbedding("BAAI/bge-small-en-v1.5",
                                cache_dir=_fastembed_cache_dir())
        self.name = "bge-small-en-v1.5"

    def embed(self, texts: list[str]):
        with self._resource_lock:
            self._ensure_open()
            import numpy as np
            vecs = []
            for i in range(0, len(texts), self.BATCH):
                vecs.extend(self._m.embed(texts[i:i + self.BATCH]))
            return [np.asarray(v, dtype=np.float32) for v in vecs]

    def query_embed(self, questions: list[str]):
        with self._resource_lock:
            self._ensure_open()
            import numpy as np
            return [np.asarray(v, dtype=np.float32) for v in self._m.query_embed(questions)]


class DirectOnnxEmbedder(_ClosableEmbedder):
    """直连 ONNX + arena 关闭（备用：内存有界，但与 fastembed 分布存在差异）。"""

    BATCH = 32
    MAX_LEN = 192

    def __init__(self) -> None:
        super().__init__()
        import onnxruntime as ort
        from tokenizers import Tokenizer

        local = Path(_fastembed_cache_dir())
        snaps = list(local.glob("models--Qdrant--bge-small-en-v1.5-onnx-Q/snapshots/*"))
        if not snaps:
            raise FileNotFoundError("bge-small onnx 模型未找到")
        snap = snaps[0]
        self.name = "bge-small-en-v1.5-onnx"

        self._tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
        self._tok.enable_truncation(max_length=self.MAX_LEN)

        so = ort.SessionOptions()
        so.enable_cpu_mem_arena = False
        so.intra_op_num_threads = int(os.environ.get("EMBED_THREADS", "4"))
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(snap / "model_optimized.onnx"),
                                         sess_options=so,
                                         providers=["CPUExecutionProvider"])
        self._input_names = {i.name for i in self.sess.get_inputs()}

    def _forward(self, texts: list[str]):
        import numpy as np
        enc = self._tok.encode_batch(texts)
        maxlen = max(len(e.ids) for e in enc)
        ids = np.zeros((len(enc), maxlen), dtype=np.int64)
        mask = np.zeros((len(enc), maxlen), dtype=np.int64)
        for i, e in enumerate(enc):
            n = len(e.ids)
            ids[i, :n] = e.ids
            mask[i, :n] = e.attention_mask
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(ids)
        out = self.sess.run(None, feeds)[0]
        mask_f = mask[:, :, None].astype(np.float32)
        summed = (out * mask_f).sum(axis=1)
        counts = np.clip(mask_f.sum(axis=1), 1e-9, None)
        mean = summed / counts
        norm = np.linalg.norm(mean, axis=1, keepdims=True)
        return mean / np.maximum(norm, 1e-9)

    def embed(self, texts: list[str]):
        with self._resource_lock:
            self._ensure_open()
            vecs = []
            for i in range(0, len(texts), self.BATCH):
                vecs.extend(self._forward(texts[i:i + self.BATCH]))
            return vecs

    def query_embed(self, questions: list[str]):
        with self._resource_lock:
            self._ensure_open()
            return self.embed(questions)


class SubprocessEmbedder(_ClosableEmbedder):
    """DirectOnnxEmbedder 的子进程隔离封装（备用：根治原生内存碎片增长）。"""

    BATCH = 1024

    def __init__(self, worker_embedder: str = "onnx") -> None:
        super().__init__()
        self._python = sys.executable
        self._worker = str(Path(__file__).resolve().parent / "embed_worker.py")
        self._worker_embedder = worker_embedder
        self.name = "bge-small-en-v1.5" if worker_embedder == "fastembed"             else "bge-small-en-v1.5-onnx"

    def embed(self, texts: list[str]):
        with self._resource_lock:
            self._ensure_open()
            out: list = []
            env = dict(os.environ)
            env["WORKER_EMBEDDER"] = self._worker_embedder
            env["FASTEMBED_CACHE_PATH"] = _fastembed_cache_dir()
            for start in range(0, len(texts), self.BATCH):
                batch = texts[start:start + self.BATCH]
                r = subprocess.run(
                    [self._python, self._worker],
                    input=json.dumps(batch), capture_output=True, text=True,
                    encoding="utf-8", timeout=600, env=env)
                if r.returncode != 0:
                    raise RuntimeError(f"embed worker failed: {r.stderr[-400:]}")
                payload = json.loads(r.stdout.strip().splitlines()[-1])
                out.extend(payload["vecs"])
            return out

    def query_embed(self, questions: list[str]):
        with self._resource_lock:
            self._ensure_open()
            return self.embed(questions)


class ZhipuEmbedder(_ClosableEmbedder):
    """智谱 embedding-3（1024 维，逐文本 sqlite 缓存）。"""

    BATCH = 64

    def __init__(self, api_key: str, base_url: str = "https://open.bigmodel.cn/api/paas/v4",
                 model: str = "embedding-3", dimensions: int = 1024) -> None:
        super().__init__()
        from openai import OpenAI
        self.model = model
        self.dimensions = dimensions
        self.name = f"{model}-{dimensions}d"
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=120)
        self._init_cache()

    def _hash(self, text: str) -> str:
        return hashlib.md5((self.name + "\x00" + text).encode("utf-8")).hexdigest()

    def _embed_remote(self, texts: list[str]) -> list[list[float]]:
        # D4：GPU 嵌入服务冷启动/槽位争用偶发超时——首次快速重试一次再进退避
        last = None
        for attempt in range(9):
            try:
                r = self._client.embeddings.create(
                    model=self.model, input=texts, dimensions=self.dimensions)
                return [d.embedding for d in r.data]
            except Exception as e:  # noqa: BLE001
                name = type(e).__name__
                last = e
                if attempt == 0 and any(x in name for x in ("Timeout", "Connect")):
                    time.sleep(1.0)          # 首次失败：1s 后快速重试
                    continue
                if attempt >= 8:
                    break
                wait = min(60.0, (2 ** min(attempt, 5)) * 2.0)
                # MCP stdio 用 stdout 承载 JSON-RPC：运行期日志只进 stderr
                print(f"[embed] {name}, backoff {wait:.0f}s",
                      file=sys.stderr, flush=True)
                time.sleep(wait)
        raise last  # type: ignore[misc]

    def embed(self, texts: list[str]):
        with self._resource_lock:
            self._ensure_open()
            import numpy as np
            out: list = [None] * len(texts)
            missing: list[int] = []
            for i, t in enumerate(texts):
                row = self._db.execute("SELECT d, v FROM vec WHERE h=?", (self._hash(t),)).fetchone()
                if row is not None:
                    out[i] = np.frombuffer(row[1], dtype=np.float32)
                else:
                    missing.append(i)
            for start in range(0, len(missing), self.BATCH):
                idx = missing[start:start + self.BATCH]
                vecs = self._embed_remote([texts[i] for i in idx])
                for i, v in zip(idx, vecs):
                    arr = np.asarray(v, dtype=np.float32)
                    out[i] = arr
                    self._db.execute("INSERT OR REPLACE INTO vec VALUES (?,?,?)",
                                     (self._hash(texts[i]), len(arr), arr.tobytes()))
            self._db.commit()
            return out

    def query_embed(self, questions: list[str]):
        with self._resource_lock:
            self._ensure_open()
            return self.embed(questions)


class LlamaCppEmbedder(_ClosableEmbedder):
    """本地 llama.cpp `--embedding` 服务（GPU 推理，OpenAI 兼容 /v1/embeddings）。

    用于 Qwen3-Embedding GGUF（指令感知模型）：
    - 文档侧不加指令，查询侧加任务指令前缀（官方用法）；
    - 逐文本 sqlite 缓存（与 ZhipuEmbedder 同库，按嵌入器名+侧别区分键）；
    - 启动：scripts/start_embed_server.bat（端口 8322）。
    """

    BATCH = 64
    QUERY_INSTRUCTION = (
        "Given a question about a user's own past conversations, retrieve the memory "
        "records that contain the answer or the relevant personal information."
    )

    def __init__(self, base_url: str | None = None, model: str = "qwen3-embedding-4b") -> None:
        super().__init__()
        import os
        from openai import OpenAI
        self.base_url = base_url or os.environ.get(
            "LLAMACPP_EMBED_URL", "http://127.0.0.1:8322/v1")
        if not embed_server_alive(self.base_url):
            raise RuntimeError(
                "GPU 嵌入服务未启动（默认档位 qwen4b）。二选一：\n"
                "  1) 启动：scripts/start_embed_server.bat（需先 scripts/install.bat 下载模型）\n"
                "  2) 降级：--embed small（bge-small CPU 子进程，本地零开销）")
        self.model = model
        self.name = f"llamacpp-{model}"
        self._client = OpenAI(base_url=self.base_url, api_key="EMPTY", timeout=300)
        self._init_cache()

    def _hash(self, side: str, text: str) -> str:
        return hashlib.md5((self.name + "\x00" + side + "\x00" + text)
                           .encode("utf-8")).hexdigest()

    def _embed_remote(self, texts: list[str]) -> list[list[float]]:
        # D4：GPU 冷启动/槽位争用偶发超时——首次快速重试一次再进退避
        last = None
        for attempt in range(9):
            try:
                r = self._client.embeddings.create(model=self.model, input=texts)
                return [d.embedding for d in r.data]
            except Exception as e:  # noqa: BLE001
                name = type(e).__name__
                last = e
                if attempt == 0 and any(x in name for x in ("Timeout", "Connect")):
                    time.sleep(1.0)
                    continue
                if attempt >= 8:
                    break
                wait = min(60.0, (2 ** min(attempt, 5)) * 2.0)
                print(f"[embed] {name}, backoff {wait:.0f}s",
                      file=sys.stderr, flush=True)
                time.sleep(wait)
        raise last  # type: ignore[misc]

    def _cached_embed(self, side: str, texts: list[str]):
        import numpy as np
        out: list = [None] * len(texts)
        missing: list[int] = []
        for i, t in enumerate(texts):
            row = self._db.execute("SELECT d, v FROM vec WHERE h=?",
                                   (self._hash(side, t),)).fetchone()
            if row is not None:
                out[i] = np.frombuffer(row[1], dtype=np.float32)
            else:
                missing.append(i)
        for start in range(0, len(missing), self.BATCH):
            idx = missing[start:start + self.BATCH]
            vecs = self._embed_remote([texts[i] for i in idx])
            for i, v in zip(idx, vecs):
                arr = np.asarray(v, dtype=np.float32)
                out[i] = arr
                self._db.execute("INSERT OR REPLACE INTO vec VALUES (?,?,?)",
                                 (self._hash(side, texts[i]), len(arr), arr.tobytes()))
        self._db.commit()
        return out

    def embed(self, texts: list[str]):
        with self._resource_lock:
            self._ensure_open()
            return self._cached_embed("doc", texts)

    def query_embed(self, questions: list[str]):
        with self._resource_lock:
            self._ensure_open()
            return self._cached_embed(
                "query", [f"{self.QUERY_INSTRUCTION}\n{q}" for q in questions])


def embed_server_alive(url: str | None = None, timeout: float = 1.5) -> bool:
    """探测本地 GPU 嵌入服务（llama.cpp --embedding, 端口 8322）是否在线。"""
    import os
    import urllib.request
    base = url or os.environ.get("LLAMACPP_EMBED_URL", "http://127.0.0.1:8322")
    try:
        with urllib.request.urlopen(base.rstrip("/").removesuffix("/v1") + "/health",
                                    timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False


def probe_default_tier() -> str:
    """默认档位决策：GPU 服务在线 → qwen4b；否则降级 small（本地开销兜底）。"""
    return "qwen4b" if embed_server_alive() else "small"


def make_embedder():
    """默认（EMBED_BACKEND 未设）= Qwen3-Embedding-4B（GPU）——是否因开销改用
    bge-small 由用户显式决定（--embed small / EMBED_BACKEND=small）。
    服务不在线时快速失败并给出启动指引（不静默降级）。
    显式档位：qwen4b / small / fastembed / auto(探测降级) / zhipu / onnx / onnx_sub / none。
    """
    import os
    backend = os.environ.get("EMBED_BACKEND", "qwen4b")
    if backend == "auto":
        backend = probe_default_tier()
        print(f"[embed] auto 档位解析为 {backend}", file=sys.stderr, flush=True)
    if backend in ("none",):
        return None
    if backend == "zhipu":
        key = os.environ.get("ZHIPU_EMBED_KEY")
        if not key:
            raise RuntimeError("EMBED_BACKEND=zhipu 需要 ZHIPU_EMBED_KEY")
        return ZhipuEmbedder(api_key=key)
    if backend in ("llamacpp", "qwen4b"):
        return LlamaCppEmbedder()
    if backend == "qwen8b":
        # 8B 档：默认独立端口 8323（可与 4B 并存）；向量与 4B 不同分布，缓存键随 model 名隔离
        url = os.environ.get("LLAMACPP_EMBED8B_URL", "http://127.0.0.1:8323/v1")
        return LlamaCppEmbedder(base_url=url, model="qwen3-embedding-8b")
    if backend == "small":
        return SubprocessEmbedder(worker_embedder="fastembed")
    if backend == "onnx":
        return DirectOnnxEmbedder()
    if backend == "onnx_sub":
        return SubprocessEmbedder(worker_embedder="onnx")
    # fastembed（V5 精确路径）也走子进程隔离：其 ORT session 的 arena 在变长 batch 下
    # 同样会碎片化增长（实测单进程 RSS 8GB+），子进程退出即彻底释放
    return SubprocessEmbedder(worker_embedder="fastembed")
