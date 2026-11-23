"""通用并行评测流水线（v2：分块流式，内存有界）。

历史教训：一次把所有组的 store/DenseIndex 建在内存里，495 组 × (sqlite :memory:
+ BM25 词典 + 向量矩阵) 会累积数 GB，叠加 onnxruntime arena 碎片化直接把机器打爆
（2026-10-16 OOM 事故）。v2 改为按块处理：每 CHUNK 组建库 → 并行答题 → 立即落盘
→ 整块释放，内存峰值 ≈ CHUNK 内组数 × 单组开销。

遗忘与强度衰减迭代（design §3.1/§5.3）：
- AnswerResult：answer_v8 的结构化返回（answer/citations/evidence/citation_status），
  citations/evidence/citation_status 经 meta 并入 records（官方 JSONL 仍只有
  question_id/hypothesis）；
- hypothesis 只取 strip 后非空 answer；非字符串/空 → ABSTAIN + parse_error，
  绝不把 JSON 原文写入官方 JSONL；
- meta 不得含 "answer" 键（records 的 gold answer 不被覆盖）；
- write_manifest：run_manifest_<tag>.json（无 manifest 的产物不得进入任何闸门）。
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

_print_lock = threading.Lock()
CHUNK_GROUPS = 40
ABSTAIN = "I don't have that information in my memory."


@dataclass
class AnswerResult:
    """V8/Interactive 作答的统一结构（design §3.1）。

    evidence = final_evidence：dedupe 后、实际送入最终一次生成调用的有序 cards
    （重试时为 focus 子集）的 brief 列表；citations 只认该列表的编号。
    """
    answer: str = ""
    citations: list[int] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    citation_status: str = "none"   # none | ok | citation_error | parse_error

    def hypothesis(self) -> str:
        text = self.answer.strip() if isinstance(self.answer, str) else ""
        return text or ABSTAIN


def _coerce_hypothesis(hyp) -> tuple[str, str]:
    """answer_one 返回值的官方 JSONL 防线：非字符串/空 → (ABSTAIN, parse_error)。"""
    if isinstance(hyp, AnswerResult):
        return hyp.hypothesis(), hyp.citation_status
    if isinstance(hyp, str) and hyp.strip():
        return hyp, "none"
    if isinstance(hyp, dict):     # 结构化输出漂移：取 answer 字段，不写 JSON 原文
        a = hyp.get("answer")
        if isinstance(a, str) and a.strip():
            return a, "ok"
        return ABSTAIN, "parse_error"
    return ABSTAIN, "parse_error"


def write_manifest(out_dir: str | Path, tag: str, *, arm: str, data_path: str,
                   n: int, extra: dict | None = None) -> Path:
    """写 run_manifest_<tag>.json（design §5.3）。字段至少含 arm/commit/数据 SHA/
    模型/embedding/prompt 哈希/decay/citations/N/时间戳/Python 版本。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    commit, dirty = "unknown", True
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=str(out_dir)).stdout.strip()[:12]
        status = subprocess.run(["git", "status", "--porcelain"],
                                capture_output=True, text=True,
                                cwd=str(out_dir)).stdout
        dirty = bool(status.strip())
    except Exception:  # noqa: BLE001 - 非 git 环境照常写 manifest
        pass
    data_sha = ""
    try:
        data_sha = hashlib.sha256(
            Path(data_path).read_bytes()).hexdigest()
    except OSError:
        pass
    from lmem.memory.timebase import today_iso
    manifest = {
        "arm": arm, "tag": tag, "n": n, "created_at": today_iso() + "T"
        + time.strftime("%H:%M:%S"), "git_commit": commit, "git_dirty": dirty,
        "data_path": str(data_path), "data_sha256": data_sha,
        "python": platform.python_version(),
        "date_normalize_version": "timebase-v1",
        "prompt_sha256": {}, "models": {}, "decay": {}, "citations": "off",
    }
    manifest.update(extra or {})
    path = out_dir / f"run_manifest_{tag}.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    return path


def close_context(context) -> None:
    """Release every resource in a completed or interrupted evaluation group."""
    parts = reversed(context) if isinstance(context, (tuple, list)) else [context]
    for part in parts:
        close = getattr(part, "close", None)
        if close is not None:
            try:
                close()
            except Exception as exc:
                print(f"[eval cleanup] {type(exc).__name__}: {str(exc)[:160]}",
                      file=sys.stderr, flush=True)


def run_pipeline(
    groups: list[dict],
    build_group: Callable,
    answer_one: Callable,
    out_dir: str | Path,
    tag: str,
    records_name: str = "records",
    workers: int = 2,
    chunk_groups: int = CHUNK_GROUPS,
) -> tuple[list[dict], dict]:
    """build_group(g) -> 组上下文；answer_one(ctx, q) -> (hypothesis, meta)。

    meta.usage（若有）被汇总；meta 其余字段并入 record（design §3.1：
    citations/evidence/citation_status 保留；meta 不得带 "answer" 键）。
    返回 (records, usage_total)。
    """
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hyp_path = out_dir / f"hyp_{tag}.jsonl"
    records: list[dict] = []
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0}
    usage_lock = threading.Lock()
    done_total = 0

    with hyp_path.open("w", encoding="utf-8") as f:
        for start in range(0, len(groups), chunk_groups):
            chunk = groups[start:start + chunk_groups]

            # Build independently. A single Oracle group can occupy one local
            # model slot for a long prompt; serial building leaves other slots
            # idle and makes workers ineffective.
            def build_one(g):
                ctx = None
                for attempt in range(3):
                    try:
                        ctx = build_group(g)
                        break
                    except Exception as e:  # 网络抖动等单组故障不拖垮整轮
                        wait = 10.0 * (attempt + 1)
                        with _print_lock:
                            print(f"[{tag}] 建库失败（{type(e).__name__}），{wait:.0f}s 后重试",
                                  file=sys.stderr, flush=True)
                        time.sleep(wait)
                return ctx

            ctxs = []
            try:
                if workers > 1 and len(chunk) > 1:
                    with ThreadPoolExecutor(max_workers=workers) as ex:
                        ctxs = list(ex.map(build_one, chunk))
                else:
                    ctxs = [build_one(g) for g in chunk]

                # 跨组答题并行。多数 Oracle haystack 只有一道题，若只在
                # 组内开线程，workers 实际几乎不会生效；把整块的题目展平后
                # 统一调度，才能持续占满推理服务的多个并发槽位。
                jobs = []
                for ctx, g in zip(ctxs, chunk):
                    for q in g["questions"]:
                        jobs.append((ctx, q))

                def one(ctx, q):
                    if ctx is None:  # 建库失败：按拒答输出，不中断
                        return q, ABSTAIN, {"qtype": "error", "error": "build failed"}
                    try:
                        return q, *answer_one(ctx, q)
                    except Exception as e:
                        return q, ABSTAIN, {"qtype": "error", "error": str(e)[:200]}

                if workers > 1 and len(jobs) > 1:
                    with ThreadPoolExecutor(max_workers=workers) as ex:
                        chunk_results = list(ex.map(lambda job: one(*job), jobs))
                else:
                    chunk_results = [one(ctx, q) for ctx, q in jobs]

                for q, hyp, meta in chunk_results:
                    meta = dict(meta or {})
                    hyp_text, coerced = _coerce_hypothesis(hyp)
                    if coerced == "parse_error":
                        meta["citation_status"] = "parse_error"
                    f.write(json.dumps({"question_id": q["question_id"], "hypothesis": hyp_text},
                                       ensure_ascii=False) + "\n")
                    u = meta.pop("usage", None)
                    if u:
                        with usage_lock:
                            usage_total["prompt_tokens"] += u.get("prompt_tokens", 0)
                            usage_total["completion_tokens"] += u.get("completion_tokens", 0)
                    meta.pop("answer", None)   # design §3.1：meta 不覆盖 records 的 gold answer
                    records.append({"question_id": q["question_id"],
                                    "question_type": q.get("question_type"),
                                    "is_abs": q["question_id"].endswith("_abs"),
                                    "answer": q.get("answer", ""), "hypothesis": hyp_text, **meta})
                done_total += len(chunk_results)
                f.flush()
            finally:
                for context in ctxs:
                    close_context(context)
                ctxs.clear()

            print(f"[{tag}] 已答 {done_total}/{sum(len(g['questions']) for g in groups)} "
                  f"用时={time.time()-t0:.0f}s", flush=True)

    (out_dir / f"{records_name}_{tag}.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    return records, usage_total
