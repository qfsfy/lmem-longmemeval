"""V1「词法笔记」—— 规则写入 + 纯 BM25 检索 + LLM 短答案（薄组合层）。

共享组件（写入/检索/提示词/查询分析/配置）已抽至 systems/{write,retrieval,prompts,
query,config,evalkit}.py；本文件只保留 V1 的组合方式与评测入口。
历史导入路径兼容：旧代码 `from systems.v1 import X` 仍然有效（noqa re-export）。

技术栈选型理由见 ITERATIONS.md 迭代一。
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from lmem.config import ModelConfig
from lmem.evals.longmemeval import group_by_haystack
from lmem.llm.client import BaseBackend, OpenAICompatBackend
from lmem.memory.store import MemoryStore

# ---- 共享组件（本版本的组合方式：零 LLM 写入 + 纯词法检索） ----
from systems.write import extract_cards_rules, ingest_rules  # noqa: F401
from systems.retrieval import retrieve_lexical  # noqa: F401
from systems.prompts import GEN_SYSTEM, QTYPE_HINTS, build_prompt  # noqa: F401
from systems.query import analyze_query_rules  # noqa: F401
from systems.config import (deepseek_config, load_env, local_config,  # noqa: F401
                            zhipu_config, zhipu_flagship_config)
from systems.evalkit import stratified_subset  # noqa: F401

ABSTAIN = "I don't have that information in my memory."

# 兼容别名：旧调用方使用 v1.retrieve(store, question, as_of)
retrieve = retrieve_lexical


def answer_question(store: MemoryStore, backend: BaseBackend, model_cfg: ModelConfig,
                    question: str, as_of: str | None,
                    abstain_score: float) -> tuple[str, dict]:
    """V1 作答：纯词法证据 → 短答案生成（分数低于阈值则拒答）。"""
    cards, top_score, info = retrieve_lexical(store, question, as_of)
    meta = {"qtype": info["qtype"], "top_bm25": round(top_score, 2), "n_evidence": len(cards),
            "evidence_chars": sum(len(c.content) for c in cards)}
    if not cards or top_score < abstain_score:
        meta["abstain"] = "score_gate"
        return ABSTAIN, meta
    comp = backend.complete(
        task="generate", model_cfg=model_cfg, system=GEN_SYSTEM,
        user=build_prompt(cards, question, as_of, info["qtype"]),
        extra={"question": question},
    )
    ans = (comp.text or "").strip() or ABSTAIN
    meta["usage"] = comp.usage
    meta["latency_ms"] = comp.latency_ms
    return ans, meta


def run(questions: list[dict], out_dir: str | Path, tag: str = "v1",
        model_cfg: ModelConfig | None = None, abstain_score: float = 0.0,
        limit: int | None = None, workers: int = 3) -> dict:
    """V1 评测入口：分组 → 规则建库 → 并行作答 → hyp JSONL + records。"""
    from systems.runner import run_pipeline
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_cfg = model_cfg or deepseek_config()
    backend = OpenAICompatBackend()
    try:

        if limit:
            questions = questions[:limit]
        groups = group_by_haystack(questions)

        def build_group(g):
            from contextlib import ExitStack
            with ExitStack() as resources:
                store = resources.enter_context(MemoryStore(":memory:"))
                for s in g["sessions"]:
                    ingest_rules(store, s)
                resources.pop_all()
                return store

        def answer_one(store, q):
            try:
                ans, meta = answer_question(
                    store, backend, model_cfg, q["question"],
                    as_of=q.get("question_date"), abstain_score=abstain_score,
                )
            except Exception as e:  # 单题故障不拖垮整轮（记录后按拒答输出）
                ans = ABSTAIN
                meta = {"qtype": "error", "error": str(e)[:200]}
            return ans, meta

        t_start = time.time()
        records, usage_total = run_pipeline(
            groups, build_group, answer_one, out_dir, tag, workers=workers)

        summary = {
            "tag": tag, "n_questions": len(records),
            "elapsed_s": round(time.time() - t_start, 1),
            "usage": usage_total,
            "qtype_dist": dict(Counter(r["question_type"] for r in records)),
        }
        (out_dir / f"run_summary_{tag}.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False))
        return summary
    finally:
        backend.close()


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/longmemeval/longmemeval_oracle.json")
    ap.add_argument("--out", default="runs/v1")
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--abstain-score", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    load_env()
    questions = json.loads(Path(args.data).read_text(encoding="utf-8"))
    tag = "v1_sub%d" % args.subset if args.subset else "v1_full"
    if args.subset:
        questions = stratified_subset(questions, args.subset, args.seed)
    run(questions, args.out, tag=tag, abstain_score=args.abstain_score,
        limit=args.limit or None)


if __name__ == "__main__":
    main()
