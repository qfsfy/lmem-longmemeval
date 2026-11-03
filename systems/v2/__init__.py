"""V2「稠密语义」—— V1 写入 + BM25∥稠密 RRF 混合检索（薄组合层）。

DenseIndex 已移至 systems/index.py；检索统一走 systems/retrieval.hybrid_retrieve。
选型理由见 ITERATIONS.md 迭代二。
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from lmem.config import ModelConfig
from lmem.evals.longmemeval import group_by_haystack
from lmem.llm.client import OpenAICompatBackend
from lmem.memory.store import MemoryStore

from systems.index import DenseIndex  # noqa: F401  (兼容旧导入路径)
from systems.write import ingest_rules
from systems.retrieval import retrieve_hybrid
from systems.prompts import GEN_SYSTEM, build_prompt
from systems.config import deepseek_config, load_env
from systems.evalkit import stratified_subset

ABSTAIN = "I don't have that information in my memory."


def answer_question(store: MemoryStore, index: DenseIndex, backend: OpenAICompatBackend,
                    model_cfg: ModelConfig, question: str, as_of: str | None,
                    abstain: tuple[float, float] = (0.0, 0.0)) -> tuple[str, dict]:
    """V2 作答：混合证据 → 短答案（双通道分数同时低于阈值才拒答）。"""
    cards, bm25_top, info, cos_top = retrieve_hybrid(store, index, question, as_of)
    meta = {"qtype": info["qtype"], "top_bm25": round(bm25_top, 2),
            "top_cos": round(cos_top, 3), "n_evidence": len(cards),
            "evidence_chars": sum(len(c.content) for c in cards)}
    bm25_min, cos_min = abstain
    if not cards or (bm25_top < bm25_min and cos_top < cos_min):
        meta["abstain"] = "score_gate"
        return ABSTAIN, meta
    comp = backend.complete(
        task="generate", model_cfg=model_cfg, system=GEN_SYSTEM,
        user=build_prompt(cards, question, as_of, info["qtype"]),
        extra={"question": question})
    ans = (comp.text or "").strip() or ABSTAIN
    meta["usage"] = comp.usage
    return ans, meta


def run(questions: list[dict], out_dir: str | Path, tag: str = "v2",
        model_cfg: ModelConfig | None = None,
        abstain: tuple[float, float] = (0.0, 0.0), limit: int | None = None,
        workers: int = 3) -> dict:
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
                index = resources.enter_context(DenseIndex())
                index.add(store.all_cards())
                resources.pop_all()
                return store, index

        def answer_one(ctx, q):
            store, index = ctx
            try:
                ans, meta = answer_question(store, index, backend, model_cfg,
                                            q["question"], q.get("question_date"), abstain)
            except Exception as e:
                ans = ABSTAIN
                meta = {"qtype": "error", "error": str(e)[:200]}
            return ans, meta

        t0 = time.time()
        records, usage_total = run_pipeline(
            groups, build_group, answer_one, out_dir, tag, workers=workers)

        summary = {"tag": tag, "n_questions": len(records),
                   "elapsed_s": round(time.time() - t0, 1), "usage": usage_total,
                   "qtype_dist": dict(Counter(r["question_type"] for r in records))}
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
    ap.add_argument("--out", default="runs/v2")
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bm25-min", type=float, default=0.0)
    ap.add_argument("--cos-min", type=float, default=0.0)
    args = ap.parse_args()
    load_env()
    questions = json.loads(Path(args.data).read_text(encoding="utf-8"))
    tag = "v2_sub%d" % args.subset if args.subset else "v2_full"
    if args.subset:
        questions = stratified_subset(questions, args.subset)
    run(questions, args.out, tag=tag,
        abstain=(args.bm25_min, args.cos_min), limit=args.limit or None)


if __name__ == "__main__":
    main()
