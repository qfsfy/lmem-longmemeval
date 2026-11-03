"""V4「路由 + 拒答恢复」—— V1 核心 + 题型路由 + 假拒答二跳（薄组合层）。

路由集合/弃权短语/配置工厂等已移至 systems/{query,prompts,config}.py。
选型理由见 ITERATIONS.md 迭代四。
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

from systems.write import ingest_rules
from systems.retrieval import retrieve_lexical
from systems.prompts import ABSTAIN_PHRASE, GEN_SYSTEM, RETRY_ADDON, build_prompt
from systems.query import REASON_TYPES  # noqa: F401
from systems.config import deepseek_config, load_env, make_reasoner_cfg  # noqa: F401
from systems.evalkit import stratified_subset

ABSTAIN = "I don't have that information in my memory."
RETRY_SYSTEM = GEN_SYSTEM + RETRY_ADDON

# 兼容别名：旧调用方使用 v4.retrieve
retrieve = retrieve_lexical


def answer_with_recovery(store: MemoryStore, backend: OpenAICompatBackend,
                         chat_cfg: ModelConfig, reasoner_cfg: ModelConfig | None,
                         question: str, as_of: str | None,
                         retry_min_bm25: float = 3.0) -> tuple[str, dict]:
    """V4 作答：题型路由（REASON_TYPES → reasoner）+ 假拒答二跳恢复。"""
    cards, top_score, info = retrieve_lexical(store, question, as_of)
    meta = {"qtype": info["qtype"], "top_bm25": round(top_score, 2), "n_evidence": len(cards)}
    if not cards or top_score < 0.5:
        meta["abstain"] = "score_gate"
        return ABSTAIN, meta

    model_cfg = reasoner_cfg if (reasoner_cfg and info["qtype"] in REASON_TYPES) else chat_cfg
    comp = backend.complete(task="generate", model_cfg=model_cfg, system=GEN_SYSTEM,
                            user=build_prompt(cards, question, as_of, info["qtype"]),
                            extra={"question": question})
    ans = (comp.text or "").strip()
    u = comp.usage or {}
    usage = {"prompt_tokens": u.get("prompt_tokens", 0),
             "completion_tokens": u.get("completion_tokens", 0)}
    meta["model"] = model_cfg.name

    # 拒答恢复：假拒答捞回（真无证据时模型会再次弃权）
    if ans.lower().strip(". !") == ABSTAIN_PHRASE and top_score >= retry_min_bm25:
        focus = cards[:8]
        comp2 = backend.complete(task="generate", model_cfg=chat_cfg, system=RETRY_SYSTEM,
                                 user=build_prompt(focus, question, as_of, info["qtype"]),
                                 extra={"question": question})
        ans2 = (comp2.text or "").strip()
        u2 = comp2.usage or {}
        usage["prompt_tokens"] += u2.get("prompt_tokens", 0)
        usage["completion_tokens"] += u2.get("completion_tokens", 0)
        meta["retried"] = True
        if ans2.lower().strip(". !") != ABSTAIN_PHRASE:
            ans = ans2
            meta["recovered"] = True
    meta["usage"] = usage
    return ans or ABSTAIN, meta


def run(questions: list[dict], out_dir: str | Path, tag: str = "v4",
        model_cfg: ModelConfig | None = None, use_reasoner: bool = True,
        reasoner_cfg: ModelConfig | None = None,
        limit: int | None = None, workers: int = 3) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chat_cfg = model_cfg or deepseek_config()
    if not use_reasoner:
        reasoner_cfg = None
    elif reasoner_cfg is None:
        reasoner_cfg = make_reasoner_cfg(chat_cfg)
    backend = OpenAICompatBackend()
    try:

        if limit:
            questions = questions[:limit]
        groups = group_by_haystack(questions)

        hyp_path = out_dir / f"hyp_{tag}.jsonl"
        records: list[dict] = []
        usage_total = {"prompt_tokens": 0, "completion_tokens": 0}
        t0 = time.time()
        with hyp_path.open("w", encoding="utf-8") as f:
            for gi, g in enumerate(groups, 1):
                with MemoryStore(":memory:") as store:
                    for s in g["sessions"]:
                        ingest_rules(store, s)
                    for q in g["questions"]:
                        ans, meta = answer_with_recovery(store, backend, chat_cfg, reasoner_cfg,
                                                         q["question"], q.get("question_date"))
                        f.write(json.dumps({"question_id": q["question_id"], "hypothesis": ans},
                                           ensure_ascii=False) + "\n")
                        u = meta.pop("usage", {}) or {}
                        usage_total["prompt_tokens"] += u.get("prompt_tokens", 0)
                        usage_total["completion_tokens"] += u.get("completion_tokens", 0)
                        records.append({"question_id": q["question_id"],
                                        "question_type": q.get("question_type"),
                                        "is_abs": q["question_id"].endswith("_abs"),
                                        "answer": q.get("answer", ""), "hypothesis": ans, **meta})
                    if gi % 25 == 0 or gi == len(groups):
                        print(f"[{tag}] 组 {gi}/{len(groups)} 已答={len(records)} "
                              f"用时={time.time()-t0:.0f}s", flush=True)


        (out_dir / f"records_{tag}.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
        n_recovered = sum(1 for r in records if r.get("recovered"))
        summary = {"tag": tag, "n_questions": len(records),
                   "recovered_from_abstain": n_recovered,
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
    ap.add_argument("--out", default="runs/v4")
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-reasoner", action="store_true")
    args = ap.parse_args()
    load_env()
    questions = json.loads(Path(args.data).read_text(encoding="utf-8"))
    tag = "v4_sub%d" % args.subset if args.subset else "v4_full"
    if args.subset:
        questions = stratified_subset(questions, args.subset)
    run(questions, args.out, tag=tag, use_reasoner=not args.no_reasoner,
        limit=args.limit or None)


if __name__ == "__main__":
    main()
