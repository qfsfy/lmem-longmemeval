"""V8「时序确定性 + 会话分层 + 校准路由」—— 在 V5 架构上的三项读取端优化。

靶点（V7 全量 0.9060 的分题型归因）：
1. temporal-reasoning 0.890：错误主体是 LLM 日期算术（差几天/先后序），
   不是检索 → 确定性时间线层（systems/temporal.py）：相对天数注记 + 排序注入，
   算术交给 Python，LLM 只读数；
2. multi-session 0.926：全局 top-48 可被单个高相似会话独占，枚举不完整
   → 会话分层召回（每会话配额 3 张轮转，再全局补满）；
3. knowledge-update-abs 0.500：旗舰路由后过度自信（V3 纯 flash 时该切片 1.0）
   → ku 题改回 flash 路由，旗舰保留给 temporal/multi_session。

写入端与 V5 完全一致（原子抽取走磁盘缓存）。评测用小数据集（分层 60 题）。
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

from systems.index import DenseIndex
from systems.write import AtomStore, dedupe_atoms, extract_group_cached
from systems.retrieval import hybrid_retrieve
from systems.prompts import (ABSTAIN_PHRASE, GEN_SYSTEM_V3, QTYPE_HINTS,
                             RETRY_ADDON, evidence_lines)
from systems.query import REASON_TYPES
from systems.temporal import build_timeline
from systems.config import load_env
from systems.runner import run_pipeline

ABSTAIN = "I don't have that information in my memory."
# ku 走 flash（校准路由）；旗舰只服务 temporal / multi_session
V8_FLAGSHIP_TYPES = REASON_TYPES - {"knowledge_update"}


def answer_v8(store: MemoryStore, index, backend: OpenAICompatBackend,
              chat_cfg: ModelConfig, flagship_cfg: ModelConfig | None,
              question: str, as_of: str | None,
              retry_min_bm25: float = 3.0,
              use_timeline: bool = True, use_stratify: bool = False,
              calibrate_ku: bool = True) -> tuple[str, dict]:
    """V8 作答：分层/普通检索 → 去重 → 确定性时间线注入 → 校准路由 → 假拒答二跳。"""
    from systems.query import analyze_query_rules
    qtype_raw = analyze_query_rules(question)["qtype"]
    stratify = use_stratify and qtype_raw == "multi_session"
    ev = hybrid_retrieve(store, index, question, as_of,
                         stratify_sessions=stratify, session_quota=3)
    cards, info = ev.cards, ev.info
    meta = {"qtype": info["qtype"], "top_bm25": round(ev.bm25_top, 2),
            "top_cos": round(ev.cos_top, 3), "n_evidence": len(cards)}
    if not cards:
        meta["abstain"] = "no_evidence"
        return ABSTAIN, meta
    keep_atoms = info["qtype"] in ("temporal_reasoning", "knowledge_update")
    cards = dedupe_atoms(cards, keep_atoms)
    meta["n_evidence"] = len(cards)
    meta["evidence_chars"] = sum(len(c.content) for c in cards)
    meta["stratified"] = stratify

    # 路由：temporal/multi → 旗舰；ku → flash（校准，防过度自信伤 abs）
    route_types = V8_FLAGSHIP_TYPES if calibrate_ku else REASON_TYPES
    use_flag = flagship_cfg is not None and info["qtype"] in route_types
    model_cfg = flagship_cfg if use_flag else chat_cfg
    meta["model"] = model_cfg.name

    hint = QTYPE_HINTS.get(info["qtype"], "")
    body = "\n".join(evidence_lines(cards, mark_superseded=True))
    # V8.2：时间线仅注入时序/更新题（sub60 消融：利好 temporal/ku，对纯枚举 multi 是噪声）
    tl_ok = use_timeline and info["qtype"] in ("temporal_reasoning", "knowledge_update")
    timeline = build_timeline(cards, as_of) if tl_ok else ""
    user = (f"Question date: {as_of or 'unknown'}\nQuestion: {question}\n"
            + (f"Hint: {hint}\n" if hint else "")
            + "\nMemories:\n" + (body if body else "(none)")
            + (f"\n\n{timeline}\n" if timeline else ""))
    comp = backend.complete(task="generate", model_cfg=model_cfg, system=GEN_SYSTEM_V3,
                            user=user, extra={"question": question})
    ans = (comp.text or "").strip() or ABSTAIN
    usage = dict(comp.usage or {})

    # 假拒答恢复（与 V5 相同）
    if ans.lower().strip(". !") == ABSTAIN_PHRASE and ev.bm25_top >= retry_min_bm25:
        focus = cards[:8]
        body2 = "\n".join(evidence_lines(focus))
        tl2 = build_timeline(focus, as_of) if tl_ok else ""
        comp2 = backend.complete(
            task="generate", model_cfg=chat_cfg,
            system=GEN_SYSTEM_V3 + RETRY_ADDON,
            user=(f"Question date: {as_of or 'unknown'}\nQuestion: {question}\n"
                  "\nMemories:\n" + (body2 if body2 else "(none)")
                  + (f"\n\n{tl2}\n" if tl2 else "")),
            extra={"question": question})
        ans2 = (comp2.text or "").strip()
        for k in ("prompt_tokens", "completion_tokens"):
            usage[k] = usage.get(k, 0) + (comp2.usage or {}).get(k, 0)
        meta["retried"] = True
        if ans2.lower().strip(". !") != ABSTAIN_PHRASE:
            ans = ans2
            meta["recovered"] = True
    meta["usage"] = usage
    return ans or ABSTAIN, meta


def run(questions: list[dict], out_dir: str | Path, tag: str = "v8",
        model_cfg: ModelConfig | None = None, flagship_cfg: ModelConfig | None = None,
        limit: int | None = None, workers: int = 2,
        use_timeline: bool = True, use_stratify: bool = False,
        calibrate_ku: bool = True) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    backend = OpenAICompatBackend()

    if limit:
        questions = questions[:limit]
    groups = group_by_haystack(questions)

    def build_group(g):
        store = MemoryStore(":memory:")
        atoms = AtomStore(store)
        extracted = extract_group_cached(backend, model_cfg, g)
        for s, atom_dicts in zip(g["sessions"], extracted):
            atoms.apply_atoms(s, atom_dicts)
        index = DenseIndex()
        index.add(store.all_cards())
        return store, index

    def answer_one(ctx, q):
        store, index = ctx
        try:
            ans, meta = answer_v8(store, index, backend, model_cfg, flagship_cfg,
                                  q["question"], q.get("question_date"),
                                  use_timeline=use_timeline,
                                  use_stratify=use_stratify,
                                  calibrate_ku=calibrate_ku)
        except Exception as e:
            ans = ABSTAIN
            meta = {"qtype": "error", "error": str(e)[:200]}
        return ans, meta

    t0 = time.time()
    records, usage_total = run_pipeline(
        groups, build_group, answer_one, out_dir, tag, workers=workers)
    n_recovered = sum(1 for r in records if r.get("recovered"))

    summary = {"tag": tag, "n_questions": len(records),
               "recovered_from_abstain": n_recovered,
               "elapsed_s": round(time.time() - t0, 1), "usage": usage_total,
               "flags": {"timeline": use_timeline, "stratify": use_stratify,
                         "calibrate_ku": calibrate_ku},
               "qtype_dist": dict(Counter(r["question_type"] for r in records))}
    (out_dir / f"run_summary_{tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def main() -> None:
    import argparse
    from systems.config import zhipu_config, zhipu_flagship_config
    from systems.evalkit import stratified_subset
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/longmemeval/longmemeval_oracle.json")
    ap.add_argument("--out", default="runs/v8")
    ap.add_argument("--subset", type=int, default=60)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-timeline", action="store_true")
    ap.add_argument("--no-stratify", action="store_true")
    ap.add_argument("--no-calibrate-ku", action="store_true")
    ap.add_argument("--no-flagship", action="store_true")
    args = ap.parse_args()
    load_env()
    questions = json.loads(Path(args.data).read_text(encoding="utf-8"))
    tag = "v8_sub%d" % args.subset if args.subset else "v8_full"
    if args.subset:
        questions = stratified_subset(questions, args.subset, args.seed)
    run(questions, args.out, tag=tag,
        model_cfg=zhipu_config(),
        flagship_cfg=None if args.no_flagship else zhipu_flagship_config(),
        limit=args.limit or None,
        use_timeline=not args.no_timeline,
        use_stratify=not args.no_stratify,
        calibrate_ku=not args.no_calibrate_ku)


if __name__ == "__main__":
    main()
