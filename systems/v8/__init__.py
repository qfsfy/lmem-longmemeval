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

遗忘与强度衰减迭代（design.md §3.1/§4/§5）：
- answer_v8 返回 AnswerResult（answer/citations/evidence/citation_status）；
  evidence=final_evidence：dedupe 后实际送入最终一次生成调用的有序 cards
  （假拒答二跳重试时为 focus 子集），cite 编号随之重排；
- use_citations=True（A1/A2 协议臂）：生成端要求尾部 [n] 引用，解析校验界内，
  越界记 citation_error 且不 touch；默认 False（A0 legacy：No citations 自由文本，
  保 0.922 复现路径）；
- decay_cfg 注入 build_group 的 store（A2 臂）；评测臂一律不 touch；
- run() 写 run_manifest_<tag>.json；python -m systems.v8 提供 --arm/--decay CLI。
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

from lmem.config import ModelConfig
from lmem.evals.longmemeval import group_by_haystack
from lmem.llm.client import OpenAICompatBackend
from lmem.memory.store import MemoryStore
from lmem.memory.strength import DecayConfig, load_decay_config

from systems.index import DenseIndex
from systems.write import AtomStore, dedupe_atoms, extract_group_cached
from systems.retrieval import hybrid_retrieve
from systems.prompts import (ABSTAIN_PHRASE, GEN_SYSTEM_V3, QTYPE_HINTS,
                             RETRY_ADDON, evidence_lines)
from systems.query import REASON_TYPES
from systems.temporal import build_timeline
from systems.config import load_env
from systems.runner import AnswerResult, run_pipeline, write_manifest

ABSTAIN = "I don't have that information in my memory."
# ku 走 flash（校准路由）；旗舰只服务 temporal / multi_session
V8_FLAGSHIP_TYPES = REASON_TYPES - {"knowledge_update"}

CITATION_ADDON = """

CITATIONS (required): after the answer sentence, append a citation list of the atom \
numbers you actually used, like: [2] [5]. Only numbers that appear in the Memories list \
above. If you abstain, append no citations."""

_CITE_RE = re.compile(r"\[(\d{1,3})\]")


def parse_citations(text: str, n_evidence: int) -> tuple[str, list[int], str]:
    """从答案中解析尾部/散布 [n] 引用：校验 1<=n<=n_evidence。

    返回 (answer_without_cites, sorted_unique_cites, status)；
    status ∈ ok | citation_error（存在越界编号，越界项被丢弃）。
    """
    cites: set[int] = set()
    bad = False
    for m in _CITE_RE.finditer(text):
        n = int(m.group(1))
        if 1 <= n <= n_evidence:
            cites.add(n)
        else:
            bad = True
    cleaned = _CITE_RE.sub(" ", text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned, sorted(cites), ("citation_error" if bad else "ok")


def answer_v8(store: MemoryStore, index, backend: OpenAICompatBackend,
              chat_cfg: ModelConfig, flagship_cfg: ModelConfig | None,
              question: str, as_of: str | None,
              retry_min_bm25: float = 3.0,
              use_timeline: bool = True, use_stratify: bool = False,
              calibrate_ku: bool = True,
              use_citations: bool = False) -> AnswerResult:
    """V8 作答：分层/普通检索 → 去重 → 确定性时间线注入 → 校准路由 → 假拒答二跳。

    final_evidence 契约（design §3.1）：dedupe 后实际送入最终一次生成调用的
    有序 cards；重试使用 focus=cards[:8] 时 final_evidence 就是 focus。
    """
    from systems.query import analyze_query_rules
    qtype_raw = analyze_query_rules(question)["qtype"]
    stratify = use_stratify and qtype_raw == "multi_session"
    ev = hybrid_retrieve(store, index, question, as_of,
                         stratify_sessions=stratify, session_quota=3)
    cards, info = ev.cards, ev.info
    meta = {"qtype": info["qtype"], "top_bm25": round(ev.bm25_top, 2),
            "top_cos": round(ev.cos_top, 3), "n_evidence": len(cards),
            "visibility": ev.visibility}
    keep_atoms = info["qtype"] in ("temporal_reasoning", "knowledge_update")
    cards = dedupe_atoms(cards, keep_atoms)
    from systems.evidence import budget_evidence
    cards, budget_meta = budget_evidence(cards, question, mark_superseded=True)
    meta.update(budget_meta)
    if not cards:
        meta["abstain"] = "no_evidence"
        return AnswerResult(answer=ABSTAIN, citations=[], evidence=[], citation_status="none")
    final_cards = cards                    # final_evidence 追踪点
    meta["n_evidence"] = len(cards)
    meta["evidence_chars"] = sum(len(c.content) for c in cards)
    meta["stratified"] = stratify

    # 路由：temporal/multi → 旗舰；ku → flash（校准，防过度自信伤 abs）
    route_types = V8_FLAGSHIP_TYPES if calibrate_ku else REASON_TYPES
    use_flag = flagship_cfg is not None and info["qtype"] in route_types
    model_cfg = flagship_cfg if use_flag else chat_cfg
    meta["model"] = model_cfg.name

    hint = QTYPE_HINTS.get(info["qtype"], "")
    system = GEN_SYSTEM_V3 + (CITATION_ADDON if use_citations else "")
    body = "\n".join(evidence_lines(final_cards, mark_superseded=True, question=question))
    # V8.2：时间线仅注入时序/更新题（sub60 消融：利好 temporal/ku，对纯枚举 multi 是噪声）
    tl_ok = use_timeline and info["qtype"] in ("temporal_reasoning", "knowledge_update")
    timeline = build_timeline(final_cards, as_of) if tl_ok else ""
    user = (f"Question date: {as_of or 'unknown'}\nQuestion: {question}\n"
            + (f"Hint: {hint}\n" if hint else "")
            + "\nMemories:\n" + (body if body else "(none)")
            + (f"\n\n{timeline}\n" if timeline else ""))
    comp = backend.complete(task="generate", model_cfg=model_cfg, system=system,
                            user=user, extra={"question": question})
    ans = (comp.text or "").strip() or ABSTAIN
    usage = dict(comp.usage or {})
    citation_status = "none"
    citations: list[int] = []

    # 假拒答恢复（与 V5 相同）；final_evidence 切换为 focus
    if ans.lower().strip(". !") == ABSTAIN_PHRASE and ev.bm25_top >= retry_min_bm25:
        focus = final_cards[:8]
        body2 = "\n".join(evidence_lines(focus, question=question))
        tl2 = build_timeline(focus, as_of) if tl_ok else ""
        comp2 = backend.complete(
            task="generate", model_cfg=chat_cfg,
            system=GEN_SYSTEM_V3 + RETRY_ADDON + (CITATION_ADDON if use_citations else ""),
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
            final_cards = focus           # final_evidence = 重试 focus（design §3.1）
            meta["recovered"] = True

    evidence = [c.brief(i) for i, c in enumerate(final_cards, 1)]
    if use_citations:
        ans, citations, citation_status = parse_citations(ans, len(final_cards))
        # 越界 cite 不产生有效引用（citation_error 已标注）
        citations = [n for n in citations if 1 <= n <= len(final_cards)]
    meta["usage"] = usage
    meta["final_evidence_ids"] = [c.id for c in final_cards]
    return AnswerResult(answer=ans or ABSTAIN, citations=citations,
                        evidence=evidence,
                        citation_status=citation_status if use_citations else "none")


def run(questions: list[dict], out_dir: str | Path, tag: str = "v8",
        model_cfg: ModelConfig | None = None, flagship_cfg: ModelConfig | None = None,
        limit: int | None = None, workers: int = 2,
        use_timeline: bool = True, use_stratify: bool = False,
        calibrate_ku: bool = True, use_citations: bool = False,
        decay_cfg: DecayConfig | None = None, arm: str = "a0",
        data_path: str = "data/longmemeval/longmemeval_oracle.json",
        capacity: int | None = 400) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if capacity == 0:
        capacity = None
    if capacity is not None and (not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1):
        raise ValueError("capacity must be a positive integer, 0, or None")
    backend = OpenAICompatBackend()
    try:
        decay_cfg = decay_cfg or DecayConfig()

        if limit:
            questions = questions[:limit]
        groups = group_by_haystack(questions)

        def build_group(g):
            from contextlib import ExitStack
            with ExitStack() as resources:
                store = resources.enter_context(MemoryStore(":memory:"))
                store.decay_cfg = decay_cfg          # design §4.1：build_group 注入同一配置
                atoms = AtomStore(store, capacity=capacity)
                extracted = extract_group_cached(backend, model_cfg, g)
                from lmem.memory.grounding import contextual_episodes
                ordered = sorted(zip(g["sessions"], extracted), key=lambda pair: pair[0].date)
                for session, _ in ordered:
                    atoms.sources.capture(session, contextual_episodes(session), record_attempts=False)
                for session, atom_dicts in ordered:
                    atoms.apply_atoms_with_stats(session, atom_dicts, sources_captured=True)
                index = resources.enter_context(DenseIndex())
                index.add(store.all_cards())
                resources.pop_all()
                return store, index

        def answer_one(ctx, q):
            store, index = ctx
            try:
                res = answer_v8(store, index, backend, model_cfg, flagship_cfg,
                                q["question"], q.get("question_date"),
                                use_timeline=use_timeline,
                                use_stratify=use_stratify,
                                calibrate_ku=calibrate_ku,
                                use_citations=use_citations)
                meta = {"citations": res.citations, "evidence": res.evidence,
                        "citation_status": res.citation_status}
                return res, meta
            except Exception as e:
                return AnswerResult(answer=ABSTAIN), {"qtype": "error",
                                                      "error": str(e)[:200]}

        t0 = time.time()
        records, usage_total = run_pipeline(
            groups, build_group, answer_one, out_dir, tag, workers=workers)
        n_recovered = sum(1 for r in records if r.get("recovered"))

        write_manifest(out_dir, tag, arm=arm, data_path=data_path,
                       n=len(records), extra={
                           "citations": "on" if use_citations else "off",
                           "decay": decay_cfg.public(),
                           "capacity": capacity,
                           "models": {
                               "generate": getattr(model_cfg, "name", ""),
                               "flagship": getattr(flagship_cfg, "name", "") if flagship_cfg else "",
                           },
                           "prompt_sha256": {
                               "gen_system_v3": hashlib.sha256(
                                   GEN_SYSTEM_V3.encode("utf-8")).hexdigest()[:16],
                           },
                           "flags": {"timeline": use_timeline, "stratify": use_stratify,
                                     "calibrate_ku": calibrate_ku}})

        summary = {"tag": tag, "arm": arm, "n_questions": len(records),
                   "recovered_from_abstain": n_recovered,
                   "elapsed_s": round(time.time() - t0, 1), "usage": usage_total,
                   "citations": "on" if use_citations else "off",
                   "decay": decay_cfg.public(),
                           "capacity": capacity,
                   "flags": {"timeline": use_timeline, "stratify": use_stratify,
                             "calibrate_ku": calibrate_ku},
                   "qtype_dist": dict(Counter(r["question_type"] for r in records))}
        (out_dir / f"run_summary_{tag}.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False))
        return summary
    finally:
        backend.close()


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
    ap.add_argument("--arm", default="a0", choices=["a0", "a1", "a2"],
                    help="a0=legacy(无引用) a1=citation-control a2=decay")
    ap.add_argument("--decay", action="store_true",
                    help="开启强度衰减重排（A2 臂；默认关闭）")
    ap.add_argument("--decay-temperature-days", type=float, default=None)
    ap.add_argument("--decay-retention-floor", type=float, default=None)
    ap.add_argument("--capacity", type=int, default=400, help="Card capacity per Oracle history; 0 disables eviction")
    args = ap.parse_args()
    load_env()
    questions = json.loads(Path(args.data).read_text(encoding="utf-8"))
    tag = "v8_sub%d" % args.subset if args.subset else "v8_full"
    if args.subset:
        questions = stratified_subset(questions, args.subset, args.seed)
    use_citations = args.arm in ("a1", "a2")
    decay_cfg = load_decay_config(enabled=bool(args.decay or args.arm == "a2"),
                                  temperature_days=args.decay_temperature_days,
                                  retention_floor=args.decay_retention_floor)
    run(questions, args.out, tag=tag,
        model_cfg=zhipu_config(),
        flagship_cfg=None if args.no_flagship else zhipu_flagship_config(),
        limit=args.limit or None,
        use_timeline=not args.no_timeline,
        use_stratify=not args.no_stratify,
        calibrate_ku=not args.no_calibrate_ku,
        use_citations=use_citations,
        decay_cfg=decay_cfg, arm=args.arm, data_path=args.data, capacity=args.capacity)


if __name__ == "__main__":
    main()
