"""V3「分层记忆」—— LLM 原子/情景双层写入 + 混合检索（薄组合层）。

原子层（AtomStore/extract_atoms/缓存）已移至 systems/write.py；检索统一走
systems/retrieval.hybrid_retrieve；提示词在 systems/prompts.py。
本文件保留 V3 的组合方式与评测入口。选型理由见 ITERATIONS.md 迭代三。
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
from systems.write import (AtomStore, atom_text, dedupe_atoms,  # noqa: F401
                           extract_atoms, extract_cards_rules, extract_group_cached,
                           ingest_rules)
from systems.retrieval import retrieve_atoms  # noqa: F401
from systems.prompts import GEN_SYSTEM_V3, QTYPE_HINTS
from systems.config import deepseek_config, load_env
from systems.evalkit import stratified_subset

# 兼容别名：旧调用方使用 v3._dedupe_atoms
_dedupe_atoms = dedupe_atoms

ABSTAIN = "I don't have that information in my memory."


def answer_question(store: MemoryStore, index: DenseIndex, backend: OpenAICompatBackend,
                    model_cfg: ModelConfig, question: str, as_of: str | None) -> tuple[str, dict]:
    """V3 作答：混合检索 → 原子去重（时序/更新题保留原子结构）→ 短答案。"""
    cards, bm25_top, info, cos_top = retrieve_atoms(store, index, question, as_of)
    meta = {"qtype": info["qtype"], "top_bm25": round(bm25_top, 2),
            "top_cos": round(cos_top, 3), "n_evidence": len(cards)}
    if not cards:
        meta["abstain"] = "score_gate"
        return ABSTAIN, meta
    keep_atoms = info["qtype"] in ("temporal_reasoning", "knowledge_update")
    cards = dedupe_atoms(cards, keep_atoms)
    meta["n_evidence_after_dedupe"] = len(cards)
    meta["evidence_chars"] = sum(len(c.content) for c in cards)
    lines = []
    for i, c in enumerate(cards, 1):
        span = c.valid_from + ("" if not c.valid_to else "→" + c.valid_to + "(superseded)")
        lines.append(f"[{i}] ({span}) {c.content}")
    hint = QTYPE_HINTS.get(info["qtype"], "")
    user = (f"Question date: {as_of or 'unknown'}\nQuestion: {question}\n"
            + (f"Hint: {hint}\n" if hint else "")
            + "\nMemories:\n" + ("\n".join(lines) if lines else "(none)"))
    comp = backend.complete(task="generate", model_cfg=model_cfg, system=GEN_SYSTEM_V3,
                            user=user, extra={"question": question})
    ans = (comp.text or "").strip() or ABSTAIN
    meta["usage"] = comp.usage
    return ans, meta


def run(questions: list[dict], out_dir: str | Path, tag: str = "v3",
        model_cfg: ModelConfig | None = None, extract_cfg: ModelConfig | None = None,
        limit: int | None = None, workers: int = 3) -> dict:
    from systems.runner import run_pipeline
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_cfg = model_cfg or deepseek_config()
    extract_cfg = extract_cfg or model_cfg
    backend = OpenAICompatBackend()
    try:

        if limit:
            questions = questions[:limit]
        groups = group_by_haystack(questions)

        def build_group(g):
            from contextlib import ExitStack
            with ExitStack() as resources:
                store = resources.enter_context(MemoryStore(":memory:"))
                atoms = AtomStore(store)
                extracted = extract_group_cached(backend, extract_cfg, g)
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
                ans, meta = answer_question(store, index, backend, model_cfg,
                                            q["question"], q.get("question_date"))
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
    ap.add_argument("--out", default="runs/v3")
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    load_env()
    questions = json.loads(Path(args.data).read_text(encoding="utf-8"))
    tag = "v3_sub%d" % args.subset if args.subset else "v3_full"
    if args.subset:
        questions = stratified_subset(questions, args.subset)
    run(questions, args.out, tag=tag, limit=args.limit or None)


if __name__ == "__main__":
    main()
