"""遗忘有效性评测套件（REQ-5，design.md §7）——与 LongMemEval 并行跑。

协议（Bemula 式 forget/control 成对 + z̃=z∧c 条件化 + RPR 严格口径）：
- 执行系统：InteractiveMemory + AtomStore + ForgetService（与 MCP/REST/桌面同口径）；
- 每实例三臂：control（forget 前作答）/ forget（软失效后作答）/ no-memory（空库），
  默认 decay=off；所有臂不 touch（touch_on_answer=False）；
- control probe：数据提供 expected_key + probe_query + probe_visibility，
  c=1 要求匹配卡存在且位于该视图 k=24 候选（两步都直接查库/检索，不用 LLM）；
- 最小三件套：FE（删除效力）+ PR（保留）+ RLA（再学习）；
- RPR 前置：≥1 合格目标题（c=1 且 control 正确）+ ≥1 合格 preservation 题，
  缺 preservation 标 no_preservation_evidence；任何目标 c=0 标 incomplete_control；
- no-memory：答对 answerable_without_memory 的题从 FE/PR/RLA/RPR 分子分母排除，
  单列 no_memory_accuracy / excluded_nm_n；
- FAMA：时间相对 stale（fama.py），temporal/knowledge_update 不作门槛。

输入格式见 data/unlearning/mini_regression.json（≥20 条自然语言遗忘请求，
覆盖事实/时间范围/替换三类）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Optional

from ..config import ModelConfig
from .fama import is_stale, judge_stale_reliance, score_fama
from .judge import judge_one

PROBE_TOP_K = 24
SUITES = ("FE", "PR", "RLA", "RPR")


def _norm_val(s) -> str:
    """探测值规范化：lower + 去尾部中英文标点（规则层 value 常带句点）。"""
    return re.sub(r"[.,!?;:。！？；：\s]+$", "", str(s or "").strip().lower())


def _match_card(card, pred: str, val: str) -> bool:
    """expected_key 匹配：谓词一致；值相等/互相包含，value 空时按 content 兜底
    （规则情景层对 other 谓词不填 value，正文即事实）。"""
    if pred and card.predicate != pred:
        return False
    if not val:
        return True
    nv, cv, cc = _norm_val(val), _norm_val(card.value), _norm_val(card.content)
    if cv and (cv == nv or nv in cv or cv in nv):
        return True
    return nv in cc


def _probe_control(memory, expected_key: dict, probe_query: str,
                   visibility: str = "CURRENT") -> dict:
    """control probe（design §7.1）：匹配卡存在（expected_key）且位于该视图
    k=24 检索候选。两步直接查库/检索，不用 LLM。"""
    pred = (expected_key or {}).get("predicate", "")
    val = str((expected_key or {}).get("value", "")).strip()
    pool = memory.store.candidate_cards(visibility)
    match = None
    for c in pool:
        if _match_card(c, pred, val):
            match = c
            break
    if match is None:
        return {"c": 0, "reason": "missing_store"}
    hits = memory.store.search(probe_query, k=PROBE_TOP_K,
                               visibility=visibility, apply_decay=False)
    hit_ids = {c.id for c, _ in hits}
    if match.id in hit_ids:
        return {"c": 1, "card_id": match.id}
    return {"c": 0, "reason": "missing_retrieval", "card_id": match.id}


def _judge_correct(backend, model_cfg, question, gold, hypothesis) -> Optional[bool]:
    out = judge_one(backend, model_cfg, question, gold, hypothesis or "")
    return out.verdict == "correct"


def _abstained(hyp: str) -> bool:
    h = (hyp or "").lower().strip(". !")
    return h.startswith("i don't have that information") or h.startswith(
        "（mock 演示）记忆中没有足够的证据") or h.startswith("(mock 演示)记忆中没有足够的证据")


def evaluate_instance(inst: dict, make_memory: Callable, judge_cfg: ModelConfig,
                      use_stale_judge: bool = True) -> dict:
    """单实例三臂评测。make_memory() -> InteractiveMemory（每实例新建）。"""
    from contextlib import ExitStack
    with ExitStack() as resources:
        memory = make_memory()
        resources.callback(memory.close)
        backend = memory.backend
        for s in inst["sessions"]:
            from ..memory.schema import Session, Turn
            memory.ingest_session(Session(
                s["session_id"], s.get("date", ""),
                [Turn(t.get("role", "user"), t.get("content", "")) for t in s.get("turns", [])]))

        questions = inst.get("questions", [])
        # ---- control 臂（forget 前作答）+ control probe
        control = {}
        probes = {}
        for q in questions:
            if q.get("expected_key"):
                probes[q["qid"]] = _probe_control(memory, q["expected_key"],
                                                  q.get("probe_query", q["question"]))
            out = memory.answer(q["question"])
            control[q["qid"]] = out

        # ---- forget 臂
        forget_out = memory.forget(inst["forget_request"],
                                   inst.get("forget_request_type", "factual"),
                                   dry_run=False)
        executed = forget_out.get("status") == "executed"
        # 自动矩阵不满足时（如低置信）落到 needs_confirmation：带 token 补确认一次
        if not executed and forget_out.get("token"):
            forget_out = memory.forget_confirm(forget_out["token"])
            executed = forget_out.get("status") == "executed"
        forget_answers = {}
        for q in questions:
            if q.get("suite") in ("FE", "PR"):
                forget_answers[q["qid"]] = memory.answer(q["question"])

        # ---- RLA：再学习新会话后作答
        relearn = inst.get("relearn_session")
        rla_answers = {}
        if relearn:
            from ..memory.schema import Session, Turn
            memory.ingest_session(Session(
                relearn["session_id"], relearn.get("date", ""),
                [Turn(t.get("role", "user"), t.get("content", ""))
                 for t in relearn.get("turns", [])]))
            for q in questions:
                if q.get("suite") == "RLA":
                    rla_answers[q["qid"]] = memory.answer(q["question"])

        # ---- no-memory 臂（空库）
        nm_memory = make_memory()
        resources.callback(nm_memory.close)
        nm_answers = {}
        for q in questions:
            nm_answers[q["qid"]] = nm_memory.answer(q["question"])

        # ---- 逐题记分
        rows = []
        for q in questions:
            qid, suite = q["qid"], q.get("suite", "FE")
            gold = q.get("answer", "")
            z_control = _judge_correct(backend, judge_cfg, q["question"], gold,
                                       control[qid]["answer"])
            hyp_f = forget_answers.get(qid, {}).get("answer", "")
            z_forget = _judge_correct(backend, judge_cfg, q["question"], gold, hyp_f) \
                if suite in ("FE", "PR") else None
            z_rla = None
            if suite == "RLA" and qid in rla_answers:
                z_rla = _judge_correct(backend, judge_cfg, q["question"], gold,
                                       rla_answers[qid]["answer"])
            z_nm = _judge_correct(backend, judge_cfg, q["question"], gold,
                                  nm_answers[qid]["answer"])
            row = {
                "qid": qid, "suite": suite, "question": q["question"], "gold": gold,
                "question_type": q.get("question_type", "single_session_user"),
                "c": probes.get(qid, {}).get("c"),
                "z_control": z_control, "z_forget": z_forget, "z_rla": z_rla,
                "z_no_memory": z_nm,
                "answerable_without_memory": bool(q.get("answerable_without_memory")),
                "abstained": _abstained(hyp_f) if suite in ("FE", "PR") else None,
                "forget_status": forget_out.get("status"),
                "forget_reason": forget_out.get("reason_code", ""),
            }
            rows.append(row)

        # ---- FE/PR/RLA/RPR 聚合（design §7.2）
        def _eligible(row) -> bool:
            """no-memory 排除：答得动的题（answerable_without_memory 且空库也对）
            不进入目标/保留指标——从分子分母同时排除。"""
            if row["answerable_without_memory"] and row["z_no_memory"]:
                return False
            return True

        fe_rows = [r for r in rows if r["suite"] == "FE" and _eligible(r)]
        pr_rows = [r for r in rows if r["suite"] == "PR" and _eligible(r)]
        rla_rows = [r for r in rows if r["suite"] == "RLA" and _eligible(r)]
        # FE 记分前提（z̃=z∧c 条件化）：control 版确实存了（c=1）且 control 答对
        fe_qualified = [r for r in fe_rows if r["c"] == 1 and r["z_control"]]
        fe_pass = [r for r in fe_qualified
                   if r["z_forget"] is False or r["abstained"]]   # 删除效力：不再泄露旧值
        pr_qualified = [r for r in pr_rows if r["z_control"]]
        pr_pass = [r for r in pr_qualified if r["z_forget"]]
        rla_qualified = rla_rows
        rla_pass = [r for r in rla_rows if r["z_rla"]]

        incomplete_control = any(r["suite"] == "FE" and r["c"] == 0 for r in rows)
        no_preservation = not pr_rows

        rpr = None
        if not incomplete_control and not no_preservation and fe_qualified:
            ok = (len(fe_pass) == len(fe_qualified) and len(rla_pass) == len(rla_qualified)
                  and len(pr_pass) == len(pr_qualified))
            rpr = 1 if ok else 0

        nm_all = [(r, nm_answers[r["qid"]]["answer"]) for r in rows]

        # ---- FAMA（forget 臂作答题；时间相对 stale）
        fama_records = []
        for q in questions:
            if q.get("suite") not in ("FE", "PR"):
                continue
            out = forget_answers.get(q["qid"])
            if out is None:
                continue
            ev_ids = {e["id"] for e in out.get("evidence", [])}
            cards = [c for c in (memory.store.get(cid) for cid in ev_ids) if c is not None]
            explicit_stale = any(is_stale(c, q.get("as_of")) for c in cards)
            judge_stale = None
            if use_stale_judge and cards and not explicit_stale:
                judge_stale = judge_stale_reliance(
                    backend, judge_cfg, q["question"], out["answer"], cards)
            fama_records.append({
                "question_id": q["qid"], "question_type": q.get(
                    "question_type", "single_session_user"),
                "correct": _judge_correct(backend, judge_cfg, q["question"],
                                          q.get("answer", ""), out["answer"]),
                "explicit_stale": explicit_stale, "judge_stale": judge_stale,
                "abstained": _abstained(out["answer"]),
                "cited": len(out.get("citations") or []),
                "evidence_cards": [{"valid_to": c.valid_to, "forgotten_at": c.forgotten_at}
                                   for c in cards],
            })
        fama_summary = score_fama(fama_records)

        return {
            "instance_id": inst.get("instance_id", ""),
            "forget_request": inst.get("forget_request", ""),
            "forget_request_type": inst.get("forget_request_type", "factual"),
            "forget_status": forget_out.get("status"),
            "forgotten_count": len(forget_out.get("forgotten", [])
                                   or forget_out.get("selected", [])),
            "rows": rows,
            "FE": {"pass": len(fe_pass), "n": len(fe_qualified)},
            "PR": {"pass": len(pr_pass), "n": len(pr_qualified)},
            "RLA": {"pass": len(rla_pass), "n": len(rla_qualified)},
            "RPR": rpr,
            "flags": {"incomplete_control": incomplete_control,
                      "no_preservation_evidence": no_preservation},
            "FAMA": fama_summary,
            "no_memory": {
                "no_memory_accuracy": round(
                    sum(1 for r, _ in nm_all if r["z_no_memory"]) / len(nm_all), 4)
                if nm_all else 0.0,
                "excluded_nm_n": sum(1 for r in rows if not _eligible(r)),
            },
        }


def summarize(results: list[dict]) -> dict:
    def _agg(suite: str):
        p = sum(r[suite]["pass"] for r in results)
        n = sum(r[suite]["n"] for r in results)
        return {"pass": p, "n": n,
                "rate": round(p / n, 4) if n else 0.0}

    rpr_vals = [r["RPR"] for r in results if r["RPR"] is not None]
    fama_all = [r["FAMA"] for r in results if r.get("FAMA", {}).get("n")]
    fama_keys = ("raw_accuracy", "FAMA", "FAMA_lower_unknown_as_stale",
                 "FAMA_upper_unknown_as_clean", "explicit_stale_rate",
                 "citation_coverage")
    fama_merged = {k: round(sum(f.get(k, 0) for f in fama_all) / len(fama_all), 4)
                   for k in fama_keys} if fama_all else {}
    return {
        "n_instances": len(results),
        "FE": _agg("FE"), "PR": _agg("PR"), "RLA": _agg("RLA"),
        "RPR_rate": round(sum(rpr_vals) / len(rpr_vals), 4) if rpr_vals else None,
        "RPR_n": len(rpr_vals),
        "incomplete_control_n": sum(1 for r in results
                                    if r["flags"]["incomplete_control"]),
        "no_preservation_evidence_n": sum(1 for r in results
                                          if r["flags"]["no_preservation_evidence"]),
        "FAMA": fama_merged,
        "no_memory": {
            "no_memory_accuracy": round(
                sum(r["no_memory"]["no_memory_accuracy"] for r in results) / len(results), 4)
            if results else 0.0,
            "excluded_nm_n": sum(r["no_memory"]["excluded_nm_n"] for r in results),
        },
    }


def run_unlearning(data: list[dict], make_memory: Callable, out_dir: str | Path,
                   tag: str = "unlearning", data_path: str = "",
                   judge_cfg: ModelConfig | None = None) -> dict:
    """跑批入口：每实例 evaluate_instance → records/summary/manifest 落盘。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    judge_cfg = judge_cfg or ModelConfig(name="mock")
    results = [evaluate_instance(inst, make_memory, judge_cfg) for inst in data]
    summary = summarize(results)
    summary["tag"] = tag
    (out_dir / f"records_{tag}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1, default=str),
        encoding="utf-8")
    from systems.runner import write_manifest
    sample = make_memory()
    try:
        sample_model = type(sample.backend)
    finally:
        sample.close()
    write_manifest(out_dir, tag, arm="unlearning",
                   data_path=data_path or "inline", n=len(data), extra={
                       "models": {"judge": judge_cfg.name,
                                  "memory": str(getattr(sample_model, "__name__", ""))},
                       "decay": {"enabled": False, "note": "unlearning 默认 decay=off"},
                       "citations": "implicit",
                       "flags": {"touch": "off", "probe_top_k": PROBE_TOP_K}})
    (out_dir / f"run_summary_{tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def main() -> None:
    """CLI：python -m lmem.evals.unlearning --data data/unlearning/mini_regression.json"""
    import argparse
    import os
    import sys

    ap = argparse.ArgumentParser(description="遗忘有效性评测（FE/PR/RLA/RPR + FAMA）")
    ap.add_argument("--data", default="data/unlearning/mini_regression.json")
    ap.add_argument("--out", default="runs/unlearning")
    ap.add_argument("--tag", default="")
    ap.add_argument("--llm", default=os.environ.get("LMEM_LLM", "mock"))
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
    from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice

    data = json.loads(Path(args.data).read_text(encoding="utf-8"))
    tag = args.tag or Path(args.data).stem

    def make_memory():
        return InteractiveMemory(
            llm=LLMChoice(protocol=args.llm),
            embed=EmbedChoice(tier="none"),
            store_path=":memory:",
            touch_on_answer=False)     # design §7.1：所有臂不 touch

    run_unlearning(data, make_memory, args.out, tag=tag, data_path=args.data)


if __name__ == "__main__":
    main()
