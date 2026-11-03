"""A0/A1/A2 三臂机械判定（design.md §5.2/§5.3——本轮补齐的计算工具）。

判定链（全部机械、可复算）：
1. A0 < 0.922 → baseline_drift（阻塞 A1/A2，不降标）；
2. A1 < 0.922 → 禁止 T 扫描（本轮只交付 decay=off 机制并上报）；
3. A1 达标才跑 A2：pass_decay = (A2 ≥ 0.922) AND (A1 − A2 ≤ 0.005)；
4. 逐题配对翻转数、McNemar exact p（二项精确法）、bootstrap 95% CI(A2−A1)；
   CI 上界 < −0.01 → material_regression（不得声明收益或转默认）。

输入：每臂一个 verdict 文件（JSON 数组 [{question_id, correct: 0|1}, ...]，
由 judge_official 对 hyp_<tag>.jsonl 判分产出）。三臂同数据 SHA、按
question_id 严格配对，禁止子集冒充全量。

CLI：
    python -m systems.three_arm --a0 a0.json --a1 a1.json --a2 a2.json \
        [--baseline 0.922] [--a2-min-delta 0.005] [--ci-upper-min -0.01] \
        [--out runs/v8/arm_gate.json]
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

BASELINE = 0.922
A2_MIN_DELTA = 0.005        # A1 − A2 ≤ 0.005
CI_UPPER_MIN = -0.01        # CI 上界 < −0.01 → material_regression
N_BOOT = 10000


def load_verdicts(path: str | Path) -> dict[str, int]:
    """verdict 文件 → {question_id: 0|1}；重复 qid 报错（配对唯一性）。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, int] = {}
    for row in data:
        qid = str(row["question_id"])
        if qid in out:
            raise ValueError(f"verdict 文件内 question_id 重复: {qid}")
        out[qid] = 1 if int(row.get("correct", 0)) == 1 else 0
    if not out:
        raise ValueError(f"{path} 无有效 verdict")
    return out


def paired_flips(va: dict[str, int], vb: dict[str, int]) -> dict:
    """按 question_id 配对：n11/n00/n10/n01（a→b 方向）。子集冒充全量报错。"""
    if set(va) != set(vb):
        missing = set(va) ^ set(vb)
        raise ValueError(f"两臂 question_id 集合不一致（差异 {len(missing)} 题，"
                         "禁止子集冒充全量）")
    n11 = n00 = n10 = n01 = 0
    for qid in va:
        x, y = va[qid], vb[qid]
        if x and y:
            n11 += 1
        elif not x and not y:
            n00 += 1
        elif x and not y:
            n10 += 1        # a 对 → b 错
        else:
            n01 += 1        # a 错 → b 对
    return {"n": len(va), "n11": n11, "n00": n00, "n10": n10, "n01": n01,
            "flips": n10 + n01}


def mcnemar_exact_p(n10: int, n01: int) -> float:
    """McNemar exact p（二项精确双边检验，n=n10+n01，p=0.5）。

    p = 2 * min P(X <= min(n10,n01)) ，封顶 1.0；n10+n01=0 → p=1。
    """
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def bootstrap_paired_ci(va: dict[str, int], vb: dict[str, int],
                        n_boot: int = N_BOOT, seed: int = 42,
                        alpha: float = 0.05) -> list[float]:
    """逐题配对差（b−a）的百分位 bootstrap CI（默认 95%）。"""
    qids = sorted(va)
    deltas = [vb[q] - va[q] for q in qids]
    rng = random.Random(seed)
    n = len(deltas)
    means = []
    for _ in range(n_boot):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_idx = max(0, math.floor((alpha / 2) * n_boot) - 1)
    hi_idx = min(n_boot - 1, math.ceil((1 - alpha / 2) * n_boot) - 1)
    return [round(means[lo_idx], 6), round(means[hi_idx], 6)]


def accuracy(v: dict[str, int]) -> float:
    return round(sum(v.values()) / len(v), 4) if v else 0.0


def evaluate_arms(a0: dict[str, int], a1: dict[str, int],
                  a2: dict[str, int] | None = None,
                  baseline: float = BASELINE,
                  a2_min_delta: float = A2_MIN_DELTA,
                  ci_upper_min: float = CI_UPPER_MIN,
                  n_boot: int = N_BOOT) -> dict:
    """机械闸门主入口（design §5.2）。返回结构直接落 run manifest/报告。"""
    out: dict = {"baseline": baseline,
                 "A0": {"accuracy": accuracy(a0), "n": len(a0)}}
    a0_acc = accuracy(a0)
    out["A0"]["baseline_drift"] = a0_acc < baseline
    if out["A0"]["baseline_drift"]:
        out["blocked_at"] = "A0"
        out["action"] = ("baseline_drift：固定 manifest 的模型/数据/commit 重跑；"
                         "仍失败则阻塞 A1/A2，不降标")
        return out
    out["A1"] = {"accuracy": accuracy(a1), "n": len(a1)}
    if accuracy(a1) < baseline:
        out["A1"]["gate"] = "failed"
        out["blocked_at"] = "A1"
        out["action"] = ("A1 < baseline：禁止 T 扫描，本轮只交付 decay=off 机制"
                         "并上报，不得以“A1/A2 无差异”放行")
        return out
    if a2 is None:
        out["A1"]["gate"] = "passed"
        out["action"] = "A1 达标，可跑 A2"
        return out
    # A2 判定（双阈值 + 配对统计）
    out["A2"] = {"accuracy": accuracy(a2), "n": len(a2)}
    out["pair_A1_A2"] = paired_flips(a1, a2)
    fl = out["pair_A1_A2"]
    out["pair_A1_A2"]["mcnemar_exact_p"] = round(
        mcnemar_exact_p(fl["n10"], fl["n01"]), 6)
    out["pair_A1_A2"]["ci95_A2_minus_A1"] = bootstrap_paired_ci(
        a1, a2, n_boot=n_boot)
    a1_acc, a2_acc = accuracy(a1), accuracy(a2)
    # round 消浮点抖动：1.0 − 0.995 在二进制下为 0.005000…4，不应误判超阈
    out["A2"]["pass_decay"] = bool(
        a2_acc >= baseline
        and round(a1_acc - a2_acc, 6) <= a2_min_delta + 1e-9)
    ci = out["pair_A1_A2"]["ci95_A2_minus_A1"]
    out["A2"]["material_regression"] = bool(ci[1] < ci_upper_min)
    out["A1"]["gate"] = "passed"
    out["A2"]["gate"] = "passed" if out["A2"]["pass_decay"] else "failed"
    if out["A2"]["material_regression"]:
        out["action"] = ("material_regression（CI 上界 < %.3f）：不得声明收益"
                         "或转默认" % ci_upper_min)
    elif out["A2"]["pass_decay"]:
        out["action"] = "pass_decay：A2 达双阈值"
    else:
        out["action"] = "A2 未达双阈值：机制实现留档，不声明收益"
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="A0/A1/A2 三臂机械判定（§5.2）")
    ap.add_argument("--a0", required=True, help="A0 verdict JSON")
    ap.add_argument("--a1", required=True, help="A1 verdict JSON")
    ap.add_argument("--a2", default="", help="A2 verdict JSON（缺省=只判 A0/A1）")
    ap.add_argument("--baseline", type=float, default=BASELINE)
    ap.add_argument("--a2-min-delta", type=float, default=A2_MIN_DELTA)
    ap.add_argument("--ci-upper-min", type=float, default=CI_UPPER_MIN)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out", default="", help="结果 JSON 落盘路径")
    args = ap.parse_args()

    a0 = load_verdicts(args.a0)
    a1 = load_verdicts(args.a1)
    a2 = load_verdicts(args.a2) if args.a2 else None
    report = evaluate_arms(a0, a1, a2, baseline=args.baseline,
                           a2_min_delta=args.a2_min_delta,
                           ci_upper_min=args.ci_upper_min,
                           n_boot=args.n_boot)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
