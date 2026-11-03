"""全量日期格式/年龄/R 分布审计（design.md §2.1/§9，阶段 A 验收）。

CLI：
    python -m lmem.evals.date_audit --data data/longmemeval/longmemeval_oracle.json

输出 JSON（runs/date_audit/audit_<name>.json）与控制台摘要：
- 日期格式分布：ISO / 斜杠 / LongMemEval "YYYY/MM/DD (Www) HH:MM" / 空 / 不可解析；
- 入库后规范化校验：全部 sessions 日期应为 ISO（无混合字典序）；
- 年龄分布（as_of 基与 today 基两套，证明 today 基不可用于回放）：
  min/p50/p90/p99/max；
- R 分布与 floor 命中率（默认 T=180、floor=0.05）：
  invalid_date_cards=0 才允许 A2 闸门（fail-closed）。
"""

from __future__ import annotations

import json
from pathlib import Path

from ..memory.strength import DECAY_VERSION, DecayConfig
from ..memory.timebase import normalize_day, parse_day, today_iso
from .longmemeval import load_questions


def _pct(sorted_vals: list[float], p: float):
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, int(round(p / 100.0 * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def _classify_format(raw: str) -> str:
    s = str(raw or "").strip()
    if not s:
        return "empty"
    if s[:10].replace("/", "-").count("-") == 2 and normalize_day(s) == s[:10]:
        return "iso" if "/" not in s else "slash"
    if normalize_day(s):
        return "longmemeval" if "(" in s else "slash"
    return "unparseable"


def audit_questions(questions: list[dict],
                    cfg: DecayConfig | None = None) -> dict:
    cfg = cfg or DecayConfig()
    fmt_counter: dict[str, int] = {}
    invalid_dates: list[str] = []
    ages_asof: list[float] = []
    ages_today: list[float] = []
    n_sessions = 0
    n_questions = len(questions)

    from ..memory.schema import MemoryCard  # noqa: F401（协议对齐提示）  # pragma: no cover

    for q in questions:
        qdate = normalize_day(q.get("question_date", ""))
        dates = q.get("haystack_dates") or [""] * len(q.get("haystack_sessions", []))
        for raw in dates:
            n_sessions += 1
            fmt = _classify_format(raw)
            fmt_counter[fmt] = fmt_counter.get(fmt, 0) + 1
            iso = normalize_day(raw)
            if not iso and str(raw or "").strip():
                invalid_dates.append(str(raw)[:32])
                continue
            sess = parse_day(iso)
            if sess is None:
                continue
            if qdate:
                a = parse_day(qdate)
                if a:
                    ages_asof.append(float(max(0, (a - sess).days)))
            t = parse_day(today_iso())
            if t:
                ages_today.append(float(max(0, (t - sess).days)))

    ages_asof.sort()
    ages_today.sort()
    # R 分布：access_count=0（无使用记录）的典型卡——与真实重排共用同一公式
    from lmem.memory.strength import retention_from_age

    def _r(age: float) -> float:
        return retention_from_age(int(max(0.0, age)), 0, cfg)

    r_vals_asof = sorted(_r(a) for a in ages_asof)
    r_vals_today = sorted(_r(a) for a in ages_today)
    floor_hit_today = sum(1 for r in r_vals_today if r <= cfg.retention_floor + 1e-9)
    floor_hit_asof = sum(1 for r in r_vals_asof if r <= cfg.retention_floor + 1e-9)

    return {
        "n_questions": n_questions,
        "n_sessions": n_sessions,
        "date_formats": fmt_counter,
        "unparseable_samples": invalid_dates[:10],
        "invalid_date_count": len(invalid_dates),
        "invalid_date_cards": len(invalid_dates),   # 语义同 §9：非空不可解析计数
        "age_days_as_of": {k: _pct(ages_asof, p)
                           for k, p in (("min", 0), ("p50", 50), ("p90", 90),
                                        ("p99", 99), ("max", 100))},
        "age_days_today": {k: _pct(ages_today, p)
                           for k, p in (("min", 0), ("p50", 50), ("p90", 90),
                                        ("p99", 99), ("max", 100))},
        "decay": {"temperature_days": cfg.temperature_days,
                  "retention_floor": cfg.retention_floor,
                  "version": DECAY_VERSION},
        "retention": {
            "as_of": {"min": r_vals_asof[0] if r_vals_asof else None,
                      "p50": _pct(r_vals_asof, 50), "p90": _pct(r_vals_asof, 90),
                      "max": r_vals_asof[-1] if r_vals_asof else None,
                      "floor_hits": floor_hit_asof,
                      "floor_hit_rate": round(floor_hit_asof / len(r_vals_asof), 4)
                      if r_vals_asof else None},
            "today": {"min": r_vals_today[0] if r_vals_today else None,
                      "p50": _pct(r_vals_today, 50), "p90": _pct(r_vals_today, 90),
                      "max": r_vals_today[-1] if r_vals_today else None,
                      "floor_hits": floor_hit_today,
                      "floor_hit_rate": round(floor_hit_today / len(r_vals_today), 4)
                      if r_vals_today else None},
        },
        "a2_gate_invalid_date_cards_zero": len(invalid_dates) == 0,
    }


def format_summary(a: dict) -> str:
    lines = [
        f"题目 {a['n_questions']} │ 会话 {a['n_sessions']}",
        f"日期格式分布：{a['date_formats']}",
        f"非空不可解析日期：{a['invalid_date_count']}"
        + ("（A2 闸门要求 =0 ✓）" if a["invalid_date_count"] == 0
           else "（A2 闸门 fail-closed ✗）"),
        f"as_of 基年龄(天)：{a['age_days_as_of']}",
        f"today 基年龄(天)：{a['age_days_today']}",
        f"R(as_of)：{a['retention']['as_of']}",
        f"R(today)：{a['retention']['today']}",
        f"decay={a['decay']}",
    ]
    return "\n".join(lines)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="日期格式/年龄/R 分布审计")
    ap.add_argument("--data", default="data/longmemeval/longmemeval_oracle.json")
    ap.add_argument("--out", default="runs/date_audit")
    ap.add_argument("--temperature-days", type=float, default=None)
    ap.add_argument("--retention-floor", type=float, default=None)
    args = ap.parse_args()

    cfg = DecayConfig()
    if args.temperature_days is not None:
        cfg.temperature_days = args.temperature_days
    if args.retention_floor is not None:
        cfg.retention_floor = args.retention_floor

    questions = load_questions(args.data)
    report = audit_questions(questions, cfg)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = Path(args.data).stem
    (out_dir / f"audit_{name}_T{int(cfg.temperature_days)}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(format_summary(report))


if __name__ == "__main__":
    main()
