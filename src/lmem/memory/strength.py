"""记忆强度与 Ebbinghaus 式保留分（REQ-2，design.md §4）。

公式（design §4.2，天基重标定：T_days 网格 {30,90,180,365}，不再引入 turn 公式）：
- anchor = last_accessed or observed_at（ISO 日历日）
- n_t    = max(0, (effective_now - anchor).days)
- F      = min(1, log1p(max(0, access_count)) / log1p(10))
- S      = (1 + F) * T_days
- n_t=0 → R=1；否则 R = max(R_floor, exp(-n_t / S))

utility 不进入 R（AtomStore confidence 常 0.9，U 与 F 重复且会让分母失真），
仅随 touch 做质量 EMA（α=utility_alpha，q ∈ {1, 0, 0.5}）。

两个时钟（design §4.2）：
- 生产且无 as_of：effective_now = wall-clock ISO day
- 提供 as_of 的回放/历史查询：effective_now = normalize_day(as_of/question_date)

R 只重排不淘汰：被降权卡仍在库，touch 后 n_t 归零即恢复。
DecayConfig 默认 enabled=False（灰度总开关默认关闭是本轮硬约束）。
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from typing import Mapping, Optional

from .schema import MemoryCard
from .timebase import count_invalid, normalize_day_strict, parse_day, today_iso

DECAY_VERSION = "day-based-v1"


@dataclass
class DecayConfig:
    """衰减配置（唯一 loader 见 load_decay_config）。"""
    enabled: bool = False
    temperature_days: float = 180.0
    retention_floor: float = 0.05
    utility_alpha: float = 0.2

    def public(self) -> dict:
        return {"enabled": self.enabled, "temperature_days": self.temperature_days,
                "retention_floor": self.retention_floor,
                "utility_alpha": self.utility_alpha, "version": DECAY_VERSION}


_ENV_FIELDS = {
    "enabled": ("LMEM_DECAY_ENABLED", bool),
    "temperature_days": ("LMEM_DECAY_TEMPERATURE_DAYS", float),
    "retention_floor": ("LMEM_DECAY_RETENTION_FLOOR", float),
    "utility_alpha": ("LMEM_DECAY_UTILITY_ALPHA", float),
}


def _parse_bool(v: str) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def load_decay_config(base: Optional[DecayConfig] = None,
                      env: Optional[Mapping[str, str]] = None,
                      **cli) -> DecayConfig:
    """唯一 DecayConfig loader（design §4.1）。

    优先级：代码默认 < base（Harness YAML 已解析的 DecayConfig / dict）
    < 环境变量 LMEM_DECAY_* < 显式 CLI 覆盖。
    """
    cfg = base if isinstance(base, DecayConfig) else DecayConfig()
    if isinstance(base, Mapping):
        cfg = replace(cfg, **{k: v for k, v in base.items()
                              if k in DecayConfig.__dataclass_fields__})
    env_map = os.environ if env is None else env
    for field_name, (env_key, cast) in _ENV_FIELDS.items():
        raw = env_map.get(env_key)
        if raw is None or str(raw).strip() == "":
            continue
        try:
            value = _parse_bool(raw) if cast is bool else cast(raw)
        except (TypeError, ValueError):
            count_invalid(f"decay_env:{env_key}")
            continue
        cfg = replace(cfg, **{field_name: value})
    for field_name, value in cli.items():
        if field_name in DecayConfig.__dataclass_fields__ and value is not None:
            cfg = replace(cfg, **{field_name: value})
    return cfg


def effective_now(as_of=None) -> str:
    """两个时钟的统一入口：有 as_of 用其规范化日，否则 wall-clock 日。

    非空非法 as_of 返回 None（调用方按 design §2.1 第 2 层报参数错误）。
    """
    if as_of is None or str(as_of).strip() == "":
        return today_iso()
    return normalize_day_strict(as_of)


def retention_from_age(n_t_days: int, access_count: int, cfg: DecayConfig) -> float:
    """按年龄与使用频次算保留分的纯函数——retention 与 date_audit 审计共用，
    防止审计口径与真实重排静默分叉。n_t_days<=0 → 1.0。"""
    if n_t_days <= 0:
        return 1.0
    f = min(1.0, math.log1p(max(0, access_count)) / math.log1p(10))
    s = (1.0 + f) * max(1.0, float(cfg.temperature_days))
    return max(cfg.retention_floor, math.exp(-n_t_days / s))


def retention(card: MemoryCard, now_day, cfg: DecayConfig) -> float:
    """单卡保留分 R；anchor 缺失/无效时 fail-open R=1 并计数（design §2.1）。"""
    anchor = card.last_accessed or card.observed_at
    a, n = parse_day(anchor), parse_day(now_day)
    if a is None or n is None:
        count_invalid(f"retention_anchor:{card.id}")
        return 1.0
    return retention_from_age(max(0, (n - a).days), card.access_count, cfg)


def rerank_in_place(scored: list[tuple[str, float]], cards_by_id: Mapping[str, MemoryCard],
                    now_day, cfg: DecayConfig) -> list[tuple[str, float]]:
    """集合内重排（design §4.3）：候选 id 集合固定后，分数乘 R 再稳定排序。

    decay 关闭时原样返回（不计算 R、不改变顺序）。
    """
    if not cfg.enabled:
        return scored
    out = [(cid, s * retention(cards_by_id[cid], now_day, cfg)
            if cid in cards_by_id else s) for cid, s in scored]
    out.sort(key=lambda x: -x[1])   # Python 稳定排序：同分保持原相对次序
    return out


def utility_ema(current: Optional[float], quality: float, alpha: float) -> float:
    """质量 EMA：u' = (1-α)·u + α·q；无历史值时以 q 起步。"""
    base = current if current is not None else quality
    return (1.0 - alpha) * base + alpha * quality
