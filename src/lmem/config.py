"""配置定义与加载。

约定：
- 所有字段都有内置默认值（与 configs/default.yaml 对应）；
- API Key 一律从环境变量读取，不落盘；
- 模型规格（上下文窗口等）未硬编码——由 probe 子命令实测。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional

from lmem.verification import (DEFAULT_VERIFICATION_STRATEGY, VerificationStrategy,
                               validate_verification_strategy)

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


def env_or_none(name: str) -> Optional[str]:
    v = os.environ.get(name)
    return v if v else None


def _apply_fields(obj, d: dict):
    """dataclass 配置节统一的 apply：只认已知字段（未知 YAML 键忽略）。"""
    allowed = {k: d[k] for k in d if k in type(obj).__dataclass_fields__}
    return replace(obj, **allowed)


@dataclass
class ModelConfig:
    name: str = ""
    base_url: str = ""
    api_key_env: str = ""
    temperature: float = 0.2
    max_tokens: int = 1500
    # None = 不向 API 传思考开关；True/False = 显式传 extra_body.thinking
    thinking: Optional[bool] = None
    extra_body: dict = field(default_factory=dict)
    api_key_value: Optional[str] = field(default=None, repr=False)
    protocol: str = "openai"

    def api_key(self) -> Optional[str]:
        if self.api_key_value is not None:
            if self.api_key_value.startswith("ENV:"):
                name = self.api_key_value[4:].strip()
                value = env_or_none(name) if name else None
                if not value:
                    raise ValueError("显式引用的 API Key 环境变量未设置")
                return value
            return self.api_key_value or None
        return env_or_none(self.api_key_env) if self.api_key_env else None

    def has_key(self) -> bool:
        return self.api_key() is not None

    def apply(self, d: dict) -> "ModelConfig":
        return _apply_fields(self, d)


@dataclass
class RouterConfig:
    # flash_only | cascade | by_type | flagship_only
    strategy: str = "cascade"
    cascade_confidence: float = 0.55
    # by_type 策略下按题型路由（pick_model 只读这张表）
    type_routes: dict = field(
        default_factory=lambda: {
            "single_session_user": "flash",
            "single_session_assistant": "flash",
            "single_session_preference": "flash",
            "multi_session": "flagship",
            "temporal_reasoning": "flagship",
            "knowledge_update": "flagship",
            "abstention": "flash",
        }
    )

    def apply(self, d: dict) -> "RouterConfig":
        return _apply_fields(self, d)


@dataclass
class GateConfig:
    coverage_min: float = 0.25
    confidence_min: float = 0.30

    def apply(self, d: dict) -> "GateConfig":
        return _apply_fields(self, d)


@dataclass
class RetrieverConfig:
    bm25_top_k: int = 24
    as_of_filter: bool = True
    profile_max: int = 5
    # 强度衰减（design §4.1）：YAML 层配置，经 load_decay_config 适配进 store
    # （代码默认 < 此 dict < LMEM_DECAY_* 环境变量 < 显式 CLI）
    decay: dict = field(default_factory=dict)

    def apply(self, d: dict) -> "RetrieverConfig":
        return _apply_fields(self, d)


@dataclass
class WriterConfig:
    supersede_on_conflict: bool = True
    capacity: int | None = 400

    def apply(self, d: dict) -> "WriterConfig":
        return _apply_fields(self, d)


@dataclass
class HarnessConfig:
    backend: str = "mock"  # Explicit auto remains supported for legacy configurations.
    store_path: str = ":memory:"
    flash: ModelConfig = field(default_factory=ModelConfig)
    flagship: ModelConfig = field(
        default_factory=lambda: ModelConfig(max_tokens=2000)
    )
    judge: ModelConfig = field(
        default_factory=lambda: ModelConfig(max_tokens=800)
    )
    router: RouterConfig = field(default_factory=RouterConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    retriever: RetrieverConfig = field(default_factory=RetrieverConfig)
    writer: WriterConfig = field(default_factory=WriterConfig)
    space: str = "default"
    verification_strategy: VerificationStrategy = DEFAULT_VERIFICATION_STRATEGY

    def __post_init__(self):
        validate_verification_strategy(self.verification_strategy)

    def effective_backend(self) -> str:
        """auto：任一模型配了 Key 就走真实 API，否则 Mock 演示模式。"""
        if self.backend == "auto":
            return self.flash.protocol if (self.flash.has_key() or self.flagship.has_key()) else "mock"
        if self.backend == "openai":
            return self.flash.protocol
        return self.backend

    def apply(self, d: dict) -> "HarnessConfig":
        c = self
        for key in ("backend", "store_path", "space", "verification_strategy"):
            if key in d:
                c = replace(c, **{key: d[key]})
        for key, cls in (
            ("flash", ModelConfig),
            ("flagship", ModelConfig),
            ("judge", ModelConfig),
        ):
            if isinstance(d.get(key), dict):
                c = replace(c, **{key: getattr(c, key).apply(d[key])})
        for key, attr in (
            ("router", "router"),
            ("gate", "gate"),
            ("retriever", "retriever"),
            ("writer", "writer"),
        ):
            if isinstance(d.get(key), dict):
                c = replace(c, **{attr: getattr(c, attr).apply(d[key])})
        return c


def load_config(path: Optional[str] = None) -> HarnessConfig:
    """从 YAML 加载配置；文件不存在时返回内置默认值。"""
    cfg = HarnessConfig()
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    if p.exists():
        import yaml
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        cfg = cfg.apply(data)
    return cfg
