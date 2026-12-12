"""后端配置工厂与环境加载（全部版本共用的中立模块）。

任何模块需要 ModelConfig 都从这里取，禁止再从版本文件（v1_lexical 等）导入配置。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from lmem.config import ModelConfig
from lmem.envfile import read_env_file


def load_env(env_path: str | Path = ".env") -> None:
    """把 .env 的键值写入环境变量（已存在的环境变量优先，不覆盖）。"""
    for key, value in read_env_file(Path(env_path)).items():
        os.environ.setdefault(key, value)


def load_checkout_env(source_root: Path) -> None:
    """Locate the launcher's .env even when its installed package is in a venv."""
    prefix = Path(sys.prefix)
    if prefix.name == ".lmem-runtime" and (prefix / ".lmem-install.json").is_file():
        source_root = prefix.parent
    load_env(source_root / ".env")


def deepseek_config() -> ModelConfig:
    return ModelConfig(
        name=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
        base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
        api_key_env="DEEPSEEK_API_KEY",
        temperature=0.0,
        max_tokens=120,
    )


def local_config() -> ModelConfig:
    """本地 llama.cpp server（OpenAI 兼容），零 API 成本后端。

    Windows 开发入口 launch/dev/start-local-llm.bat（24k 上下文 + FA + q8_0 KV）
    """
    return ModelConfig(
        name=os.environ.get("LOCAL_MODEL", "qwen3-4b-instruct-2507"),
        base_url=os.environ.get("LOCAL_BASE_URL", "http://127.0.0.1:8321/v1"),
        api_key_env="LOCAL_API_KEY",  # 本地无鉴权服务可留空
        temperature=0.0,
        max_tokens=200,
    )


CODING_BASE_URL = "https://open.bigmodel.cn/api/coding/paas/v4"


def zhipu_config() -> ModelConfig:
    """智谱 GLM Coding Plan：flash = 写入抽取/查询分析/默认生成/判分主力。"""
    return ModelConfig(
        name=os.environ.get("ZHIPU_MODEL", "glm-5.3-flash"),
        base_url=os.environ.get("ZHIPU_BASE_URL", CODING_BASE_URL),
        api_key_env="ZAI_CODING_KEY",
        temperature=0.0,
        max_tokens=400,
    )


def coding_plan_config() -> ModelConfig:
    """Fail closed when a benchmark specifically requests the Coding Plan."""
    cfg = zhipu_config()
    if cfg.base_url.rstrip("/") != CODING_BASE_URL or cfg.api_key_env != "ZAI_CODING_KEY":
        raise ValueError("Coding Plan 评测只允许使用编程套餐专用端点和 ZAI_CODING_KEY")
    if cfg.name != "glm-5.3-flash":
        raise ValueError("本次评测要求 ZHIPU_MODEL 为 glm-5.3-flash")
    key = (cfg.api_key() or "").strip()
    if not key:
        raise ValueError("请设置 ZAI_CODING_KEY")
    if key == os.environ.get("ZHIPU_EMBED_KEY", "").strip():
        raise ValueError("生成和嵌入密钥相同，已停止本次评测")
    return cfg


def zhipu_flagship_config() -> ModelConfig:
    """智谱旗舰：难题路由（temporal/multi_session/knowledge_update）。"""
    return ModelConfig(
        name=os.environ.get("ZHIPU_FLAGSHIP_MODEL", "glm-5.3"),
        base_url=os.environ.get("ZHIPU_BASE_URL", CODING_BASE_URL),
        api_key_env="ZAI_CODING_KEY",
        temperature=0.0,
        max_tokens=3000,
    )


def make_reasoner_cfg(base: ModelConfig) -> ModelConfig:
    """从基础配置派生推理档（DeepSeek 口径：deepseek-reasoner）。"""
    import dataclasses
    name = os.environ.get("DEEPSEEK_REASONER_MODEL", "deepseek-reasoner")
    return dataclasses.replace(base, name=name, max_tokens=3000)


def backend_factory(name: str):
    """按名称取配置工厂（run_eval 的 --backend 参数映射）。"""
    factories = {"deepseek": deepseek_config, "local": local_config, "zhipu": zhipu_config}
    if name not in factories:
        raise ValueError(f"未知后端: {name}")
    return factories[name]
