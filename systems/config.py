"""后端配置工厂与环境加载（全部版本共用的中立模块）。

任何模块需要 ModelConfig 都从这里取，禁止再从版本文件（v1_lexical 等）导入配置。
"""

from __future__ import annotations

import os
import logging
import re
from pathlib import Path

from lmem.config import ModelConfig


def load_env(env_path: str | Path = ".env") -> None:
    """把 .env 的键值写入环境变量（已存在的环境变量优先，不覆盖）。"""
    p = Path(env_path)
    try:
        contents = p.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return
    except (OSError, UnicodeError) as exc:
        logging.getLogger(__name__).warning(
            "忽略不可读取的环境配置 %s（%s）；继续使用现有配置或离线默认值",
            p, type(exc).__name__)
        return
    for number, line in enumerate(contents.splitlines(), 1):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip()
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) or "\0" in v:
                logging.getLogger(__name__).warning(
                    "忽略环境配置 %s 第 %s 行：格式无效", p, number)
                continue
            os.environ.setdefault(k, v)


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

    启动：scripts/start_local_server.bat（24k 上下文 + FA + q8_0 KV）
    """
    return ModelConfig(
        name=os.environ.get("LOCAL_MODEL", "qwen3-4b-instruct-2507"),
        base_url=os.environ.get("LOCAL_BASE_URL", "http://127.0.0.1:8321/v1"),
        api_key_env="LOCAL_API_KEY",  # 未设置时客户端回退 "EMPTY"
        temperature=0.0,
        max_tokens=200,
    )


def zhipu_config() -> ModelConfig:
    """智谱 GLM Coding Plan：flash = 写入抽取/查询分析/默认生成/判分主力。"""
    return ModelConfig(
        name=os.environ.get("ZHIPU_MODEL", "glm-5.3-flash"),
        base_url=os.environ.get("ZHIPU_BASE_URL",
                                "https://open.bigmodel.cn/api/coding/paas/v4"),
        api_key_env="ZAI_CODING_KEY",
        temperature=0.0,
        max_tokens=400,
    )


def zhipu_flagship_config() -> ModelConfig:
    """智谱旗舰：难题路由（temporal/multi_session/knowledge_update）。"""
    return ModelConfig(
        name=os.environ.get("ZHIPU_FLAGSHIP_MODEL", "glm-5.3"),
        base_url=os.environ.get("ZHIPU_BASE_URL",
                                "https://open.bigmodel.cn/api/coding/paas/v4"),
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
