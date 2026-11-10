# -*- coding: utf-8 -*-
"""API 连接配置档（profiles）—— 桌面版「连接」页的数据层。

一个配置档 = 协议 + Base URL + 模型 + 密钥（明文或 ENV:变量名）。
- 预设（PRESETS）只是表单填充模板，用户保存后才落盘；
- 用户配置档与运行策略共同持久化在共享 lmem.json（由 LMEM_CONFIG 指定）；
- 旧 api_profiles.json 只在首次加载共享配置时迁移，读取不会覆盖旧文件；
- LLMChoice.resolve_key() 原生支持 ENV:VARNAME 形式，密钥不必写明文。

与 InteractiveMemory 的对接：profile.to_llm_choice()。
与 agent 一键接入的对接：profile.to_env() → 写进 MCP 服务器环境变量。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from lmem.listener.paths import data_root

_STATE: Path | None = None  # Optional explicit override used by isolated integrations.


def _state_path() -> Path:
    return _STATE if _STATE is not None else data_root() / "api_profiles.json"

PROTOCOLS = {
    "openai": "OpenAI 兼容（智谱 / DeepSeek / vLLM / Ollama …）",
    "anthropic": "Anthropic Messages",
    "mock": "离线规则（无需 API）",
}


@dataclass
class Profile:
    name: str
    protocol: str = "openai"          # openai | anthropic | mock
    base_url: str = ""
    model: str = ""
    api_key: str = ""                 # 明文或 ENV:VARNAME（推荐）
    note: str = ""
    preset: bool = field(default=False)

    # ------------------------------------------------------------ 转换
    def to_llm_choice(self):
        from systems.interactive import LLMChoice
        if self.protocol == "mock":
            return LLMChoice(protocol="mock")
        return LLMChoice(protocol=self.protocol,
                         model=self.model or None,
                         base_url=self.base_url or None,
                         api_key=self.api_key or None)

    def to_env(self) -> dict[str, str]:
        """写进 agent MCP 配置的环境变量块。"""
        env = {"LMEM_LLM": self.protocol}
        if self.protocol == "mock":
            return env
        if self.base_url:
            env["LMEM_LLM_URL"] = self.base_url
        if self.model:
            env["LMEM_LLM_MODEL"] = self.model
        if self.api_key:
            env["LMEM_API_KEY"] = self.api_key   # ENV:VAR 原样传递
        return env

    def describe(self) -> str:
        if self.protocol == "mock":
            return "离线规则抽取 + 词法检索 · 无需 API"
        parts = [self.model or "尚未选择模型"]
        if self.base_url:
            parts.append(self.base_url)
        return " / ".join(parts)

    def key_source(self) -> str:
        if not self.api_key:
            return "无密钥"
        if self.api_key.startswith("ENV:"):
            return f"环境变量 {self.api_key[4:]}"
        return "内置明文"


# ---------------------------------------------------------------- 预设模板
PRESETS: list[Profile] = [
    Profile("离线规则", protocol="mock",
            note="无需密钥、模型或 GPU；保存记忆并返回检索证据", preset=True),
    Profile("通用 OpenAI 兼容 API", protocol="openai",
            note="适用于云服务、中转与自托管服务；填写地址和密钥后查询模型", preset=True),
    Profile("OpenAI", protocol="openai",
            base_url="https://api.openai.com/v1",
            note="填写自己的密钥，再查询账号可用模型", preset=True),
    Profile("Anthropic", protocol="anthropic",
            base_url="https://api.anthropic.com",
            note="Anthropic Messages 协议；支持查询模型", preset=True),
    Profile("Ollama", protocol="openai",
            base_url="http://localhost:11434/v1",
            note="填写已运行的服务地址；支持远程主机", preset=True),
    Profile("自托管 OpenAI 兼容服务", protocol="openai",
            note="适用于 vLLM、llama.cpp、LM Studio 等；填写服务地址后查询", preset=True),
]

EMBED_TIERS = [
    ("none", "词法检索 BM25（默认，无需模型）"),
    ("openai", "通用嵌入 API（OpenAI 兼容）"),
]

EMBED_PRESETS = [
    {"name": "通用嵌入 API", "tier": "openai", "base_url": "", "model": ""},
    {"name": "OpenAI 嵌入", "tier": "openai", "base_url": "https://api.openai.com/v1", "model": ""},
    {"name": "Ollama 嵌入", "tier": "openai", "base_url": "http://localhost:11434/v1", "model": ""},
]


# ---------------------------------------------------------------- 持久化
def load_state() -> dict:
    if _STATE is None:
        from lmem.settings import load_document
        loaded = load_document()
        document = loaded.document
        embedding = document["embedding"]
        return {"profiles": document["profiles"], "active": document["active_profile"],
                "embed": embedding["tier"],
                "embedding": {key: embedding[key] for key in ("base_url", "model", "api_key")}}
    default = {"profiles": [], "active": None, "embed": "none", "embedding": {}}
    try:
        data = json.loads(_state_path().read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return default
    except (ValueError, OSError, UnicodeError) as exc:
        import logging
        logging.getLogger(__name__).warning(
            "无法读取连接配置 %s（%s）；使用离线默认值，原文件保持不变",
            _state_path(), type(exc).__name__)
        return default
    if not isinstance(data, dict):
        return default
    profiles, names = [], set()
    rows = data.get("profiles")
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        name = row.get("name")
        if not isinstance(name, str) or not name.strip() or name.strip() in names:
            continue
        name = name.strip()
        clean = {key: value.strip() if isinstance(value, str) else ""
                 for key, value in ((key, row.get(key)) for key in
                                    ("base_url", "model", "api_key", "note"))}
        protocol = row.get("protocol", "openai")
        protocol = protocol.strip().lower() if isinstance(protocol, str) else ""
        if protocol not in PROTOCOLS:
            protocol = "mock"
            clean["note"] = "原连接协议不可用，已使用离线规则；请重新选择连接模板"
        profiles.append({"name": name, "protocol": protocol,
                         "preset": row.get("preset") is True, **clean})
        names.add(name)
    active = data.get("active")
    active = active.strip() if isinstance(active, str) else None
    if active not in names:
        active = profiles[0]["name"] if profiles else None
    # Existing explicit legacy tiers remain readable; they are never offered as
    # new templates or selected by inspecting local models.
    embed = data.get("embed")
    allowed_tiers = {"none", "openai", "small", "qwen4b", "qwen8b", "zhipu",
                     "onnx", "onnx_sub", "auto", "fastembed"}
    embed = embed.strip() if isinstance(embed, str) else "none"
    if embed not in allowed_tiers:
        embed = "none"
    embedding = data.get("embedding")
    embedding = {key: value.strip() for key, value in embedding.items()
                 if key in {"base_url", "model", "api_key"} and isinstance(value, str)} \
        if isinstance(embedding, dict) else {}
    return {"profiles": profiles, "active": active, "embed": embed,
            "embedding": embedding}


def save_state(profiles: list[Profile], active: str | None,
               embed: str = "none", embedding: dict | None = None) -> None:
    if _STATE is None:
        from lmem.settings import update_document

        def update(document):
            document["profiles"] = [asdict(profile) for profile in profiles]
            document["active_profile"] = active
            document["embedding"] = {"tier": embed, **dict(embedding or {})}

        update_document(update)
        return
    from lmem.listener.fileops import atomic_write_json
    atomic_write_json(_state_path(), {
        "profiles": [asdict(p) for p in profiles],
        "active": active, "embed": embed,
        "embedding": dict(embedding or {}),
    }, indent=2)


def load_profiles() -> tuple[list[Profile], str | None, str]:
    st = load_state()
    profiles = [Profile(**p) for p in st["profiles"]]
    if not profiles:
        profiles = [default_profile()]
    return profiles, st.get("active") or profiles[0].name, st["embed"]


def default_profile() -> Profile:
    """首次运行始终可离线使用；模板与默认连接不扫描机器配置。"""
    return Profile("离线规则", protocol="mock")


def load_embedding() -> dict:
    data = load_state().get("embedding")
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items()
            if k in {"base_url", "model", "api_key"} and isinstance(v, str)}
