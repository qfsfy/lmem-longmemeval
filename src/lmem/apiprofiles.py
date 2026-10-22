# -*- coding: utf-8 -*-
"""API 连接配置档（profiles）—— 桌面版「连接」页的数据层。

一个配置档 = 协议 + Base URL + 模型 + 密钥（明文或 ENV:变量名）。
- 预设（PRESETS）只是表单填充模板，用户保存后才落盘；
- 用户配置档持久化在 runs/api_profiles.json；
- LLMChoice.resolve_key() 原生支持 ENV:VARNAME 形式，密钥不必写明文。

与 InteractiveMemory 的对接：profile.to_llm_choice()。
与 agent 一键接入的对接：profile.to_env() → 写进 MCP 服务器环境变量。
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

_STATE = Path(__file__).resolve().parents[2] / "runs" / "api_profiles.json"

PROTOCOLS = {
    "openai": "OpenAI 兼容（智谱 / DeepSeek / vLLM / Ollama …）",
    "anthropic": "Anthropic Messages",
    "mock": "Mock（离线演示，无需 API）",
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
            return "离线演示 · 无需 API"
        parts = [self.model or "默认模型"]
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
    Profile("离线演示（Mock）", protocol="mock",
            note="零 API 完整体验：规则抽取 + 模板生成", preset=True),
    Profile("自动（读 .env / 环境变量）", protocol="openai",
            note="沿用原有回退逻辑：ZAI_CODING_KEY → 智谱编程套餐，否则 DeepSeek",
            preset=True),
    Profile("智谱编程套餐", protocol="openai",
            base_url="https://open.bigmodel.cn/api/coding/paas/v4",
            model="glm-5.3-flash", api_key="ENV:ZAI_CODING_KEY",
            note="GLM 编程模型包月端点", preset=True),
    Profile("DeepSeek", protocol="openai",
            base_url="https://api.deepseek.com/v1", model="deepseek-chat",
            api_key="ENV:DEEPSEEK_API_KEY", note="", preset=True),
    Profile("OpenAI", protocol="openai",
            base_url="https://api.openai.com/v1", model="gpt-4o-mini",
            api_key="ENV:OPENAI_API_KEY", note="", preset=True),
    Profile("Anthropic", protocol="anthropic",
            base_url="https://api.anthropic.com",
            model="claude-sonnet-4-20250514",
            api_key="ENV:ANTHROPIC_API_KEY", note="", preset=True),
    Profile("本地服务（vLLM / llama-server / Ollama）", protocol="openai",
            base_url="http://127.0.0.1:8000/v1", model="",
            api_key="", note="端口与模型名按本机服务修改", preset=True),
]

EMBED_TIERS = [
    ("qwen4b", "GPU Qwen3-Embedding-4B（默认 · 需嵌入服务）"),
    ("qwen8b", "GPU Qwen3-Embedding-8B（最佳分数 · 显存更大）"),
    ("small", "bge-small CPU（无 GPU 降级档）"),
    ("zhipu", "智谱 embedding-3 API（需 ZHIPU_EMBED_KEY）"),
    ("auto", "自动探测（依次尝试 GPU → CPU）"),
    ("none", "纯词法 BM25（零模型）"),
]


# ---------------------------------------------------------------- 持久化
def load_state() -> dict:
    try:
        data = json.loads(_STATE.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("profiles"), list):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return {"profiles": [], "active": None, "embed": "qwen4b"}


def save_state(profiles: list[Profile], active: str | None,
               embed: str = "qwen4b") -> None:
    _STATE.parent.mkdir(parents=True, exist_ok=True)
    _STATE.write_text(json.dumps({
        "profiles": [asdict(p) for p in profiles],
        "active": active, "embed": embed,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def load_profiles() -> tuple[list[Profile], str | None, str]:
    st = load_state()
    fields = Profile.__dataclass_fields__
    profiles = [Profile(**{k: v for k, v in p.items() if k in fields})
                for p in st["profiles"]
                if isinstance(p, dict) and p.get("name")]
    return profiles, st.get("active"), st.get("embed") or "qwen4b"


def default_profile() -> Profile:
    """首次运行：环境变量里有智谱/DeepSeek 密钥 → 自动档；否则 Mock。"""
    if (os.environ.get("ZAI_CODING_KEY") or os.environ.get("DEEPSEEK_API_KEY")):
        return Profile("自动（读 .env / 环境变量）", protocol="openai")
    return Profile("离线演示（Mock）", protocol="mock")
