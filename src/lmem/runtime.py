"""Product runtime assembly shared by CLI, MCP and desktop adapters.

The adapters own transport and presentation. Memory operations always run in
InteractiveMemory; this module only resolves startup settings and constructs it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping


def resolve_store_path(store_path=None, *, env=None, default=None) -> str:
    """Explicit path > LMEM_STORE > shared default, independent of entrypoint."""
    values = os.environ if env is None else env
    value = store_path or values.get("LMEM_STORE") or default
    if not value:
        from lmem.listener.paths import default_store_path
        value = default_store_path(env=values)
    if str(value) == ":memory:":
        return ":memory:"
    return str(Path(value).expanduser().resolve())


def create_memory(*, llm=None, embed=None, store_path=None, **kwargs):
    """The single product-kernel factory; imports stay lazy for CLI help/MCP."""
    from systems.interactive import InteractiveMemory
    return InteractiveMemory(llm=llm, embed=embed,
                             store_path=resolve_store_path(store_path), **kwargs)


@dataclass(frozen=True)
class RuntimeConfig:
    protocol: str = "mock"
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    embed_tier: str = "small"
    embed_url: str | None = None
    store_path: str | None = None

    @classmethod
    def from_env(cls, overrides: Mapping | None = None, *, env=None):
        values = os.environ if env is None else env
        overrides = overrides or {}
        names = {
            "protocol": "LMEM_LLM", "model": "LMEM_LLM_MODEL",
            "base_url": "LMEM_LLM_URL", "api_key": "LMEM_API_KEY",
            "embed_tier": "LMEM_EMBED", "embed_url": "LMEM_EMBED_URL",
            "store_path": "LMEM_STORE",
        }
        result = {}
        for key, env_name in names.items():
            value = overrides.get(key)
            if value is None:
                value = values.get(env_name)
            if value is not None and value != "":
                result[key] = value
        result["store_path"] = resolve_store_path(result.get("store_path"), env=values)
        return cls(**result)

    def create_memory(self, *, embed_tier: str | None = None):
        from systems.interactive import EmbedChoice, LLMChoice
        return create_memory(
            llm=LLMChoice(protocol=self.protocol, model=self.model,
                          base_url=self.base_url, api_key=self.api_key),
            embed=EmbedChoice(tier=embed_tier or self.embed_tier, url=self.embed_url),
            store_path=self.store_path,
        )
