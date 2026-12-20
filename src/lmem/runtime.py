"""Product runtime assembly shared by CLI, MCP and desktop adapters.

The adapters own transport and presentation. Memory operations always run in
InteractiveMemory; this module only resolves startup settings and constructs it.
"""

from __future__ import annotations

import os
import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Mapping

from lmem.verification import DEFAULT_VERIFICATION_STRATEGY, VerificationStrategy
from lmem.resilience import ResilienceConfig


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


def connection_env(config, *, snapshot: bool = False) -> dict[str, str]:
    """Connect another process to the shared document or an explicit override snapshot.

    Overrides must be represented by JSON too: legacy LMEM_* values cannot
    override a file in the receiving process. Named snapshots leave the user's
    shared document intact and preserve fallback/listener/resilience settings.
    """
    from dataclasses import asdict
    from lmem import settings
    loaded = settings.load_document(path=config.config_path)
    if not snapshot:
        if not loaded.file_exists and loaded.valid:
            settings.save_document(loaded.document, path=loaded.path,
                                   expected_revision=loaded.revision)
        return {"LMEM_CONFIG": str(loaded.path), "LMEM_SPACE": config.space}
    document = loaded.document
    document["profiles"] = [{"name": "connection", "protocol": config.protocol,
                              "base_url": config.base_url or "", "model": config.model or "",
                              "api_key": config.api_key or "", "extra_body": config.extra_body}]
    document["active_profile"] = "connection"
    document["embedding"] = {"tier": config.embed_tier, "base_url": config.embed_url or "",
                             "model": config.embed_model or "", "api_key": config.embed_api_key or ""}
    document["fallback"] = asdict(config.fallback)
    document["resilience"] = asdict(config.resilience)
    document["memory"] = asdict(config.memory)
    document["storage"]["path"] = config.store_path or str(
        settings.resolve_storage_path(document, loaded.path))
    document["storage"]["space"] = config.space
    document = settings.validate_document(document)
    signature = hashlib.sha256(json.dumps(document, sort_keys=True).encode("utf-8")).hexdigest()[:20]
    path = loaded.path.parent / "connections" / f"{signature}.json"
    existing = settings.load_document(path=path)
    settings.save_document(document, path=path, expected_revision=existing.revision)
    return {"LMEM_CONFIG": str(path), "LMEM_SPACE": config.space}


@dataclass(frozen=True)
class FallbackConfig:
    enabled: bool = False
    protocol: str = "openai"
    base_url: str = ""
    model: str = ""
    api_key: str = field(default="", repr=False)
    extra_body: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_env(cls, env=None):
        values = os.environ if env is None else env
        url = values.get("LMEM_FALLBACK_URL", "")
        model = values.get("LMEM_FALLBACK_MODEL", "")
        protocol = values.get("LMEM_FALLBACK_PROTOCOL", "openai")
        return cls(protocol == "mock" or bool(url and model), protocol,
                   url, model, values.get("LMEM_FALLBACK_API_KEY", ""))


@dataclass(frozen=True)
class DecaySettings:
    enabled: bool = False
    temperature_days: float = 180.0
    retention_floor: float = 0.05
    utility_alpha: float = 0.2


@dataclass(frozen=True)
class MemoryConfig:
    verify: bool | None = None
    derived_only: bool = False
    evidence_tokens: int = 6000
    capacity: int | None = 400
    supersede_on_conflict: bool = True
    touch_on_answer: bool = True
    decay: DecaySettings = field(default_factory=DecaySettings)
    source_excerpts: bool = False
    verification_strategy: VerificationStrategy = DEFAULT_VERIFICATION_STRATEGY
    excerpt_ranking: str = "passage"
    excerpt_limit: int = 6
    typed_memory: bool = False
    answer_max_tokens: int = 8192
    answer_timeout_s: float | None = None
    adaptive_retrieval: bool = False
    source_retention_minutes: int | None = 30
    source_recall: bool = True
    repair_replies: bool = False

    @classmethod
    def from_document(cls, document):
        return cls(**{**document, "decay": DecaySettings(**document.get("decay", {}))})


@dataclass(frozen=True)
class RuntimeConfig:
    protocol: str = "mock"
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    embed_tier: str = "none"
    embed_url: str | None = None
    embed_model: str | None = None
    embed_api_key: str | None = field(default=None, repr=False)
    store_path: str | None = None
    space: str = "default"
    fallback: FallbackConfig = field(default_factory=FallbackConfig)
    resilience: ResilienceConfig = field(default_factory=ResilienceConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    config_path: str | None = field(default=None, compare=False)
    source: str = field(default="default", compare=False)
    diagnostics: tuple[str, ...] = field(default=(), compare=False)
    overrides_applied: bool = field(default=False, compare=False)
    store_overridden: bool = field(default=False, compare=False)
    extra_body: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        from lmem.spaces import validate_space
        validate_space(self.space)

    @property
    def effective_store_path(self) -> str:
        from lmem.spaces import resolve_space_store
        return resolve_space_store(resolve_store_path(self.store_path), self.space)

    def listen_root(self, env=None):
        from lmem.listener.paths import resolve_listen_root
        return resolve_listen_root(store_path=self.effective_store_path, space=self.space, env=env)

    @classmethod
    def from_env(cls, overrides: Mapping | None = None, *, env=None):
        values = os.environ if env is None else env
        overrides = overrides or {}
        names = {
            "protocol": "LMEM_LLM", "model": "LMEM_LLM_MODEL",
            "base_url": "LMEM_LLM_URL", "api_key": "LMEM_API_KEY",
            "embed_tier": "LMEM_EMBED", "embed_url": "LMEM_EMBED_URL",
            "embed_model": "LMEM_EMBED_MODEL", "embed_api_key": "LMEM_EMBED_API_KEY",
            "store_path": "LMEM_STORE", "space": "LMEM_SPACE",
        }
        result = {}
        for key, env_name in names.items():
            value = overrides.get(key)
            if value is None:
                value = values.get(env_name)
            if value is not None and value != "":
                result[key] = value
        result["store_path"] = resolve_store_path(result.get("store_path"), env=values)
        result["store_overridden"] = overrides.get("store_path") is not None
        result["fallback"] = FallbackConfig.from_env(values)
        result["resilience"] = ResilienceConfig.from_env(values)
        from lmem.memory.strength import load_decay_config
        result["memory"] = MemoryConfig(decay=DecaySettings(**asdict(load_decay_config(env=values))))
        return cls(**result)

    @classmethod
    def from_document(cls, document, *, config_path=None, overrides=None, env=None):
        """Build a runtime snapshot; file-relative paths never depend on cwd."""
        from lmem.settings import validate_document, resolve_storage_path
        document = validate_document(document)
        active = document.get("active_profile", "")
        profile = next((p for p in document["profiles"] if p["name"] == active), {})
        embedding = document["embedding"]
        result = dict(protocol=profile.get("protocol", "mock"), extra_body=profile.get("extra_body", {}),
                      model=profile.get("model") or None, base_url=profile.get("base_url") or None,
                      api_key=profile.get("api_key") or None, embed_tier=embedding["tier"],
                      embed_url=embedding.get("base_url") or None, embed_model=embedding.get("model") or None,
                      embed_api_key=embedding.get("api_key") or None,
                      fallback=FallbackConfig(**document["fallback"]),
                      resilience=ResilienceConfig(**document["resilience"]),
                      memory=MemoryConfig.from_document(document.get("memory", {})),
                      space=document["storage"]["space"],
                      config_path=str(config_path) if config_path else None, source="file",
                      overrides_applied=any(value is not None for value in (overrides or {}).values()),
                      store_overridden=(overrides or {}).get("store_path") is not None)
        values = os.environ if env is None else env
        # Space is a process binding, explicitly propagated to connected clients.
        # Unlike legacy model variables, this pin also applies to a valid JSON.
        if values.get("LMEM_SPACE") is not None:
            result["space"] = values["LMEM_SPACE"]
        stored = document["storage"]["path"]
        result["store_path"] = (":memory:" if stored == ":memory:" else
                                str(resolve_storage_path(document, path=config_path, env=env)))
        overrides = overrides or {}
        # Credentials and provider options belong to the selected connection.
        # A one-off CLI endpoint switch must not send a saved secret to another service.
        for protocol_key, url_key, secret_key in (
                ("protocol", "base_url", "api_key"), ("embed_tier", "embed_url", "embed_api_key")):
            protocol = overrides.get(protocol_key) or result[protocol_key]
            changed = protocol != result[protocol_key]
            if not changed and overrides.get(url_key) is not None and overrides[url_key] != result[url_key]:
                from lmem.network import normalize_base_url
                try:
                    changed = (normalize_base_url(protocol, overrides[url_key])
                               != normalize_base_url(protocol, result[url_key]))
                except ValueError:
                    changed = True
            if changed:
                result[secret_key] = None
                if protocol_key == "protocol":
                    result["extra_body"] = {}
        for name, value in overrides.items():
            if value is not None:
                result[name] = (resolve_store_path(value, env={})
                                if name == "store_path" else value)
        return cls(**result)

    @classmethod
    def load(cls, overrides: Mapping | None = None, *, config_path=None, env=None):
        from lmem.settings import load_document
        values = os.environ if env is None else env
        loaded = load_document(path=config_path, env=values)
        config = cls.from_document(loaded.document, config_path=loaded.path,
                                   overrides=overrides, env=values)
        return replace(config, config_path=str(loaded.path), source=loaded.source,
                       diagnostics=tuple(loaded.diagnostics))

    def create_memory(self, *, embed_tier: str | None = None):
        from systems.interactive import EmbedChoice, LLMChoice
        from lmem.memory.strength import DecayConfig
        memory = create_memory(
            llm=LLMChoice(protocol=self.protocol, model=self.model,
                          base_url=self.base_url, api_key=self.api_key, extra_body=self.extra_body),
            embed=EmbedChoice(tier=embed_tier or self.embed_tier, url=self.embed_url,
                              model=self.embed_model, api_key=self.embed_api_key),
            store_path=self.store_path,
            space=self.space,
            fallback=self.fallback,
            resilience=self.resilience,
            verify=self.memory.verify, verification_strategy=self.memory.verification_strategy,
            derived_only=self.memory.derived_only,
            source_retention_minutes=self.memory.source_retention_minutes,
            source_recall=self.memory.source_recall,
            repair_replies=self.memory.repair_replies,
            source_excerpts=self.memory.source_excerpts,
            excerpt_ranking=self.memory.excerpt_ranking, excerpt_limit=self.memory.excerpt_limit,
            typed_memory=self.memory.typed_memory,
            adaptive_retrieval=self.memory.adaptive_retrieval,
            evidence_tokens=self.memory.evidence_tokens,
            answer_max_tokens=self.memory.answer_max_tokens,
            answer_timeout_s=self.memory.answer_timeout_s,
            capacity=self.memory.capacity,
            supersede_on_conflict=self.memory.supersede_on_conflict,
            touch_on_answer=self.memory.touch_on_answer,
            decay_cfg=DecayConfig(**asdict(self.memory.decay)),
        )
        memory.runtime_config = self
        return memory
