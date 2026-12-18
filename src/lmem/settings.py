"""Shared, versioned JSON settings for desktop, CLI and background consumers.

Reads are non-destructive. Writes validate a complete document and use one
cross-process lock plus atomic replacement; callers can require a revision.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Callable, Literal

from pydantic import BaseModel, JsonValue, ConfigDict, Field, ValidationError, field_validator, model_validator

from lmem.protocols import API_EMBED_TIERS, EMBED_TIERS, LLM_PROTOCOLS, EmbeddingTier, LLMProtocol
from lmem.verification import DEFAULT_VERIFICATION_STRATEGY, VerificationStrategy
from lmem.listener.fileops import LockTimeout, atomic_write_json, file_lock
from lmem.listener.paths import data_root
from lmem.network import normalize_base_url
from lmem.resilience import ResilienceDocument, resilience_from_environment

CONFIG_VERSION = 1
REDACTED = "<redacted:keep-existing>"
MAX_DOCUMENT_BYTES = 2 * 1024 * 1024
_SOURCE_NAMES = ("claude-code", "claude-desktop", "codex", "cursor", "opencode",
                 "trae", "zcode", "custom")


class ConfigError(ValueError):
    """A safe-to-display configuration failure, never containing secret values."""


class ConfigValidationError(ConfigError):
    def __init__(self, diagnostics: str | list[str] | tuple[str, ...]):
        self.diagnostics = ((diagnostics,) if isinstance(diagnostics, str)
                            else tuple(diagnostics))
        super().__init__("; ".join(self.diagnostics))


class ConfigConflictError(ConfigError):
    """The configuration changed after the caller last read it."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False,
                              str_strip_whitespace=True)


class _Connection(_StrictModel):
    base_url: str = ""
    model: str = ""
    api_key: str = ""

    @field_validator("base_url", mode="before")
    @classmethod
    def valid_url_characters(cls, value):
        if isinstance(value, str) and any(c.isspace() for c in value):
            raise ValueError("Base URL cannot contain whitespace")
        return value

    @field_validator("api_key")
    @classmethod
    def valid_key(cls, value: str) -> str:
        if value.startswith("ENV:") and not re.fullmatch(r"ENV:[A-Za-z_][A-Za-z0-9_]*", value):
            raise ValueError("ENV reference must name one environment variable")
        if any(ord(char) < 32 for char in value):
            raise ValueError("API key must not contain control characters")
        return value

    @model_validator(mode="after")
    def valid_endpoint(self):
        if self.base_url:
            tier = getattr(self, "tier", None)
            protocol = getattr(self, "protocol", tier if tier in API_EMBED_TIERS else "openai")
            self.base_url = normalize_base_url(protocol, self.base_url)
        return self


class _ModelConnection(_Connection):
    extra_body: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("extra_body")
    @classmethod
    def no_credentials_in_request_options(cls, value):
        # These values are visible in the settings editor and exported JSON.
        pending = [value]
        while pending:
            item = pending.pop()
            if isinstance(item, dict):
                if any(key.lower().replace("_", "-") in {
                    "authorization", "api-key", "x-api-key", "x-goog-api-key", "access-token",
                } for key in item):
                    raise ValueError("Use the api_key connection field for credentials")
                pending.extend(item.values())
            elif isinstance(item, list):
                pending.extend(item)
        return value


class ProfileDocument(_ModelConnection):
    name: Annotated[str, Field(min_length=1, max_length=128)]
    protocol: LLMProtocol = "openai"
    note: str = ""
    preset: bool = False


class EmbeddingDocument(_Connection):
    tier: EmbeddingTier = "none"


class FallbackDocument(_ModelConnection):
    enabled: bool = False
    protocol: LLMProtocol = "openai"


class StorageDocument(_StrictModel):
    path: Annotated[str, Field(min_length=1)] = "interactive.sqlite3"
    space: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$", max_length=64)] = "default"

    @field_validator("space", mode="before")
    @classmethod
    def valid_space(cls, value):
        from lmem.spaces import validate_space
        return validate_space(value)

    @field_validator("path")
    @classmethod
    def valid_path(cls, value: str) -> str:
        if any(ord(char) < 32 for char in value):
            raise ValueError("storage path must not contain control characters")
        return value


class DecayDocument(_StrictModel):
    enabled: bool = False
    temperature_days: Annotated[float, Field(gt=0)] = 180.0
    retention_floor: Annotated[float, Field(ge=0, le=1)] = 0.05
    utility_alpha: Annotated[float, Field(ge=0, le=1)] = 0.2


class MemoryDocument(_StrictModel):
    model_config = ConfigDict(json_schema_extra={
        "if": {"properties": {"excerpt_limit": {"minimum": 15}}, "required": ["excerpt_limit"]},
        "then": {"properties": {"excerpt_ranking": {"const": "dialogue_fused"}},
                 "required": ["excerpt_ranking"]},
    })
    verify: bool | None = None
    verification_strategy: VerificationStrategy = DEFAULT_VERIFICATION_STRATEGY
    evidence_tokens: Annotated[int, Field(ge=64, le=1000000)] = 6000
    answer_max_tokens: Annotated[int, Field(ge=64, le=65536)] = 8192
    answer_timeout_s: Annotated[float, Field(gt=0, le=600)] | None = None
    derived_only: bool = False
    source_retention_minutes: Annotated[int, Field(ge=0, le=10080)] | None = 30
    source_recall: bool = True
    repair_replies: bool = False
    source_excerpts: bool = False
    excerpt_ranking: Literal["passage", "dialogue", "dialogue_fused"] = "passage"
    excerpt_limit: Annotated[int, Field(strict=True, ge=1, le=16)] = 6
    typed_memory: bool = False
    adaptive_retrieval: bool = False
    capacity: Annotated[int, Field(ge=1)] | None = 400
    supersede_on_conflict: bool = True
    touch_on_answer: bool = True
    decay: DecayDocument = Field(default_factory=DecayDocument)

    @model_validator(mode="after")
    def check_excerpt_storage(self):
        if self.excerpt_limit > 14 and self.excerpt_ranking != "dialogue_fused":
            raise ValueError("excerpt_limit above 14 requires dialogue_fused ranking")
        if self.source_excerpts and self.derived_only:
            raise ValueError("source_excerpts requires archive storage (derived_only=false)")
        return self


class ListenerDocument(_StrictModel):
    version: Literal[2] = 2
    enabled: bool = False
    require_consumer_alive: bool = True
    sources: dict[Literal["claude-code", "claude-desktop", "codex", "cursor", "opencode",
                          "trae", "zcode", "custom"], bool] = Field(
        default_factory=lambda: {name: False for name in _SOURCE_NAMES})
    rounds_per_store: Annotated[int, Field(ge=1, le=50)] = 5
    session_idle_minutes: Annotated[int, Field(ge=10, le=1440)] = 120
    poll_interval_s: Annotated[float, Field(ge=1, le=60)] = 3.0
    backfill_interval_s: Annotated[float, Field(ge=5, le=600)] = 30.0
    max_turn_chars: Annotated[int, Field(ge=200, le=200000)] = 4000
    max_session_bytes: Annotated[int, Field(ge=65536)] = 5 * 1024 * 1024
    max_inbox_bytes: Annotated[int, Field(ge=262144)] = 200 * 1024 * 1024

    @field_validator("version", mode="before")
    @classmethod
    def strict_version(cls, value):
        if type(value) is not int:
            raise ValueError("listener version must be an integer")
        return value

    @field_validator("sources")
    @classmethod
    def complete_sources(cls, value):
        return {name: value.get(name, False) for name in _SOURCE_NAMES}


class SettingsDocument(_StrictModel):
    version: Literal[1] = 1
    profiles: list[ProfileDocument] = Field(default_factory=lambda: [
        ProfileDocument(name="离线规则", protocol="mock")])
    active_profile: str | None = "离线规则"
    embedding: EmbeddingDocument = Field(default_factory=EmbeddingDocument)
    fallback: FallbackDocument = Field(default_factory=FallbackDocument)
    resilience: ResilienceDocument = Field(default_factory=ResilienceDocument)
    storage: StorageDocument = Field(default_factory=StorageDocument)
    memory: MemoryDocument = Field(default_factory=MemoryDocument)
    listener: ListenerDocument = Field(default_factory=ListenerDocument)

    @field_validator("version", mode="before")
    @classmethod
    def strict_version(cls, value):
        if type(value) is not int:
            raise ValueError("version must be an integer")
        return value

    @model_validator(mode="after")
    def unique_active_profile(self):
        names = [profile.name for profile in self.profiles]
        if len(names) != len(set(names)):
            raise ValueError("profile names must be unique")
        if self.active_profile is not None and self.active_profile not in names:
            raise ValueError("active_profile must reference an existing profile")
        return self


@dataclass(frozen=True)
class ConfigResult:
    document: dict = field(repr=False)
    path: Path
    revision: str
    diagnostics: tuple[str, ...] = ()
    source: str = "file"
    file_exists: bool = True
    valid: bool = True


def default_document() -> dict:
    """Return a fresh offline document, with all recording sources disabled."""
    return SettingsDocument().model_dump(mode="json")


def validate_document(document: dict) -> dict:
    """Validate without resolving secrets; return normalized, complete settings."""
    try:
        return SettingsDocument.model_validate(document).model_dump(mode="json")
    except ValidationError as exc:
        diagnostics = []
        for error in exc.errors(include_url=False, include_input=False):
            location = list(error["loc"])
            if error["type"] == "extra_forbidden" and location:
                location[-1] = "<unknown>"
            # Map-key errors can contain arbitrary input as a location too.
            if "[key]" in location and len(location) >= 2:
                location[-2] = "<unknown>"
            label = ".".join(map(str, location)) or "document"
            diagnostics.append(f"{label}: {error['msg']}")
        raise ConfigValidationError(diagnostics) from None


def schema_document() -> dict:
    """The schema is also shipped as lmem/schemas/config.schema.json."""
    schema = SettingsDocument.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["title"] = "LMem shared configuration"
    schema["description"] = (
        "Shared desktop/CLI settings. Missing fields receive offline defaults. "
        "api_key supports ENV:VARIABLE references. Relative storage.path is "
        "resolved against this document's directory. Profile references, URL "
        "normalization and retry ordering are additionally checked by lmem config validate.")
    return schema


def config_path(path: str | os.PathLike | None = None, env: dict | None = None) -> Path:
    values = os.environ if env is None else env
    selected = str(path).strip() if path is not None else ""
    selected = selected or str(values.get("LMEM_CONFIG", "")).strip()
    return (Path(selected).expanduser().resolve() if selected
            else (data_root(values) / "lmem.json").resolve())


def binding_marker_path(path: str | os.PathLike) -> Path:
    """Lifecycle metadata only; it never contains a second set of settings."""
    target = Path(path).expanduser().resolve()
    return target.with_name(target.name + ".bound.json")


def mark_bound(path: str | os.PathLike) -> None:
    """Remember initialization so deletion cannot resurrect legacy authority.

    Callers that bind a listener hold policy.lock; settings writers hold the
    document lock. Creating the marker is idempotent across both call paths.
    """
    marker = binding_marker_path(path)
    if not marker.exists():
        atomic_write_json(marker, {"version": 1}, indent=2)


def resolve_storage_path(document: dict, path: str | os.PathLike | None = None,
                         env: dict | None = None) -> Path:
    selected = document.get("storage", {}).get("path", "interactive.sqlite3")
    if selected == ":memory:":
        return Path(selected)
    target = Path(selected).expanduser()
    return target.resolve() if target.is_absolute() else (config_path(path, env).parent / target).resolve()


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ConfigValidationError("JSON contains duplicate object keys")
        result[key] = value
    return result


def _invalid_constant(_value):
    raise ConfigValidationError("JSON numbers must be finite")


def parse_document(text: str) -> dict:
    """Parse strict JSON; error diagnostics never echo the provided contents."""
    try:
        data = json.loads(text, object_pairs_hook=_json_object,
                          parse_constant=_invalid_constant)
    except (ValueError, RecursionError) as exc:
        if isinstance(exc, ConfigValidationError):
            raise
        raise ConfigValidationError("Document is not valid JSON") from None
    return validate_document(data)


def _read_raw(path: Path) -> tuple[bytes | None, str, str | None]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None, "missing", None
    except OSError as exc:
        return None, "unreadable", f"Cannot read configuration ({type(exc).__name__})"
    revision = hashlib.sha256(raw).hexdigest()
    if len(raw) > MAX_DOCUMENT_BYTES:
        return None, revision, "Configuration exceeds the 2 MiB size limit"
    return raw, revision, None


def _decode(raw: bytes):
    try:
        return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_json_object,
                          parse_constant=_invalid_constant)
    except (ValueError, UnicodeError, RecursionError):
        raise ConfigValidationError("Configuration is not valid UTF-8 JSON") from None


def _legacy_profiles(raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ConfigValidationError("Legacy profiles must be a JSON object")
    document = default_document()
    profiles, names = [], set()
    for row in raw.get("profiles", []) if isinstance(raw.get("profiles"), list) else []:
        if not isinstance(row, dict):
            continue
        name = row.get("name")
        if not isinstance(name, str) or not name.strip() or name.strip() in names:
            continue
        protocol = row.get("protocol", "openai")
        protocol = protocol.strip().lower() if isinstance(protocol, str) else "mock"
        if protocol not in LLM_PROTOCOLS:
            protocol = "mock"
        profile = {key: value.strip() if isinstance(value, str) else ""
                   for key, value in ((key, row.get(key)) for key in
                                      ("base_url", "model", "api_key", "note"))}
        profile.update(name=name.strip(), protocol=protocol, preset=row.get("preset") is True)
        profiles.append(profile)
        names.add(name.strip())
    if profiles:
        document["profiles"] = profiles
        active = raw.get("active")
        active = active.strip() if isinstance(active, str) else None
        document["active_profile"] = active if active in names else profiles[0]["name"]
    tier = raw.get("embed")
    document["embedding"]["tier"] = tier if isinstance(tier, str) and tier in EMBED_TIERS else "none"
    embedding = raw.get("embedding", {})
    if isinstance(embedding, dict):
        document["embedding"].update({key: value.strip() for key, value in embedding.items()
                                      if key in {"base_url", "model", "api_key"}
                                      and isinstance(value, str)})
    return validate_document(document)


def _migrate_environment(document: dict, values: dict, *, profiles_from_legacy: bool):
    """Import only explicit product variables; never detect providers or models."""
    names = {
        "profile": {"protocol": "LMEM_LLM", "base_url": "LMEM_LLM_URL",
                    "model": "LMEM_LLM_MODEL", "api_key": "LMEM_API_KEY"},
        "embedding": {"tier": "LMEM_EMBED", "base_url": "LMEM_EMBED_URL",
                      "model": "LMEM_EMBED_MODEL", "api_key": "LMEM_EMBED_API_KEY"},
        "fallback": {"protocol": "LMEM_FALLBACK_PROTOCOL", "base_url": "LMEM_FALLBACK_URL",
                     "model": "LMEM_FALLBACK_MODEL", "api_key": "LMEM_FALLBACK_API_KEY"},
        "resilience": {name: "LMEM_" + name.upper() for name in document["resilience"]},
        "storage": {"path": "LMEM_STORE"},
        "decay": {name: "LMEM_DECAY_" + name.upper() for name in document["memory"]["decay"]},
    }
    if profiles_from_legacy:
        names.pop("profile")
        names.pop("embedding")
    selected = {key: value.strip() for key, value in values.items()
                if key in {env_key for mapping in names.values() for env_key in mapping.values()}
                and isinstance(value, str) and value.strip()}
    if not selected:
        return document, [], None
    diagnostics = []
    for section, mapping in names.items():
        updates = {name: selected[env_key] for name, env_key in mapping.items() if env_key in selected}
        if not updates:
            continue
        try:
            if section == "profile":
                profile = ProfileDocument.model_validate({"name": "环境变量连接", "protocol": "mock", **updates})
                document["profiles"] = [profile.model_dump(mode="json")]
                document["active_profile"] = profile.name
            elif section == "embedding":
                document[section] = EmbeddingDocument.model_validate(updates).model_dump(mode="json")
            elif section == "fallback":
                updates["enabled"] = updates.get("protocol") == "mock" or bool(updates.get("base_url") and updates.get("model"))
                document[section] = FallbackDocument.model_validate(updates).model_dump(mode="json")
            elif section == "resilience":
                document[section] = resilience_from_environment(selected).model_dump(mode="json")
            elif section == "decay":
                numeric = {name: float(value) for name, value in updates.items() if name != "enabled"}
                if "enabled" in updates:
                    boolean = updates["enabled"].lower()
                    if boolean not in {"1", "true", "yes", "on", "0", "false", "no", "off"}:
                        raise ValueError("Invalid boolean environment value")
                    numeric["enabled"] = boolean in {"1", "true", "yes", "on"}
                document["memory"]["decay"] = DecayDocument.model_validate(numeric).model_dump(mode="json")
            else:
                storage = StorageDocument.model_validate(updates)
                if storage.path != ":memory:":
                    # Legacy LMEM_STORE was relative to cwd, not the new JSON.
                    storage.path = str(Path(storage.path).expanduser().resolve())
                document[section] = storage.model_dump(mode="json")
        except (ValueError, OSError):
            diagnostics.append(f"Explicit environment settings for {section} are invalid; safe defaults are active")
    diagnostics.append("Explicit LMEM environment settings loaded; save to create shared JSON settings")
    revision = hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()
    return document, diagnostics, revision


def _offline_recovery(raw=None) -> tuple[dict, tuple[str, ...]]:
    """Retain a separately valid local store without enabling remote features."""
    document = default_document()
    # A malformed document must not silently re-enable a capacity limit and
    # prune an existing larger memory store on its next offline ingestion.
    document["memory"]["capacity"] = None
    if isinstance(raw, dict) and isinstance(raw.get("storage"), dict):
        try:
            document["storage"] = StorageDocument.model_validate(raw["storage"]).model_dump(mode="json")
            return document, ("Offline recovery preserves the validated storage path; automatic capacity eviction is disabled",)
        except ValidationError:
            pass
    # The missing identity might belong to any space. Opening the default
    # persistent database would disclose or modify unrelated memories.
    document["storage"]["path"] = ":memory:"
    return document, ("Storage identity is unknown: temporary in-memory recovery only; "
                      "writes are not persistent. Repair storage.path and storage.space "
                      "before resuming normal use; automatic capacity eviction is disabled",)


def load_document(path: str | os.PathLike | None = None, env: dict | None = None,
                  legacy_path: str | os.PathLike | None = None,
                  legacy_listener_path: str | os.PathLike | None = None) -> ConfigResult:
    target = config_path(path, env)
    raw, revision, error = _read_raw(target)
    if error:
        recovered, recovery_diagnostics = _offline_recovery()
        return ConfigResult(recovered, target, revision, (error, *recovery_diagnostics), "invalid", True, False)
    if raw is not None:
        decoded = None
        try:
            decoded = _decode(raw)
            document = validate_document(decoded)
        except ConfigValidationError as exc:
            recovered, recovery_diagnostics = _offline_recovery(decoded)
            return ConfigResult(recovered, target, revision, (*exc.diagnostics, *recovery_diagnostics),
                                "invalid", True, False)
        return ConfigResult(document, target, revision)

    if binding_marker_path(target).exists():
        recovered, recovery_diagnostics = _offline_recovery()
        return ConfigResult(
            recovered, target, "missing-bound",
            ("Previously initialized configuration is missing; explicit recovery is required", *recovery_diagnostics),
            "invalid", False, False)

    # Legacy input is read-only. An explicit later save creates the shared file.
    document = default_document()
    diagnostics, revisions = [], []
    migrated, damaged = False, False
    profiles_from_legacy = False
    profile_damaged = False
    profile_path = Path(legacy_path) if legacy_path is not None else target.parent / "api_profiles.json"
    previous, previous_revision, error = _read_raw(profile_path)
    if previous_revision != "missing":
        revisions.append(previous_revision)
    if error:
        diagnostics.append("Legacy profiles could not be read; offline defaults are active")
        damaged = True
        profile_damaged = True
    elif previous is not None:
        try:
            document = _legacy_profiles(_decode(previous))
            migrated = True
            profiles_from_legacy = True
            diagnostics.append("Legacy api_profiles.json loaded; save to create shared JSON settings")
        except ConfigValidationError:
            diagnostics.append("Legacy profiles are invalid; offline defaults are active")
            damaged = True
            profile_damaged = True
    if not profile_damaged:
        document, environment_diagnostics, environment_revision = _migrate_environment(
            document, os.environ if env is None else env,
            profiles_from_legacy=profiles_from_legacy)
        diagnostics.extend(environment_diagnostics)
        if environment_revision:
            revisions.append(environment_revision)
            migrated = True
    listener_path = (Path(legacy_listener_path) if legacy_listener_path is not None
                     else target.parent / "listener" / "config.json")
    listener_raw, listener_revision, error = _read_raw(listener_path)
    if listener_revision != "missing":
        revisions.append(listener_revision)
    if error:
        diagnostics.append("Legacy listener policy could not be read; recording is disabled")
        damaged = True
    elif listener_raw is not None:
        try:
            listener = _decode(listener_raw)
            if not isinstance(listener, dict) or type(listener.get("version")) is not int or listener["version"] != 2:
                raise ConfigValidationError("Legacy listener policy requires version 2")
            document["listener"] = ListenerDocument.model_validate(listener).model_dump(mode="json")
            migrated = True
            diagnostics.append("Legacy listener policy loaded; save to create shared JSON settings")
        except (ConfigValidationError, ValidationError):
            diagnostics.append("Legacy listener policy is invalid or unsupported; recording is disabled")
            damaged = True
    revision = ("legacy:" + hashlib.sha256("|".join(revisions).encode()).hexdigest()
                if revisions else "missing")
    source = "legacy" if migrated else "invalid" if damaged else "default"
    return ConfigResult(document, target, revision, tuple(diagnostics), source, False, not damaged)


def _contains_redacted(document: dict) -> bool:
    connections = list(document.get("profiles", [])) + [document.get("embedding", {}),
                                                       document.get("fallback", {})]
    return any(row.get("api_key") == REDACTED for row in connections)


def update_document(mutator: Callable[[dict], dict | None], path: str | os.PathLike | None = None,
                    expected_revision: str | None = None, env: dict | None = None,
                    force: bool = False) -> ConfigResult:
    """Mutate the newest document while holding its cross-process lock.

    Mutators may edit their argument in place or return a replacement document.
    force is only for explicitly authorized recovery of an invalid shared file.
    """
    target = config_path(path, env)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(target.with_name(target.name + ".lock"), timeout_s=5.0):
            current = load_document(target, env)
            if expected_revision is not None and expected_revision != current.revision:
                raise ConfigConflictError("Configuration changed; reload before saving")
            if (not current.valid and (current.file_exists or binding_marker_path(target).exists())
                    and not force):
                raise ConfigError("Existing configuration is invalid; explicit recovery is required before replacing it")
            draft = copy.deepcopy(current.document)
            replacement = mutator(draft)
            document = validate_document(draft if replacement is None else replacement)
            if _contains_redacted(document):
                raise ConfigValidationError("Redacted keys must be merged with the original document before saving")
            # The writer and loader must agree on the bound. Validate bytes
            # before backups/markers/replacement so rejected edits are inert.
            # Older releases reject unknown keys. Omit default settings only.
            # A null retention is explicit long-term storage, not a missing value.
            memory = dict(document["memory"])
            for name in ("adaptive_retrieval", "source_retention_minutes", "source_recall", "repair_replies"):
                if memory[name] == MemoryDocument.model_fields[name].default:
                    del memory[name]
            persisted = {**document, "memory": memory}
            serialized = json.dumps(persisted, ensure_ascii=False, indent=2)
            try:
                size = len(serialized.replace("\n", os.linesep).encode("utf-8"))
            except UnicodeEncodeError:
                raise ConfigValidationError("Configuration contains invalid Unicode") from None
            if size > MAX_DOCUMENT_BYTES:
                raise ConfigValidationError("Configuration exceeds the 2 MiB size limit")
            diagnostics = ()
            if current.file_exists and not current.valid:
                # Recovery must preserve the exact old bytes before replacement.
                backup = target.with_name(f"{target.name}.invalid-{time.time_ns()}.bak")
                original = target.read_bytes()
                with backup.open("xb") as handle:
                    handle.write(original)
                    handle.flush()
                    os.fsync(handle.fileno())
                diagnostics = (f"Previous invalid configuration backed up to {backup.name}",)
            mark_bound(target)
            atomic_write_json(target, persisted, indent=2)
            # Hash actual bytes while still locked: text-mode writes can use
            # CRLF on Windows, and revisions must match a subsequent load.
            payload = target.read_bytes()
            return ConfigResult(document, target, hashlib.sha256(payload).hexdigest(), diagnostics)
    except (OSError, LockTimeout) as exc:
        raise ConfigError(f"Cannot save configuration ({type(exc).__name__})") from None


def save_document(document: dict, path: str | os.PathLike | None = None,
                  expected_revision: str | None = None, env: dict | None = None,
                  force: bool = False) -> ConfigResult:
    normalized = validate_document(document)
    return update_document(lambda _: normalized, path, expected_revision, env, force)


def patch_document(patch: dict, path: str | os.PathLike | None = None,
                   expected_revision: str | None = None, env: dict | None = None,
                   force: bool = False) -> ConfigResult:
    """Recursively merge object fields; lists and scalar values are replaced."""
    if not isinstance(patch, dict):
        raise ConfigValidationError("Configuration patch must be an object")

    def merge(target, changes):
        for key, value in changes.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                merge(target[key], value)
            else:
                target[key] = copy.deepcopy(value)

    return update_document(lambda document: merge(document, patch), path, expected_revision, env, force)


def redact_document(document: dict) -> dict:
    result = copy.deepcopy(document)
    connections = list(result.get("profiles", [])) + [result.get("embedding", {}), result.get("fallback", {})]
    for row in connections:
        key = row.get("api_key", "")
        if key and not key.startswith("ENV:"):
            row["api_key"] = REDACTED
    return result


def merge_redacted(document: dict, previous: dict) -> dict:
    """Restore placeholders only for the same named profile and endpoint.

    A copied export cannot silently reuse credentials for a different host or
    protocol. Explicit empty keys stay empty; ENV references stay references.
    """
    result = validate_document(document)
    original = validate_document(previous)
    prior_profiles = {row["name"]: row for row in original["profiles"]}

    def restore(row, prior, protocol):
        if row.get("api_key") != REDACTED:
            return
        same = (prior is not None and row.get("base_url", "") == prior.get("base_url", "")
                and protocol(row) == protocol(prior))
        if not same:
            raise ConfigValidationError("A redacted key cannot move to another connection; clear or replace api_key")
        row["api_key"] = prior.get("api_key", "")
        if row["api_key"] == REDACTED:
            raise ConfigValidationError("Original configuration does not contain the redacted key")

    for row in result["profiles"]:
        restore(row, prior_profiles.get(row["name"]), lambda item: item["protocol"])
    restore(result["fallback"], original["fallback"], lambda item: item["protocol"])
    restore(result["embedding"], original["embedding"], lambda item: item["tier"])
    return result
