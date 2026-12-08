# -*- coding: utf-8 -*-
"""主动监听设置：共享 JSON 的 listener 节，兼容未绑定的旧 config.json。

v2 新增来源开关：总开关与来源开关共同决定"是否允许记录"，默认均为关闭；
策略唯一：capture_allowed(agent) = enabled && sources[normalize(agent)]。

schema_status：
    ok            version==2 且字段合法
    v1            旧版（无 version 字段）——生产者按关闭处理，仅桌面/CLI 可迁移
    unsupported   高于 2 的未知版本——不得降级覆盖，保持捕获关闭
    corrupt       JSON 损坏 / 顶层非对象——按关闭处理

监听目录中的 config-source.json 只记录共享配置路径，不保存第二份设置。
写入必须持有 policy.lock（调用方负责），共享文档另有独立事务锁。
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from lmem.listener import fileops

DEFAULT_ROUNDS = 5          # 每 N 轮自动入库
MIN_ROUNDS, MAX_ROUNDS = 1, 50

# 8 个来源归组标签（7 个内建 Agent + custom）。来源 id 只是记录偏好与归组
# 标签，不是认证结果。
BUILTIN_SOURCES = ("claude-code", "claude-desktop", "codex", "cursor", "opencode",
                   "trae", "zcode", "custom")

CONFIG_VERSION = 2
CONFIG_SOURCE_NAME = "config-source.json"

SCHEMA_OK = "ok"
SCHEMA_V1 = "v1"
SCHEMA_UNSUPPORTED = "unsupported"
SCHEMA_CORRUPT = "corrupt"


def _shared_reference(path: Path) -> dict | None:
    """Read ownership metadata; a corrupt reference never permits fallback."""
    reference = Path(path).parent / CONFIG_SOURCE_NAME
    if not reference.exists():
        return None
    raw = fileops.read_json_with_retry(reference)
    if (not isinstance(raw, dict) or type(raw.get("version")) is not int
            or raw["version"] != 1 or not isinstance(raw.get("config_path"), str)
            or not raw["config_path"].strip()):
        raise ValueError("invalid shared listener configuration reference")
    target = Path(raw["config_path"])
    if not target.is_absolute():
        raise ValueError("shared listener configuration path must be absolute")
    if "space" in raw or "store_path" in raw:
        from lmem.spaces import validate_space
        validate_space(raw.get("space"))
        store = raw.get("store_path")
        if not isinstance(store, str) or not store or (store != ":memory:" and not Path(store).is_absolute()):
            raise ValueError("invalid shared listener storage identity")
        override = raw.get("store_override")
        if override is not None and (not isinstance(override, str) or not override or
                                     (override != ":memory:" and not Path(override).is_absolute())):
            raise ValueError("invalid shared listener storage override")
    return raw


def shared_config_path(path: Path) -> Path | None:
    """Resolve the shared document without changing the inbox's ownership."""
    reference = _shared_reference(path)
    return Path(reference["config_path"]).resolve() if reference else None


def _canonical_store(path) -> str:
    return ":memory:" if str(path) == ":memory:" else str(Path(path).expanduser().resolve())


def _reference_matches(reference: dict, document: dict, target: Path) -> bool:
    """The selected UI space may change; a queue always keeps its pinned space."""
    if (reference.get("store_path") == ":memory:" or
            not reference.get("store_override") and document.get("storage", {}).get("path") == ":memory:"):
        # A durable queue cannot target a process-local ephemeral database.
        return False
    if "space" not in reference:
        # Old roots can only represent the historical default space.
        return document.get("storage", {}).get("space", "default") == "default"
    from lmem import settings
    from lmem.spaces import resolve_space_store
    base = reference.get("store_override") or settings.resolve_storage_path(document, target)
    expected = resolve_space_store(base, reference["space"])
    return _canonical_store(expected) == _canonical_store(reference["store_path"])


def bind_shared_config(root: Path, config_path: Path | str, *, space: str = "default",
                       store_path=None, store_override=None) -> Path:
    """Bind consumers and hooks to one JSON document before migration/start.

    Only a first binding can migrate a valid legacy v2 policy. Once bound,
    a missing shared document stays missing until explicit initialization or
    repair; restarting must never restore stale recording authorization.
    """
    from lmem import settings
    from lmem.spaces import resolve_space_store, validate_space

    space = validate_space(space)
    root, target = Path(root), Path(config_path).expanduser().resolve()
    with fileops.file_lock(root / "policy.lock", timeout_s=5.0):
        reference_exists = (root / CONFIG_SOURCE_NAME).exists()
        previous_ref = _shared_reference(root / "config.json")
        previous = Path(previous_ref["config_path"]).resolve() if previous_ref else None
        loaded = settings.load_document(target)
        if (previous == target and not loaded.valid
                and previous_ref.get("space", "default") == space):
            # Recovery may use an ephemeral store. Keep this queue's original
            # identity untouched; its invalid document already disables intake.
            settings.mark_bound(target)
            return target
        base = store_override if store_override is not None else settings.resolve_storage_path(loaded.document, target)
        effective = _canonical_store(store_path if store_path is not None else resolve_space_store(base, space))
        if store_override is not None and effective != _canonical_store(resolve_space_store(store_override, space)):
            raise ValueError("listener storage override does not match its space")
        if previous_ref:
            if "space" in previous_ref:
                if previous_ref["space"] != space or _canonical_store(previous_ref["store_path"]) != effective:
                    raise ValueError("listener directory belongs to another memory space or database")
            elif space != "default":
                raise ValueError("legacy listener directory belongs to the default memory space")
        elif space != "default" and any((root / name).exists() for name in
                                          ("config.json", "state.json", "inbox", "history.jsonl")):
            raise ValueError("unbound legacy listener data cannot be assigned to a named memory space")
        if loaded.valid and effective != _canonical_store(resolve_space_store(base, space)):
            raise ValueError("listener database does not match the shared configuration; declare a store override")
        marker = settings.binding_marker_path(target)
        if previous == target and not target.exists():
            settings.mark_bound(target)
            return target
        if not target.exists() and not marker.exists():
            def initialize(document):
                # update_document re-reads under its own lock. A competing
                # initializer's saved document always takes precedence.
                if not target.exists():
                    if reference_exists or space != "default":
                        # A new explicitly selected document may initialize,
                        # but this root's retired policy is never reused.
                        document["listener"] = settings.default_document()["listener"]
                    else:
                        migrated = settings.load_document(
                            target, legacy_listener_path=root / "config.json")
                        document["listener"] = migrated.document["listener"]
                return document
            settings.update_document(initialize, path=target)
        settings.mark_bound(target)
        reference = {"version": 1, "config_path": str(target),
                     "space": space, "store_path": effective}
        if store_override is not None:
            reference["store_override"] = _canonical_store(store_override)
        fileops.atomic_write_json(root / CONFIG_SOURCE_NAME, reference, indent=2)
    return target


@contextmanager
def shared_document_lock(path: Path, timeout_s: float):
    """Serialize event admission with all shared JSON editors.

    Acquire only after policy.lock. Settings writers never acquire policy.lock,
    so CLI/document edits and legacy listener edits share one lock order.
    """
    target = shared_config_path(path)
    if target is None:
        yield
    else:
        with fileops.file_lock(target.with_name(target.name + ".lock"), timeout_s=timeout_s):
            yield


def normalize_agent(agent: str) -> str:
    """配置归组标签：7 个内建 id 原样；空 / mcp 旧值 / 其他自定义 → custom。"""
    a = (agent or "").strip().lower()
    if a in BUILTIN_SOURCES and a != "custom":
        return a
    return "custom"


def _num(value, default, cast):
    """数值字段安全夹取前置：类型漂移（字符串/None/异常类型）回落默认值，
    绝不因 clamp 抛错——加载路径必须失败关闭而非崩溃。"""
    try:
        v = cast(value)
    except (TypeError, ValueError):
        v = default
    return default if not v else v      # 0/None/非法 → 默认（与旧 `or` 语义一致）


def _bool_strict(value) -> bool:
    """布尔字段严格归一：只接受真正的 bool；"false"/"true"/1/0 等类型漂移
    一律按 False（§3.1「字段非法不得意外开启」——bool("false")==True 是坑）。"""
    return value is True


def _default_sources() -> dict[str, bool]:
    return {s: False for s in BUILTIN_SOURCES}


@dataclass
class ListenConfig:
    enabled: bool = False                    # 总开关：默认关闭（隐私优先）
    sources: dict[str, bool] = field(default_factory=_default_sources)
    rounds_per_store: int = DEFAULT_ROUNDS   # 每 N 轮触发一次自动入库
    session_idle_minutes: int = 120          # 闲置超过该分钟数 → 冲尾批并归档
    poll_interval_s: float = 3.0             # 消费者轮询间隔（秒）
    backfill_interval_s: float = 30.0        # 多批回填间隔（秒）
    max_turn_chars: int = 4000               # 旧配置兼容；不再截断原文，容量由字节配额控制
    max_session_bytes: int = 5 * 1024 * 1024   # 单会话 spool 文件上限
    max_inbox_bytes: int = 200 * 1024 * 1024   # 收件箱总上限
    # 消费者存活门控（默认开启）：消费者不在运行时 hook 不捕获，
    # 避免"系统退出后仍监听 + 下次启动积压冲批"。关闭后回到旧行为。
    require_consumer_alive: bool = True
    schema_status: str = SCHEMA_OK           # 载入时的磁盘状态（不落盘）

    def clamp(self) -> "ListenConfig":
        self.rounds_per_store = max(MIN_ROUNDS, min(
            MAX_ROUNDS, int(_num(self.rounds_per_store, DEFAULT_ROUNDS, int))))
        self.session_idle_minutes = max(10, min(
            1440, int(_num(self.session_idle_minutes, 120, int))))
        self.poll_interval_s = max(1.0, min(
            60.0, _num(self.poll_interval_s, 3.0, float)))
        self.backfill_interval_s = max(5.0, min(
            600.0, _num(self.backfill_interval_s, 30.0, float)))
        self.max_turn_chars = max(200, min(
            200_000, int(_num(self.max_turn_chars, 4000, int))))
        self.max_session_bytes = max(64 * 1024, int(
            _num(self.max_session_bytes, 5 * 1024 * 1024, int)))
        self.max_inbox_bytes = max(256 * 1024, int(
            _num(self.max_inbox_bytes, 200 * 1024 * 1024, int)))
        if not isinstance(self.sources, dict):
            self.sources = _default_sources()
        else:
            self.sources = {s: _bool_strict(self.sources.get(s, False))
                            for s in BUILTIN_SOURCES}
        self.enabled = _bool_strict(self.enabled)
        self.require_consumer_alive = _bool_strict(self.require_consumer_alive)
        return self

    # ------------------------------------------------------------ 策略
    def capture_allowed(self, agent: str) -> bool:
        """唯一策略判断：v1/未知版本/任何异常按 False。"""
        try:
            if self.schema_status != SCHEMA_OK or not self.enabled:
                return False
            return bool(self.sources.get(normalize_agent(agent), False))
        except Exception:  # noqa: BLE001 - 策略判断绝不抛错
            return False

    def selected_sources(self) -> list[str]:
        try:
            return [s for s in BUILTIN_SOURCES if self.sources.get(s)]
        except Exception:  # noqa: BLE001
            return []

    # ------------------------------------------------------------ 读写
    @classmethod
    def load(cls, path: Path) -> "ListenConfig":
        cfg, _ = cls.load_with_status(path)
        return cfg

    @classmethod
    def load_with_status(cls, path: Path) -> tuple["ListenConfig", str]:
        """读配置并返回 (配置, schema_status)。损坏/未知版本均不得意外开启。"""
        try:
            target = shared_config_path(path)
            if target is not None:
                from lmem import settings
                # Do not allow default/legacy migration to resurrect a policy
                # after the bound document has been removed.
                if not target.is_file():
                    return cls(schema_status=SCHEMA_CORRUPT), SCHEMA_CORRUPT
                result = settings.load_document(target)
                if not result.valid:
                    return cls(schema_status=SCHEMA_CORRUPT), SCHEMA_CORRUPT
                reference = _shared_reference(path)
                if reference is None or not _reference_matches(reference, result.document, target):
                    return cls(schema_status=SCHEMA_CORRUPT), SCHEMA_CORRUPT
                listener = result.document["listener"]
                if result.document.get("memory", {}).get("derived_only"):
                    # The spool persists raw turns before extraction.
                    listener = {**listener, "enabled": False}
                return cls.from_dict(listener)
            raw = fileops.read_json_with_retry(Path(path))
        except (fileops.LockTimeout, OSError, ValueError, KeyError):
            # 共享冲突重试耗尽（如杀毒/外部进程占用）：按"暂不可读"失败
            # 关闭（corrupt 口径），绝不崩溃、绝不据此当作 v1 迁移
            cfg = cls()
            cfg.schema_status = SCHEMA_CORRUPT
            return cfg.clamp(), SCHEMA_CORRUPT
        if raw is None:
            # 区分"不存在"（视为 v1：从未初始化，桌面/CLI 迁移后才有 v2）与损坏
            p = Path(path)
            if not p.exists():
                cfg = cls()
                cfg.schema_status = SCHEMA_V1
                return cfg, SCHEMA_V1
            cfg = cls()
            cfg.schema_status = SCHEMA_CORRUPT
            return cfg.clamp(), SCHEMA_CORRUPT
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict) -> tuple["ListenConfig", str]:
        """Normalize a standalone listener section without filesystem access."""
        if not isinstance(raw, dict):
            cfg = cls()
            cfg.schema_status = SCHEMA_CORRUPT
            return cfg.clamp(), SCHEMA_CORRUPT
        version = raw.get("version")
        cfg = cls()
        if version == CONFIG_VERSION:
            cfg.schema_status = SCHEMA_OK
        elif version is None or version == 1:
            cfg.schema_status = SCHEMA_V1
        else:
            cfg.schema_status = SCHEMA_UNSUPPORTED
        if cfg.schema_status == SCHEMA_UNSUPPORTED:
            # 未知高版本：不读其字段（可能含不认识语义），保持全关
            return cls(schema_status=SCHEMA_UNSUPPORTED).clamp(), SCHEMA_UNSUPPORTED
        for f in ("enabled", "require_consumer_alive", "rounds_per_store",
                  "session_idle_minutes", "poll_interval_s", "backfill_interval_s",
                  "max_turn_chars", "max_session_bytes", "max_inbox_bytes"):
            if f in raw and raw[f] is not None:
                if f in ("enabled", "require_consumer_alive"):
                    # 字符串 "false" 为真值 → 布尔字段必须严格归一
                    setattr(cfg, f, _bool_strict(raw[f]))
                else:
                    setattr(cfg, f, raw[f])
        src = raw.get("sources")
        if isinstance(src, dict):
            cfg.sources = {s: _bool_strict(src.get(s, False))
                           for s in BUILTIN_SOURCES}
        status = cfg.schema_status
        cfg = cfg.clamp()
        cfg.schema_status = status
        return cfg, status

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("schema_status", None)
        d["version"] = CONFIG_VERSION
        # 固定键序，便于测试与人工检查
        order = ["version", "enabled", "require_consumer_alive", "sources",
                 "rounds_per_store", "session_idle_minutes", "poll_interval_s",
                 "backfill_interval_s", "max_turn_chars", "max_session_bytes",
                 "max_inbox_bytes"]
        return {k: d[k] for k in order if k in d}

    def save(self, path: Path) -> None:
        """原子写（调用方必须已持有 policy.lock）。"""
        target = shared_config_path(path)
        if target is None:
            fileops.atomic_write_json(Path(path), self.to_dict())
            return
        from lmem import settings
        if not target.is_file():
            raise RuntimeError("config_invalid: 请先修复共享配置")
        def edit(document):
            reference = _shared_reference(path)
            if reference is None or not _reference_matches(reference, document, target):
                raise RuntimeError("config_invalid: 监听目录与记忆空间不匹配")
            return {**document, "listener": self.to_dict()}
        settings.update_document(edit, path=target)

    @classmethod
    def mutate(cls, path: Path, change: Callable[["ListenConfig"], None]) -> "ListenConfig":
        """Read/modify/write the latest listener section under its document lock.

        The caller holds policy.lock to serialize policy-sensitive operations.
        Other sections and concurrent independent listener edits are preserved.
        """
        target = shared_config_path(path)
        if target is None:
            cfg, status = cls.load_with_status(path)
            if status == SCHEMA_UNSUPPORTED:
                raise RuntimeError("config_unsupported: 监听配置版本不受支持")
            change(cfg)
            cfg.save(path)
            return cfg
        from lmem import settings
        updated = None

        def edit(document):
            nonlocal updated
            reference = _shared_reference(path)
            if reference is None or not _reference_matches(reference, document, target):
                raise RuntimeError("config_invalid: 监听目录与记忆空间不匹配")
            updated, status = cls.from_dict(document["listener"])
            if status != SCHEMA_OK:
                raise RuntimeError("config_invalid: 请先修复共享配置")
            change(updated)
            document["listener"] = updated.to_dict()
            return document

        # Broken or removed shared configurations require explicit repair;
        # a listener toggle must not silently replace the complete document.
        if not target.is_file() or not settings.load_document(target).valid:
            raise RuntimeError("config_invalid: 请先修复共享配置")
        settings.update_document(edit, path=target)
        return updated

    # ------------------------------------------------------------ 修改入口
    def update(self, enabled: bool | None = None,
               rounds: int | None = None,
               require_consumer_alive: bool | None = None) -> "ListenConfig":
        if enabled is not None:
            self.enabled = bool(enabled)
        if rounds is not None:
            self.rounds_per_store = int(rounds)
        if require_consumer_alive is not None:
            if not isinstance(require_consumer_alive, bool):
                raise ValueError("require_consumer_alive 必须是布尔值")
            self.require_consumer_alive = require_consumer_alive
        return self.clamp()

    def set_source(self, agent: str, enabled: bool) -> "ListenConfig":
        """只改一个来源开关。"""
        key = normalize_agent(agent)
        self.sources[key] = bool(enabled)
        return self
