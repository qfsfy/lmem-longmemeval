# -*- coding: utf-8 -*-
"""LMem 桌面版 v4 —— 终末地风格 Web UI。

架构：本地 HTTP 服务（stdlib，仅监听 127.0.0.1）托管 webui/ 静态文件 +
JSON API；界面用 pywebview 包成桌面窗口（推荐，装了 WebView2 即原生窗口），
未安装时自动回退系统浏览器。业务逻辑复用 InteractiveMemory /
apiprofiles / autoconfig。

源码桌面入口位于 launch/windows、launch/macos 和 launch/linux。wheel 安装后运行 lmem-desktop。
可选依赖：pip install "lmem[desktop]"   # pywebview
"""

from __future__ import annotations

import json
import hashlib
import logging
import os
import subprocess
import sys
import threading
import time
import webbrowser
from traceback import walk_tb
from uuid import uuid4
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from lmem import apiprofiles, autoconfig
from lmem.protocols import API_EMBED_TIERS
from lmem.apiprofiles import Profile
from lmem.ui import answer_from_facts, fact_display, fact_overview, fact_rows

_WEBUI = Path(__file__).resolve().parent / "webui"
_ASSETS = Path(__file__).resolve().parent / "assets"
_PORT = 7870
_LOG = logging.getLogger(__name__)

DEMO_TEXT = """2024-01-10 | My name is Xiaoming. I live in Beijing and I work as a software engineer. I love hiking on weekends and my favorite color is blue.

2024-03-02 | I moved to Shanghai last month. My new job is data scientist. Now I prefer red jackets, and I swapped hiking for running. I also adopted a corgi named Biscuit.

2024-05-20 | I finished reading The Three-Body Problem in two weeks. Planning a trip to Japan this summer for the cherry blossoms."""

_TRIAL_NOTE = "我计划周六上午去图书馆取预约的书。"
_TRIAL_QUERY = "图书馆"

_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".ttf": "font/ttf",
    ".ico": "image/x-icon",
    ".png": "image/png",
    ".svg": "image/svg+xml",
}


class HTTPError(RuntimeError):
    """A deliberate HTTP response with a client-safe message."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class InvalidRequest(HTTPError, ValueError):
    def __init__(self, message: str) -> None:
        super().__init__(400, message)


def _log_failure(level: int, operation: str, error: Exception) -> None:
    # Exception messages and frame locals can contain API keys or request data.
    frames = " -> ".join(f"{Path(frame.f_code.co_filename).name}:{line} {frame.f_code.co_name}"
                         for frame, line in walk_tb(error.__traceback__))
    _LOG.log(level, "%s failed (%s) [%s]", operation, type(error).__name__, frames)


def _string_field(data: dict, field: str, default: str = "") -> str:
    value = data.get(field)
    if value is None:
        return default
    if not isinstance(value, str):
        raise InvalidRequest(f"{field} 必须是字符串")
    return value


def _object_field(data: dict, field: str) -> dict | None:
    value = data.get(field)
    if value is not None and not isinstance(value, dict):
        raise InvalidRequest(f"{field} 必须是 JSON 对象")
    return value


def offline_trial() -> dict:
    """Exercise the product kernel against an isolated, locally searchable note."""
    from lmem.runtime import RuntimeConfig

    with RuntimeConfig(store_path=":memory:").create_memory() as memory:
        note = memory.save_note(_TRIAL_NOTE)
        hits = fact_rows(memory, _TRIAL_QUERY, limit=1)
        if not hits or hits[0]["id"] != note["id"]:
            raise RuntimeError("未能找回试用笔记")
        return {"query": _TRIAL_QUERY, "result": hits[0]["content"]}


# ---------------------------------------------------------------- 共享状态
class State:
    """单实例桌面会话：记忆系统 + 配置档。所有请求经一把锁串行。"""

    def __init__(self, store_path: str | None = None, *, config_path=None, space=None) -> None:
        self.lock = threading.RLock()
        self._lifecycle_lock = threading.Lock()
        self.memory = None
        self.memory_revision = uuid4().hex
        # .env 统一走 load_env：CWD 相对与仓库根各读一次（setdefault，不覆盖已有）
        from systems.config import load_checkout_env, load_env
        load_env()
        load_checkout_env(_ROOT)
        from lmem.runtime import resolve_store_path
        from lmem.spaces import validate_space
        self._store_override = store_path
        self._space_override = space if space is not None else os.environ.get("LMEM_SPACE")
        if self._space_override is not None:
            self._space_override = validate_space(self._space_override)
        self._legacy_state = apiprofiles._STATE is not None and config_path is None
        self.config_result = None
        self._config_path = config_path
        self._running_revision = None
        self.store_path = resolve_store_path(store_path)
        self._reload_config()
        if not self._legacy_state:
            self.store_path = self._runtime_config().effective_store_path
        elif self._space_override not in (None, "default"):
            raise ValueError("命名记忆空间需要通过 --config 使用共享 JSON 配置")
        if self._legacy_state and not self.profiles:
            p = apiprofiles.default_profile()
            self.profiles = [p]
            self.active_name = p.name
        if self._legacy_state and self.active_name not in {p.name for p in self.profiles}:
            self.active_name = self.profiles[0].name
        self.qa = 0
        self.ingest_sessions = 0
        # 主动监听 v2：唯一 root resolver + 启动迁移 + spool 消费者；
        # 入库经 State 锁委托给当前 memory 实例（依赖注入，listener 不依赖门面）
        from lmem.listener import ListenerService, migration
        from lmem.listener.paths import resolve_listen_root
        config = None if self._legacy_state else self._runtime_config()
        listen_root = (config.listen_root() if config is not None else
                       resolve_listen_root(store_path=self.store_path, env=os.environ))
        self.listen_root = listen_root
        if not self._legacy_state:
            from lmem.listener.config import bind_shared_config
            bind_shared_config(listen_root, self._config_path, space=config.space,
                               store_path=config.effective_store_path,
                               store_override=config.store_path if self._store_override is not None else None)
            self._reload_config()
        self.migration_result = migration.migrate_listen_config(listen_root)
        self.listener = ListenerService(
            listen_root, ingest_fn=self._ingest_listened_session,
            memory_ready=lambda: self.memory is not None)
        self._listen_cache = (0.0, None)   # (ts, attention+简报缓存)

    def _reload_config(self) -> None:
        if self._legacy_state:
            if hasattr(self, "profiles"):
                return
            self.profiles, self.active_name, self.embed_tier = apiprofiles.load_profiles()
            self.embedding = apiprofiles.load_embedding()
            return
        from lmem import settings
        self.config_result = settings.load_document(self._config_path)
        self._config_path = self.config_result.path
        doc = self.config_result.document
        self.profiles = [Profile(**p) for p in doc["profiles"]]
        self.active_name = doc["active_profile"]
        self.embed_tier = doc["embedding"]["tier"]
        self.embedding = {k: v for k, v in doc["embedding"].items() if k != "tier"}

    def _runtime_config(self):
        from lmem.runtime import RuntimeConfig
        return RuntimeConfig.from_document(
            self.config_result.document, config_path=self.config_result.path,
            overrides={"store_path": self._store_override, "space": self._space_override})

    @staticmethod
    def _configured_store_path(config) -> str:
        try:
            return config.effective_store_path
        except ValueError as exc:
            raise HTTPError(409, "记忆空间的存储路径无效，请检查配置") from exc

    def view_revision(self, config=None) -> str:
        """Bind a browser action to its displayed kernel or unopened target."""
        with self.lock:
            if self.memory is not None:
                return self.memory_revision
            if config is None and not self._legacy_state:
                self._reload_config()
                config = self._runtime_config()
            target = self.store_path if self._legacy_state else self._configured_store_path(config)
            selected = "default" if self._legacy_state else config.space
            return hashlib.sha256(f"{self.memory_revision}\0{selected}\0{target}".encode()).hexdigest()

    def assert_view(self, expected: str | None) -> None:
        """Call while holding State.lock to keep validation and use atomic."""
        if expected is not None and expected != self.view_revision():
            raise HTTPError(409, "记忆空间或运行实例已切换，请刷新后重新操作")

    def spaces_snapshot(self) -> dict:
        """Describe saved and running space identities without opening databases."""
        from lmem.spaces import list_spaces
        with self.lock:
            self._reload_config()
            if self._legacy_state:
                raise HTTPError(409, "记忆空间需要通过 --config 使用共享 JSON 配置")
            config = self._runtime_config()
            selected = self.config_result.document["storage"]["space"]
            running = getattr(self.memory, "space", "default") if self.memory is not None else None
            return {"spaces": sorted(set(list_spaces(config.store_path)) | {selected, config.space}),
                    "selected": selected, "effective": config.space, "running": running,
                    "override": self._space_override, "store_path": self._configured_store_path(config),
                    "revision": self.config_result.revision,
                    "restart_required": bool(running is not None and running != config.space)}

    def select_space(self, body: dict) -> dict:
        from lmem import settings
        from lmem.spaces import validate_space
        try:
            selected = validate_space(body.get("space"))
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from exc
        revision = body.get("revision")
        if not isinstance(revision, str) or not revision:
            raise HTTPError(409, "请先读取记忆空间及配置版本，再保存")
        with self.lock:
            if self._legacy_state:
                raise HTTPError(409, "记忆空间需要通过 --config 使用共享 JSON 配置")
            if self._space_override is not None and selected != self._space_override:
                raise HTTPError(409, "本次启动已固定记忆空间，请调整 --space 或 LMEM_SPACE 后重新启动桌面")
            settings.patch_document({"storage": {"space": selected}}, self._config_path,
                                    expected_revision=revision)
            return self.spaces_snapshot()

    def config_snapshot(self) -> dict:
        from lmem import settings
        with self.lock:
            self._reload_config()
            loaded = self.config_result
            if loaded is None:
                raise HTTPError(409, "当前是旧版隔离配置，请通过 --config 指定共享 JSON")
            return {"document": settings.redact_document(loaded.document),
                    "path": str(loaded.path), "revision": loaded.revision,
                    "source": loaded.source, "valid": loaded.valid,
                    "diagnostics": list(loaded.diagnostics),
                    "restart_required": bool(self.memory and
                                             loaded.revision != self._running_revision)}

    def validate_config(self, body: dict) -> dict:
        from lmem import settings
        with self.lock:
            loaded = settings.load_document(self._config_path)
            document = settings.merge_redacted(self._config_document(body), loaded.document)
            validated = settings.validate_document(document)
            return {"ok": True, "document": settings.redact_document(validated)}

    def save_config(self, body: dict) -> dict:
        from lmem import settings
        revision = body.get("revision")
        if not isinstance(revision, str) or not revision:
            raise HTTPError(409, "请先读取配置及版本，再保存修改")
        with self.lock:
            draft = self._config_document(body)
            settings.update_document(
                lambda previous: settings.merge_redacted(draft, previous),
                self._config_path, expected_revision=revision,
                force=body.get("replace_invalid") is True)
            return self.config_snapshot()

    @staticmethod
    def _config_document(body: dict) -> dict:
        from lmem import settings
        if "document_text" in body:
            if not isinstance(body["document_text"], str):
                raise InvalidRequest("document_text 必须是 JSON 文本")
            return settings.parse_document(body["document_text"])
        return body.get("document")

    # ------------------------------------------------------------ 快照
    def active_profile(self) -> Profile:
        for p in self.profiles:
            if p.name == self.active_name:
                return p
        return apiprofiles.default_profile()

    def snapshot(self) -> dict:
        # 轻锁只取引用与计数器；stats() 在锁外算——长问答持锁期间
        # 状态轮询也不会被卡住（sqlite 连接允许跨线程读，WAL 并发安全）
        with self.lock:
            self._reload_config()
            mem = self.memory
            profiles = list(self.profiles)
            active_name = self.active_name
            embed_tier = self.embed_tier
            qa, ingest = self.qa, self.ingest_sessions
            config = None if self._legacy_state else self._runtime_config()
            configured_space = config.space if config is not None else "default"
            memory_revision = self.view_revision(config)
        running = mem is not None
        cards = active = sessions = 0
        by_kind: dict = {}
        llm = "—"
        embed_running = "未启动"
        st = {}
        if running:
            try:
                st = mem.stats()
                cards, active = st["cards"], st.get("active", 0)
                sessions = st.get("sessions", 0)
                by_kind = st.get("by_kind") or {}
                llm, embed_running = st["llm"], st["embed"]
            except Exception as exc:  # noqa: BLE001 - keep the overview available
                _log_failure(logging.WARNING, "Desktop memory statistics", exc)
        configured_derived_only = bool(config and config.memory.derived_only)
        derived_only = getattr(getattr(mem, "atoms", None), "derived_only", configured_derived_only)
        policy = mem if running else getattr(config, "memory", None)
        retention = 0 if derived_only else getattr(policy, "source_retention_minutes", 30)
        notice = ""
        if not running:
            notice = ("当前空间仅保存提炼后的事实。启动后可导入会话并检索记忆。" if derived_only
                      else "保存笔记时会启动当前空间。默认可在本地记录和搜索，无需 API 密钥。")
        elif llm == "mock":
            # P2-8（design §3.10 第 1 条）：配置状态，不是入库失败
            notice = "正在使用离线规则（Mock），可保存和检索记忆。"
        degradation = []
        if st.get("degraded_to"):
            degraded_label = {"fallback": "备用模型", "rules": "本地规则写入",
                              "evidence": "仅返回检索证据"}.get(st["degraded_to"], st["degraded_to"])
            degradation.append(f"模型已降级为{degraded_label}")
        if st.get("embed_status") and st["embed_status"] != "ok":
            degradation.append(f"嵌入暂不可用，已使用 BM25（{st['embed_status']}）")
        if degradation:
            notice = "；".join(filter(None, [notice, *degradation]))
        if self.config_result and self.config_result.diagnostics:
            notice = "；".join(filter(None, [notice, *self.config_result.diagnostics]))
        persistent_path = self._configured_store_path(config) if not running and config is not None else self.store_path
        persistent = st.get("persistent", persistent_path != ":memory:")
        if not persistent:
            notice = "；".join(filter(None, [notice, "当前为临时内存模式，退出后记忆不会保留，请修复配置后重新启动"]))
        out = {
            "running": running, "cards": cards, "active": active,
            "memory_revision": memory_revision,
            "space": getattr(mem, "space", "default") if running else configured_space,
            "configured_space": configured_space,
            "space_override": self._space_override,
            "persistent": persistent,
            "derived_only": derived_only, "configured_derived_only": configured_derived_only,
            "source_retention_minutes": retention,
            "source_recall": retention != 0 and getattr(policy, "source_recall", True),
            "source_excerpts": retention != 0 and getattr(policy, "source_excerpts", False),
            "sessions": sessions, "by_kind": by_kind,
            "llm": llm, "embed": embed_running, "embed_tier": embed_tier,
            "embedding": {"base_url": self.embedding.get("base_url", ""),
                          "model": self.embedding.get("model", ""),
                          "has_key": bool(self.embedding.get("api_key"))},
            "embed_tiers": apiprofiles.EMBED_TIERS,
            "embed_presets": apiprofiles.EMBED_PRESETS,
            "degraded_to": st.get("degraded_to", ""),
            "llm_status": st.get("llm_status", ""),
            "embed_status": st.get("embed_status", ""),
            "qa": qa, "ingest": ingest,
            "active_profile": active_name,
            "profiles": [{
                "name": p.name, "protocol": p.protocol,
                "base_url": p.base_url, "model": p.model,
                "describe": p.describe(), "key_source": p.key_source(),
                "note": p.note, "active": p.name == active_name,
            } for p in profiles],
            "presets": [{
                "name": p.name, "protocol": p.protocol,
                "base_url": p.base_url, "model": p.model,
                "note": p.note,
            } for p in apiprofiles.PRESETS],
            "notice_overview": notice,
            "embed_server": None,
            "config": ({"path": str(self.config_result.path),
                        "revision": self.config_result.revision,
                        "source": self.config_result.source,
                        "valid": self.config_result.valid,
                        "restart_required": bool(running and self._running_revision !=
                                                 self.config_result.revision)}
                       if self.config_result else None),
        }
        # 监听简报（service 自带锁，State 锁外取——避免 锁序倒置）。
        # attention 计算含 Agent 配置探测：缓存 10s，监听页轮询会主动刷新。
        try:
            cached_at, cached = self._listen_cache
            if cached is None or (time.time() - cached_at) > 10.0:
                self.listen_overview()
                cached_at, cached = self._listen_cache
            out["listen"] = cached["brief"]
        except Exception:  # noqa: BLE001 - 简报失败不影响总览
            pass
        # P3（design §4.2 评审第 13 条）：latest_batch 不走 10s 缓存——每次
        # snapshot 直接读 state.history[-1]（不探测 Agent 配置），新批次 toast
        # 最坏延迟 ≈ listener poll 3s + /api/state 6s ≤ 9s；读取失败返回 null。
        try:
            out["listen"] = dict(out.get("listen") or {})
            out["listen"]["latest_batch"] = self._latest_batch_fresh()
        except Exception:  # noqa: BLE001
            pass
        return out

    def _latest_batch_fresh(self):
        """绕过简报缓存直读 state.history[-1] → latest_batch（或 None）。"""
        from lmem.listener import fileops
        state = fileops.load_state(self.listen_root / "state.json")
        hist = state.get("history") if isinstance(state.get("history"), list) else []
        hist = [h for h in hist if isinstance(h, dict)]
        return self._batch_summary(hist[-1]) if hist else None

    @staticmethod
    def _batch_summary(h: dict) -> dict:
        """history 条目 → latest_batch 视图（listen_overview 与 snapshot 共用，
        避免口径漂移；summary 按 atoms_added + rule_cards_added 口径，notes 只作附注）。"""
        batch_id = str(h.get("batch_id") or "")
        if not batch_id:
            return None
        atoms_added = int(h.get("atoms_added") or 0)
        rule = int(h.get("rule_cards_added") or 0)
        notes = int(h.get("note_cards_added") or 0)
        seq = batch_id.rsplit("-c", 1)
        summary = (f"入库完成 │ {seq[1] if len(seq) == 2 else batch_id[-8:]} │ "
                   f"{h.get('rounds', 0)} 轮 │ atoms +{atoms_added} │ "
                   f"规则卡 +{rule} │ 库存 {h.get('cards_after', 0)} 卡")
        if notes:
            summary += f" │ 笔记 +{notes}"
        return {
            "batch_id": batch_id, "ts": h.get("ts", ""),
            "rounds": int(h.get("rounds") or 0), "final": bool(h.get("final")),
            "atoms_added": atoms_added,
            "atoms_extracted": int(h.get("atoms_extracted")
                                   or h.get("atoms") or 0),
            "rule_cards_added": rule, "note_cards_added": notes,
            "cards_after": int(h.get("cards_after") or 0),
            "llm": str(h.get("llm") or ""), "degraded_to": str(h.get("degraded_to") or ""),
            "extract_status": str(h.get("extract_status") or ""),
            "level": str(h.get("notice_level") or "none"),
            "summary": summary,
        }

    # ------------------------------------------------------------ 动作
    def start(self) -> dict:
        # Stop the consumer before changing its root or replacing its kernel.
        # Joining while holding State.lock could deadlock an in-flight ingest.
        with self._lifecycle_lock:
            if not self.listener.stop_background():
                raise HTTPError(409, "监听入库尚未结束，请稍后重试启动")
            try:
                return self._start_locked()
            finally:
                self.listener.start_background()

    def _start_locked(self) -> dict:
        with self.lock:
            from systems.interactive import EmbedChoice
            from lmem.runtime import create_memory
            self._reload_config()
            profile = self.active_profile()
            old = self.memory
            config = None if self._legacy_state else self._runtime_config()
            if config is not None:
                store_path = self._configured_store_path(config)
                mem = config.create_memory()
            else:
                mem = create_memory(llm=profile.to_llm_choice(),
                                    embed=EmbedChoice(tier=self.embed_tier,
                                                      url=self.embedding.get("base_url") or None,
                                                      model=self.embedding.get("model") or None,
                                                      api_key=self.embedding.get("api_key") or None),
                                    store_path=self.store_path)
            try:
                st = mem.stats()
                if config is not None:
                    from lmem.listener import ListenerService, migration
                    from lmem.listener.config import bind_shared_config
                    root = config.listen_root()
                    try:
                        bind_shared_config(root, self._config_path, space=config.space,
                                           store_path=store_path,
                                           store_override=config.store_path if self._store_override is not None else None)
                    except ValueError as exc:
                        raise HTTPError(409, "监听目录与记忆空间配置不匹配") from exc
                    if root != self.listen_root:
                        migrated = migration.migrate_listen_config(root)
                        listener = ListenerService(
                            root, ingest_fn=self._ingest_listened_session,
                            memory_ready=lambda: self.memory is not None)
                        self.listen_root, self.listener = root, listener
                        self.migration_result = migrated
                        self._listen_cache = (0.0, None)
                    self.store_path = store_path
                    self._running_revision = self.config_result.revision
            except Exception:
                mem.close()
                raise
            self.memory = mem
            self.memory_revision = uuid4().hex
            if old is not None and getattr(old, "space", "default") != getattr(mem, "space", "default"):
                self.qa = self.ingest_sessions = 0
            if old is not None:   # 重启：释放旧库连接
                try:
                    old.close()
                except Exception:  # noqa: BLE001
                    pass
            return {"llm": st["llm"], "embed": st["embed"], "cards": st["cards"],
                    "space": getattr(mem, "space", "default")}

    def close(self) -> None:
        # Stop intake before detaching the kernel. The state lock waits for an
        # already-running listener operation before the old kernel is released.
        with self._lifecycle_lock:
            self.listener.stop_background()
            with self.lock:
                memory, self.memory = self.memory, None
            if memory is not None:
                memory.close()

    def purge_session(self, session_id: str, *, execute: bool = False) -> dict:
        if not session_id.strip():
            raise InvalidRequest("session_id 不能为空")
        if not isinstance(execute, bool):
            raise InvalidRequest("execute 必须是布尔值")
        with self.lock:
            return self._started_memory().purge_session(session_id, preview=not execute)

    def _started_memory(self):
        """Get the running instance while holding State.lock."""
        if self.memory is None:
            raise HTTPError(409, "系统未启动，请先点「启动系统」")
        return self.memory

    def ask(self, question: str, as_of: str = "", **axes) -> dict:
        from lmem.memory.timebase import query_dates

        try:
            query_dates(as_of, axes.get("valid_at"), axes.get("known_at"))
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from exc
        with self.lock:
            memory = self._started_memory()
            out = answer_from_facts(memory, question, as_of or None, **axes)
            self.qa += 1
            out["cards"] = memory.stats()["cards"]
            return out

    def ingest(self, text: str, conversation_id: str = "") -> dict:
        with self.lock:
            if self.memory is None:
                raise HTTPError(409, "系统未启动：请先到「总览」点「启动系统」，再导入记忆")
            if not isinstance(conversation_id, str):
                raise HTTPError(400, "conversation_id 必须是字符串")
            out = (self.memory.ingest_text(text, conversation_id=conversation_id)
                   if conversation_id else self.memory.ingest_text(text))
            self.ingest_sessions += out.get("sessions", 0)
            return out

    def demo(self, *, expected_view: str | None = None) -> dict:
        """载入示例记忆：系统未启动时自动用当前连接与档位启动（含嵌入服务）。"""
        return self._write_to_view(expected_view, lambda: self.ingest(DEMO_TEXT))

    def save_note(self, text: str, *, expected_view: str | None = None) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise HTTPError(400, "请填写笔记内容")

        def save():
            try:
                out = self.memory.save_note(text)
            except ValueError as exc:
                raise HTTPError(422, str(exc)) from exc
            return {**out, "memory_revision": self.memory_revision}

        return self._write_to_view(expected_view, save)

    def _write_to_view(self, expected_view, write):
        # The caller may refer to an unopened target. Validate that identity
        # before starting, then keep lifecycle ownership through the write.
        # Never stop/join a listener while holding State.lock.
        with self._lifecycle_lock:
            with self.lock:
                self.assert_view(expected_view)
                if self.memory is not None:
                    return write()
            if not self.listener.stop_background():
                raise HTTPError(409, "监听入库尚未结束，请稍后重试启动")
            try:
                with self.lock:
                    self.assert_view(expected_view)
                    self._start_locked()
                    return write()
            finally:
                self.listener.start_background()

    def records(self, query: str = "", kind: str = "") -> dict:
        """管理视图（design §8.3）：显式 include_invalid=True（MANAGE 池，
        可见失效/遗忘卡）；状态统一来自 card_status，禁止 bool(valid_to) 推断。"""
        with self.lock:
            mem = self.memory
            if mem is None:
                return {"rows": [], "total": 0, "memory_revision": self.view_revision()}
            total = mem.store.counts()["cards"]
            rows = fact_rows(mem, query, kind)
            return {"rows": rows, "total": total, "space": getattr(mem, "space", "default"),
                    "memory_revision": self.view_revision()}

    def delete_card(self, card_id: str) -> dict:
        """删除派生卡及证据链接；原始会话保留，可另行预览会话清除。"""
        with self.lock:
            memory = self._started_memory()
            return {"ok": memory.delete_card(card_id), "source_retained": not memory.atoms.derived_only}

    def set_validity(self, card_id: str, active: bool) -> dict:
        """P1-3：手动失效/恢复单卡（双时间轴入口）。

        active=True 遇 forgotten/superseded 返回 False（分别走恢复遗忘/保留历史）。
        """
        with self.lock:
            return {"ok": self._started_memory().set_card_validity(card_id, active)}

    # ------------------------------------------------------------ 遗忘（REQ-4）
    def forget_preview(self, request: str, request_type: str = "factual") -> dict:
        """Show the actual facts affected, without echoing any part of the user's request."""
        with self.lock:
            memory = self._started_memory()
            plan = memory.forget(request, request_type, dry_run=True)
            plan.pop("request", None)
            for item in (*plan.get("selected", []), *plan.get("dependents", [])):
                item.pop("evidence_span", None)
                card = memory.store.get(item["id"])
                if card and card.kind != "source_excerpt":
                    item.update(fact_display(card))
            return plan

    def forget_confirm(self, token: str, approved_ids: list | None = None,
                       approval: str = "") -> dict:
        with self.lock:
            return self._started_memory().forget_confirm(token, approved_ids, approval or None)

    def forget_restore(self, request_id: str = "", card_id: str = "") -> dict:
        """恢复遗忘：request_id XOR card_id。"""
        with self.lock:
            return self._started_memory().restore_forget(request_id=request_id or None,
                                                         card_id=card_id or None)

    def forget_audit(self) -> dict:
        """审计视图：#hash8 · 类型 · 状态 · N（不含请求原文，design §8.2）。"""
        with self.lock:
            if self.memory is None:
                return {"rows": []}
            return {"rows": self.memory.forget_audit(50)}

    def reset(self) -> dict:
        """全清（design §2.4/§8.4）：卡片、会话、原子元数据与遗忘审计/墓碑全部清理。"""
        with self.lock:
            if self.memory is not None:
                self.memory.reset()
                space = getattr(self.memory, "space", "default")
            else:
                self._reload_config()
                if not self._legacy_state:
                    config = self._runtime_config()
                    self._configured_store_path(config)
                    memory = config.create_memory(embed_tier="none")
                    try:
                        memory.reset()
                        space = config.space
                    finally:
                        memory.close()
                else:
                    from lmem.memory.store import MemoryStore
                    store = MemoryStore(self.store_path)
                    try:
                        store.reset()
                        space = "default"
                    finally:
                        store.close()
            return {"ok": True, "space": space}

    # ------------------------------------------------------------ 主动监听
    def _ingest_listened_session(self, session) -> dict:
        """ListenerService 的入库委托：未启动系统时抛错（轮次保留待重试）。"""
        with self.lock:
            if self.memory is None:
                raise RuntimeError("记忆系统未启动：开启监听前请先「启动系统」")
            return self.memory.ingest_session(session)

    # ------------------------------------------------ 监听总览与 attention
    def listen_overview(self) -> dict:
        """GET /api/listen 数据源：runtime + agents[]（每次重新探测）+ attention。

        agents[] 覆盖 7 个内建 Agent + custom；diagnostics 区分 hook / mcp 通道。
        """
        import time as _time
        from lmem.listener import hooks_install
        root = self.listen_root
        out = self.listener.status()
        cfg = out["config"]
        per_agent = out.get("per_agent", {})
        source_meta = out.get("source_meta", {})
        # P3（design §3.10/§4.2）：入库后端与最新批次（权威源 state.history，
        # status() 已按 batch_id 去重倒序——history[0] 即最新）
        try:
            out["ingest_backend"] = (self.memory.stats()["llm"]
                                     if self.memory is not None else "—")
        except Exception:  # noqa: BLE001
            out["ingest_backend"] = "—"
        hist = out.get("history") or []
        out["latest_batch"] = self._batch_summary(hist[0]) if hist else None

        agents = []
        for a in autoconfig.AGENT_ORDER + ["custom"]:
            is_hook = a in hooks_install.HOOK_KINDS
            entry = {
                "agent": a,
                "name": autoconfig.AGENT_NAMES.get(a, "自定义 MCP / REST"),
                "cn": (hooks_install.HOOK_CN.get(a) if is_hook
                       else autoconfig.AGENT_CN.get(a, "自定义 MCP / REST")),
                "enabled": bool(cfg["sources"].get(a, False)),
                "supported": is_hook,
                "note": "",
            }
            agg = per_agent.get(a) or {}
            entry.update({
                "buffered_rounds": int(agg.get("buffered_rounds") or 0),
                "error_sessions": int(agg.get("error_sessions") or 0),
                "last_error": str(agg.get("last_error") or ""),
                "last_error_at": float(agg.get("last_error_at") or 0.0),
                "last_event": str(agg.get("last_event") or ""),
                "last_channel": str(agg.get("last_channel") or ""),
            })
            if is_hook:
                st = hooks_install.status(a, root)
                entry.update({k: st.get(k) for k in
                              ("present", "complete", "installed", "path_status",
                               "needs_reinstall", "update_available", "events")})
                entry["config_path"] = st.get("config_path", "")
                entry["diagnostics"] = st.get("diagnostics", [])
                m = source_meta.get(a) or {}
                entry["hook_installed_at"] = m.get("hook_installed_at")
            else:
                entry.update({"present": False, "complete": False,
                              "installed": False, "path_status": "",
                              "needs_reinstall": False, "update_available": False,
                              "events": {}, "config_path": "",
                              "hook_installed_at": None, "diagnostics": []})
            if a != "custom":
                mcp = autoconfig.mcp_listen_status(a, root)
                entry.update({
                    "mcp_present": mcp["mcp_present"],
                    "mcp_root_status": mcp["mcp_root_status"],
                    "mcp_needs_reconnect": mcp["mcp_needs_reconnect"],
                })
                entry["diagnostics"] = entry["diagnostics"] + mcp["diagnostics"]
                if not entry["config_path"]:
                    entry["config_path"] = mcp.get("config_path", "")
            else:
                entry.update({"mcp_present": True, "mcp_root_status": "ok",
                              "mcp_needs_reconnect": False})
            agents.append(entry)
        out["agents"] = agents
        out["listen_root"] = str(root)
        out["migration_notices"] = getattr(self.migration_result, "notices", [])
        out["attention"] = self._listen_attention(out)
        self._listen_cache = (_time.time(), {
            "attention": out["attention"],
            "brief": self._listen_brief(out)})
        return out

    @staticmethod
    def _listen_brief(out: dict) -> dict:
        cfg = out["config"]
        selected = [s for s, v in (cfg.get("sources") or {}).items() if v]
        buffered = int(out.get("total_buffered") or 0)
        actionable = int(out.get("actionable_buffered")
                         or out.get("runtime", {}).get("actionable_buffered") or 0)
        return {"enabled": bool(cfg["enabled"]),
                "selected_sources": selected,
                "buffered": buffered,
                "actionable": actionable,
                "ingest_backend": out.get("ingest_backend", "—"),
                "latest_batch": out.get("latest_batch"),
                "attention": out.get("attention", [])}

    # attention 排序（design §4.1）：后端统一排序，前端不猜
    _ATTENTION_ORDER = {"ingest_error": 0, "state_write_error": 1,
                        "consumer_stalled": 2, "memory_not_ready": 3,
                        "hook_reinstall": 4, "mcp_reconnect": 5,
                        "migration_required": 6, "config_unsupported": 7,
                        "mock_backend": 8}

    def _listen_attention(self, out: dict) -> list[dict]:
        """八类提醒（§3.10/§4.1）：普通回填、已暂停旧错误、瞬时锁竞争不报警。
        mock_backend 是配置状态提醒（不设 last_error、不触发冷却）。"""
        attention: list[dict] = []
        cfg = out["config"]
        rt = out.get("runtime", {})
        agents = out.get("agents", [])

        def allowed(a: str) -> bool:
            return bool(cfg["enabled"] and cfg["sources"].get(a))

        actionable = int(rt.get("actionable_buffered") or 0)
        # 1 memory_not_ready
        if (cfg["enabled"] and any(cfg["sources"].values())
                and actionable > 0 and not rt.get("memory_ready", True)):
            attention.append({"kind": "memory_not_ready",
                              "message": "记忆系统未启动：已开启来源的缓冲轮次无法入库，"
                                         "请到「总览」点「启动系统」。"})
        # 2 ingest_error（仅当前允许记录的来源）
        for a in agents:
            if allowed(a["agent"]) and a.get("error_sessions"):
                attention.append({"kind": "ingest_error", "agent": a["agent"],
                                  "message": f"最近入库失败：{a.get('last_error') or '未知错误'}"
                                  f"（{a.get('error_sessions')} 个会话待重试）"})
        # 3 hook_reinstall
        for a in agents:
            if allowed(a["agent"]) and a.get("supported") and a.get("needs_reinstall"):
                d = (a.get("diagnostics") or [{}])[0]
                attention.append({"kind": "hook_reinstall", "agent": a["agent"],
                                  "message": f"监听 hook 需要重装（{a.get('path_status')}"
                                  f"{' · ' + str(d.get('kind', '')) if d.get('kind') else ''}）。"
                                  "重装并完全重启 Agent 后生效。"})
        # 4 mcp_reconnect
        for a in agents:
            if allowed(a["agent"]) and a.get("mcp_needs_reconnect"):
                d = next((x for x in (a.get("diagnostics") or [])
                          if x.get("channel") == "mcp"), {})
                msg = f"{a['name']} 的 MCP 需要重新接入"
                if d.get("kind") == "root_mismatch":
                    msg += (f"（旧 root：{d.get('actual_root')} → "
                            f"新 root：{d.get('expected_root')}）")
                elif d.get("kind") == "agent_mismatch":
                    msg += "（LMEM_AGENT 与该 Agent 不一致）"
                else:
                    msg += "（条目结构异常）"
                attention.append({"kind": "mcp_reconnect", "agent": a["agent"],
                                  "message": msg})
        # 5 consumer_stalled（心跳新鲜的入库尝试期间不评估时间阈值）
        if actionable > 0:
            prog = rt.get("ingest_in_progress")
            stalled = False
            if isinstance(prog, dict):
                hb = float(prog.get("heartbeat_at") or 0)
                if hb and (time.time() - hb) > 30:
                    stalled = True            # 心跳超过 30 秒
            else:
                if not rt.get("consumer_alive") and not rt.get("contended"):
                    stalled = True            # 无消费者且非锁竞争
                else:
                    last_ok = float(rt.get("last_successful_poll_at") or 0)
                    if not last_ok or (time.time() - last_ok) >= float(
                            rt.get("stall_after_s") or 45):
                        stalled = True        # 本地/共享活性均超阈值
            if stalled:
                attention.append({"kind": "consumer_stalled",
                                  "message": "监听消费者疑似停滞：缓冲轮次较久未入库。"
                                             "可重启桌面版或运行 lmem listen 接管。"})
        # 6 state_write_error
        if rt.get("last_error"):
            attention.append({"kind": "state_write_error",
                              "message": f"状态写入异常：{rt['last_error']}"})
        # 7 schema
        schema = rt.get("schema_status")
        if schema == "v1":
            attention.append({"kind": "migration_required",
                              "message": "监听配置为旧版本，正在按默认（全部关闭）运行；"
                                         "本次启动已完成迁移，请到监听页确认来源。"})
        elif schema in {"unsupported", "corrupt"}:
            attention.append({"kind": "config_unsupported",
                              "message": "监听配置不可用或版本不受支持：捕获保持关闭，请在配置页检查共享 JSON。"})
        # 8 mock_backend（design §3.10 第 2 条）：配置状态，常驻提醒
        if (cfg["enabled"] and any(cfg["sources"].values())
                and str(out.get("ingest_backend") or "") == "mock"):
            attention.append({"kind": "mock_backend",
                              "message": "当前连接使用离线规则，自动监听入库不会调用模型服务。"
                                         "桌面和 MCP 使用共享 JSON，配置修改后请重新启动。"})
        # 去重 + 统一排序（§4.1：ingest_error → state_write_error → … → mock_backend）
        seen, uniq = set(), []
        for item in attention:
            k = (item["kind"], item.get("agent"))
            if k not in seen:
                seen.add(k)
                uniq.append(item)
        uniq.sort(key=lambda x: self._ATTENTION_ORDER.get(x["kind"], 99))
        return uniq

    # ------------------------------------------------ 监听控制 API
    @staticmethod
    def _update_listener(update, *args, **kwargs) -> dict:
        try:
            return update(*args, **kwargs)
        except RuntimeError as exc:
            # ListenConfig.mutate names these repairable configuration states.
            if str(exc).startswith(("config_invalid:", "config_unsupported:")):
                raise HTTPError(409, "监听配置不可用，请检查或更新配置后重试") from exc
            raise

    def listen_config(self, body: dict) -> dict:
        enabled = body.get("enabled")
        require_consumer = body.get("require_consumer_alive")
        if require_consumer is not None and not isinstance(require_consumer, bool):
            raise InvalidRequest("require_consumer_alive 必须是布尔值")
        rounds = body.get("rounds")
        if rounds is not None:
            try:
                rounds = int(rounds)
            except (TypeError, ValueError, OverflowError) as exc:
                raise InvalidRequest("rounds 必须是整数") from exc
        with self._lifecycle_lock:
            cfg = self._update_listener(self.listener.set_config, enabled=enabled, rounds=rounds,
                                        require_consumer_alive=require_consumer)
            if cfg["enabled"]:
                self.listener.start_background()
            return cfg

    def listen_source(self, body: dict) -> dict:
        agent = _string_field(body, "agent").strip()
        if "enabled" not in body:
            raise InvalidRequest("需要 agent 与 enabled 字段")
        from lmem.listener.config import BUILTIN_SOURCES
        if agent not in BUILTIN_SOURCES:
            raise InvalidRequest("未知监听来源")
        with self._lifecycle_lock:
            cfg = self._update_listener(self.listener.set_source, agent, bool(body.get("enabled")))
            if cfg["enabled"] and any(cfg["sources"].values()):
                self.listener.start_background()
            return cfg

    def assistant_setup(self, action: str, body: dict, view: str | None) -> dict:
        from lmem import onboarding
        agent = _string_field(body, "agent")
        mode = _string_field(body, "mode")
        if action not in ("apply", "status", "probe"):
            raise InvalidRequest("未知助手接入操作")
        try:
            onboarding.validate(agent, mode if action == "apply" else None)
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from exc
        with self._lifecycle_lock:
            with self.lock:
                if not view:
                    raise HTTPError(409, "请刷新空间状态后再接入助手")
                self.assert_view(view)
                self._reload_config()
                runtime = None if self._legacy_state else self._runtime_config()
                space = runtime.space if runtime else "default"
                if body.get("space") != space:
                    raise HTTPError(409, "选中的记忆空间已改变，请刷新后重新接入")
                store_path = self._configured_store_path(runtime) if runtime else self.store_path
                if self.memory and (getattr(self.memory, "space", "default") != space
                                     or store_path != self.store_path):
                    raise HTTPError(409, "请到总览启动新选中的空间，再接入助手")
                if store_path == ":memory:":
                    raise HTTPError(409, "请先选用持久存储，临时空间无法跨会话记忆")
                if action == "apply" and mode == "automatic" and runtime and runtime.memory.derived_only:
                    raise HTTPError(409, "该空间仅保存派生记忆。自动监听需要写入对话队列，请选择按需记忆。")
                moved = runtime is not None and runtime.listen_root() != self.listen_root
                if moved and (action != "apply" or self.memory):
                    raise HTTPError(409, "监听目录已切换，请先到总览启动当前空间")
                if action == "status":
                    return onboarding.status(self, agent, space)
                if action == "probe":
                    probe_env = self.connection_env()
                start_kernel = (mode == "automatic" and self.memory is None) or moved
            if action == "probe":
                return onboarding.probe(agent, probe_env, space)
            if start_kernel:
                if not self.listener.stop_background():
                    raise HTTPError(409, "监听入库尚未结束，请稍后重试")
                try:
                    with self.lock:
                        self.assert_view(view)
                        self._start_locked()
                finally:
                    self.listener.start_background()
            with self.lock:
                self._reload_config()
                if not self._legacy_state and self._runtime_config().space != space:
                    raise HTTPError(409, "选中的记忆空间已改变，请刷新后重新接入")
                result = onboarding.configure(self, agent, mode, self.connection_env())
                self._listen_cache = (0.0, None)
                result["memory_revision"] = self.view_revision()
                return result

    def listen_install(self, agent: str) -> dict:
        from lmem.listener import hooks_install
        out = hooks_install.install(agent, self.listen_root)
        if out.get("installed"):
            # 安装不改变任何开关；健康检查通过才登记安装时间
            try:
                self.listener.mark_hook_installed(agent, time.time())
            except RuntimeError as e:   # 元数据同步失败：安装本身仍成功
                out["metadata_synced"] = False
                out["metadata_error"] = str(e)[:120]
            out["note"] = ("监听 hook 已写入（两个事件齐全、路径健康）。"
                           "请完全退出并重新打开该 Agent 后生效；"
                           "安装不会自动打开监听开关。") + (out.get("review_hint") or "")
        return out

    def listen_uninstall(self, agent: str) -> dict:
        from lmem.listener import hooks_install
        out = hooks_install.uninstall(agent)
        if out.get("removed") or out.get("absent"):
            try:
                self.listener.clear_hook_installed(agent)
            except RuntimeError as e:
                out["metadata_synced"] = False
                out["metadata_error"] = str(e)[:120]
        return out

    def listen_turn(self, body: dict) -> dict:
        """REST 直报通道 v2：适配层无条件 agent=custom / channel=rest；
        请求里的 agent 字段一律丢弃（不进策略判断/spool/日志/UI）。"""
        from lmem.listener import spool
        role = _string_field(body, "role").strip().lower()
        content = _string_field(body, "content")
        if role not in ("user", "assistant") or not content.strip():
            raise HTTPError(400, "需要 role(user|assistant) 与非空 content")
        result = spool.append_event_result(self.listener.root, {
            "ts": spool.now_ts(),
            "agent": "custom",
            "channel": "rest",
            "session_id": (_string_field(body, "session_id") or "rest").strip()[:64],
            "event": "turn", "role": role,
            "content": content,
        }, wait_budget_s=spool.CHANNEL_BUDGET_S)
        if result.accepted:
            return {"ok": True, "accepted": True, "source": "custom"}
        reason = result.reason
        if reason in ("disabled", "source_disabled"):
            return {"ok": True, "accepted": False, "source": "custom",
                    "reason": reason}
        if reason == "config_unsupported":
            raise HTTPError(409, "监听配置为未知新版本：请先从桌面版或 CLI 完成迁移/升级")
        if reason in ("session_capacity", "inbox_capacity"):
            raise HTTPError(429, "事件被容量护栏丢弃（收件箱/单会话超限）")
        raise HTTPError(503, f"暂存失败（{reason}），请稍后重试")

    # ------------------------------------------------------------ 配置档
    def save_profile(self, original: str | None, data: dict) -> dict:
        with self.lock:
            self._reload_config()
            name = _string_field(data, "name").strip()
            if not name:
                raise InvalidRequest("连接名称不能为空")
            if any(p.name == name and p.name != original for p in self.profiles):
                raise HTTPError(409, f"已有名为「{name}」的连接，请换一个名字")
            p = Profile(name=name, protocol=_string_field(data, "protocol", "openai"),
                        base_url=_string_field(data, "base_url").strip(),
                        model=_string_field(data, "model").strip(),
                        api_key=_string_field(data, "api_key").strip())
            if data.get("clear_api_key"):
                p.api_key = ""
            if p.protocol not in apiprofiles.PROTOCOLS:
                raise InvalidRequest("不支持的模型协议")
            if p.protocol != "mock":
                p.base_url = self._normalize_endpoint(p.protocol, p.base_url)
                if not p.model:
                    raise InvalidRequest("请先查询并选择模型，或手动填写模型名")
            if "extra_body" in data:
                from lmem.settings import ProfileDocument
                try:
                    p.extra_body = ProfileDocument(name=name, extra_body=data["extra_body"]).extra_body
                except ValueError:
                    raise InvalidRequest("extra_body 需要 JSON 对象，密钥请填在专用字段") from None
            if original:
                for i, old in enumerate(self.profiles):
                    if old.name == original:
                        if "extra_body" not in data and self._same_endpoint(
                                p.protocol, p.base_url, old.protocol, old.base_url):
                            p.extra_body = old.extra_body
                        # 密钥留空 = 沿用旧值（避免每次编辑都要重输）
                        if (not p.api_key and not data.get("clear_api_key")
                                and self._same_endpoint(p.protocol, p.base_url,
                                                        old.protocol, old.base_url)):
                            p.api_key = old.api_key
                        self.profiles[i] = p
                        if self.active_name == original:
                            self.active_name = name
                        break
                else:
                    raise HTTPError(404, "要编辑的连接不存在")
            else:
                self.profiles.append(p)
            self._persist()
            return {"ok": True}

    def activate(self, name: str) -> dict:
        with self.lock:
            self._reload_config()
            if not any(p.name == name for p in self.profiles):
                raise HTTPError(404, "要启用的连接不存在")
            self.active_name = name
            self._persist()
            return {"ok": True}

    def delete_profile(self, name: str) -> dict:
        with self.lock:
            self._reload_config()
            if len(self.profiles) <= 1:
                raise HTTPError(409, "至少保留一个连接配置")
            self.profiles = [p for p in self.profiles if p.name != name]
            if self.active_name == name:
                self.active_name = self.profiles[0].name
            self._persist()
            return {"ok": True}

    def set_embed(self, tier: str, config: dict | None = None) -> dict:
        with self.lock:
            self._reload_config()
            if tier not in {t for t, _ in apiprofiles.EMBED_TIERS} and tier != self.embed_tier:
                raise InvalidRequest("未知嵌入档位")
            values = dict(self.embedding)
            if config is not None:
                values = {k: str(config.get(k) or "").strip()
                          for k in ("base_url", "model", "api_key")}
                if config.get("clear_api_key"):
                    values["api_key"] = ""
                if tier in API_EMBED_TIERS:
                    values["base_url"] = self._normalize_endpoint(tier, values["base_url"])
                    if not values["model"]:
                        raise InvalidRequest("请先查询并选择嵌入模型，或手动填写模型名")
                if (not values["api_key"] and not config.get("clear_api_key")
                        and self._same_endpoint(tier, values["base_url"], self.embed_tier,
                                                self.embedding.get("base_url", ""))):
                    values["api_key"] = self.embedding.get("api_key", "")
            elif tier in API_EMBED_TIERS and (tier != self.embed_tier or
                                             not (values.get("base_url") and values.get("model"))):
                raise InvalidRequest("请填写嵌入服务地址并选择模型")
            self.embed_tier = tier
            self.embedding = values
            self._persist()
            return {"ok": True}

    def _persist(self) -> None:
        if self._legacy_state:
            apiprofiles.save_state(self.profiles, self.active_name, self.embed_tier,
                                  self.embedding)
            return
        from dataclasses import asdict
        from lmem import settings
        try:
            settings.patch_document({
                "profiles": [asdict(p) for p in self.profiles],
                "active_profile": self.active_name,
                "embedding": {"tier": self.embed_tier, **self.embedding},
            }, self._config_path, expected_revision=self.config_result.revision)
        finally:
            # A rejected save must never leave unsaved values active in memory.
            self._reload_config()

    @staticmethod
    def _normalize_endpoint(protocol: str, url: str) -> str:
        from lmem.network import normalize_base_url
        try:
            return normalize_base_url(protocol, url)
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from exc

    @staticmethod
    def _same_endpoint(protocol, url, old_protocol, old_url) -> bool:
        if protocol != old_protocol:
            return False
        from lmem.network import normalize_base_url
        try:
            return normalize_base_url(protocol, url) == normalize_base_url(protocol, old_url)
        except ValueError:
            return url.rstrip("/") == old_url.rstrip("/")

    def _draft_key(self, draft: dict) -> str:
        """Editing can reuse a saved secret only for that same endpoint."""
        if draft.get("clear_api_key"):
            return ""
        key = _string_field(draft, "api_key").strip()
        if key:
            return key
        url = _string_field(draft, "base_url")
        with self.lock:
            if draft.get("purpose") == "embedding":
                old = self.embedding
                if self._same_endpoint(_string_field(draft, "protocol") or "openai", url,
                                       self.embed_tier, old.get("base_url", "")):
                    return old.get("api_key", "")
            else:
                for p in self.profiles:
                    if (p.name == draft.get("original") and self._same_endpoint(
                             _string_field(draft, "protocol") or "openai", url,
                            p.protocol, p.base_url)):
                        return p.api_key
        return ""

    def connection_env(self) -> dict:
        if not self._legacy_state:
            from lmem.runtime import connection_env
            with self.lock:
                self._reload_config()
                if not self.config_result.valid:
                    raise HTTPError(409, "共享配置无效，请先在配置页修复")
                return connection_env(self._runtime_config(),
                                      snapshot=self._store_override is not None)
        from systems.interactive import EmbedChoice
        return autoconfig.choices_to_env(
            self.active_profile().to_llm_choice(),
            EmbedChoice(tier=self.embed_tier, url=self.embedding.get("base_url"),
                        model=self.embedding.get("model"), api_key=self.embedding.get("api_key")),
            store_path=self.store_path)

    # ------------------------------------------------------------ 测试
    def check_draft(self, draft: dict) -> dict:
        """用表单草稿（未保存）直接测试 API 连接：分类诊断 + 建议。"""
        from systems.config import load_env
        from systems.health import check_llm
        load_env()
        proto = _string_field(draft, "protocol") or "openai"
        key = self._draft_key(draft)
        h = check_llm(proto, _string_field(draft, "base_url").strip() or None,
                      key or None, _string_field(draft, "model").strip() or None)
        return h.as_dict() | {"summary": h.summary()}

    def list_models(self, draft: dict) -> dict:
        """查询端点可用模型列表；失败返回 ok=False（前端降级为手输）。"""
        from systems.model_catalog import discover_models
        url = _string_field(draft, "base_url").strip()
        return discover_models(_string_field(draft, "protocol") or "openai", url,
                               self._draft_key(draft) or None)

    def api_status(self) -> dict:
        """使用当前连接的协议探测主模型与嵌入服务，并报告备用配置。"""
        with self.lock:
            from systems.health import health_report
            profile = self.active_profile()
            fallback = None if self._legacy_state else self._runtime_config().fallback
            extra = {} if fallback is None else {
                "fallback": fallback.enabled and (fallback.protocol == "mock" or bool(fallback.base_url and fallback.model))}
            if self.embed_tier in API_EMBED_TIERS and self.embedding.get("base_url"):
                extra.update(embed_url=self.embedding["base_url"], embed_protocol=self.embed_tier,
                             embed_model=self.embedding.get("model"), embed_api_key=self.embedding.get("api_key"))
            r = health_report(profile.protocol, profile.base_url,
                              profile.api_key, profile.model, **extra)
            mem = self.memory.stats() if self.memory else {}
            r["degraded_to"] = mem.get("degraded_to", "")
            r["llm_status"] = mem.get("llm_status", "")
            if not r.get("embed"):
                r["embed_summary"] = (f"{mem.get('embed', self.embed_tier)} · "
                                      f"{mem.get('embed_status', '启动后按实际检索报告状态')}")
            if fallback is not None:
                # Configuration availability is not a second network probe. Keep
                # that distinction explicit while returning only JSON primitives.
                r["fallback"].update({
                    "enabled": fallback.enabled, "protocol": fallback.protocol,
                    "base_url": fallback.base_url, "model": fallback.model,
                    "has_key": bool(fallback.api_key), "probed": False,
                })
            return r

    def test_connection(self) -> dict:
        with self.lock:
            profile = self.active_profile()
            from systems.health import check_llm
            health = check_llm(profile.protocol, profile.base_url,
                               profile.api_key, profile.model)
            return {"ok": health.ok,
                    "message": f"{profile.name}：{health.summary()}"}


_ROOT = Path(__file__).resolve().parents[2]
STATE: State | None = None
_bound_port = [_PORT]   # 实际监听端口（默认端口被占回退时更新）


# ---------------------------------------------------------------- HTTP
def make_handler() -> type:
    global STATE
    if STATE is None:
        STATE = State()
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"   # 有 Content-Length，可安全启用
        MAX_BODY = 10 * 1024 * 1024     # 请求体上限 10MB

        def log_message(self, *_a):  # 安静模式：不打访问日志
            pass

        # -------------------------------------------------------- 工具
        def _trusted(self) -> bool:
            """只接受本机来源：浏览器里其他网页的跨站请求与 DNS rebinding 一律拒绝。"""
            port = _bound_port[0]
            origin = self.headers.get("Origin")
            if origin:
                if origin not in (f"http://127.0.0.1:{port}",
                                  f"http://localhost:{port}"):
                    return False
            host = (self.headers.get("Host") or "").lower()
            return host in (f"127.0.0.1:{port}", f"localhost:{port}")

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _error(self, msg, code=400):
            self._json({"error": str(msg)}, code)

        def _request_failure(self, error: Exception, path: str) -> None:
            operation = f"{self.command} {path if path.startswith('/api/') else '(static)'}"
            if isinstance(error, HTTPError):
                if error.code >= 500:
                    _log_failure(logging.WARNING if error.code == 503 else logging.ERROR, operation, error)
                self._error(error, error.code)
                return
            if isinstance(error, autoconfig.AssistantConfigError):
                self._error(error, 400)
                return

            from lmem.listener.fileops import LockTimeout
            from lmem.listener.service import SideEffectLockTimeout
            from lmem.memory.sources import SourceRetentionConflict, SourceRevisionChanged
            from lmem.memory.store import DatabaseBusy
            from lmem.settings import ConfigConflictError, ConfigError

            if isinstance(error, ConfigConflictError):
                self._error("配置已被其他进程修改，请重新读取并合并后保存", 409)
                return
            if isinstance(error, SourceRetentionConflict):
                self._error(error, 409)
                return
            if isinstance(error, ConfigError):
                # Shared-config writes wrap filesystem and lock errors in ConfigError.
                underlying = error.__cause__ or error.__context__
                if not isinstance(underlying, (OSError, LockTimeout)):
                    self._error(error)
                    return
                error = underlying
            if isinstance(error, (DatabaseBusy, LockTimeout, SideEffectLockTimeout, SourceRevisionChanged,
                                  TimeoutError, ConnectionError, BlockingIOError)):
                _log_failure(logging.WARNING, operation, error)
                self._error("记忆服务暂不可用，请稍后重试", 503)
            else:
                _log_failure(logging.ERROR, operation, error)
                self._error("桌面服务发生内部错误，请查看服务日志", 500)

        def _request_url(self):
            try:
                return urlparse(self.path)
            except ValueError as exc:
                raise InvalidRequest("请求地址无效") from exc

        def _body(self) -> dict:
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n < 0:
                    raise ValueError
            except ValueError as exc:
                self.close_connection = True
                raise InvalidRequest("Content-Length 无效") from exc
            if not n:
                return {}
            if n > self.MAX_BODY:
                self.close_connection = True
                raise HTTPError(413, "请求体过大（上限 10MB）")
            raw = self.rfile.read(n)
            if len(raw) != n:
                raise InvalidRequest("请求体不完整")
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = raw.decode("gbk", "replace")   # GBK 控制台下的 curl 兼容
            try:
                def unique_keys(pairs):
                    result = {}
                    for key, value in pairs:
                        if key in result:
                            raise InvalidRequest("请求 JSON 含重复字段")
                        result[key] = value
                    return result
                def reject_constant(_):
                    raise InvalidRequest("请求 JSON 数值必须为有限值")
                result = json.loads(text, object_pairs_hook=unique_keys,
                                    parse_constant=reject_constant)
                if not isinstance(result, dict):
                    raise InvalidRequest("请求 JSON 顶层必须为对象")
                return result
            except InvalidRequest:
                raise
            except (ValueError, RecursionError) as exc:
                raise InvalidRequest("请求体不是有效 JSON 对象") from exc

        def _static(self, base: Path, rel: str) -> None:
            path = (base / rel.lstrip("/")).resolve()
            if not path.is_relative_to(base.resolve()):   # 带边界的前缀校验
                self._error("forbidden", 403)
                return
            if path.is_dir():
                path = path / "index.html"
            if not path.exists():
                self._error("not found", 404)
                return
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type",
                             _CONTENT_TYPES.get(path.suffix.lower(),
                                                "application/octet-stream"))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        # -------------------------------------------------------- 路由
        def do_GET(self):
            if not self._trusted():
                self._error("forbidden", 403)
                return
            u = None
            try:
                u = self._request_url()
                if u.path == "/api/state":
                    self._json(STATE.snapshot())
                elif u.path == "/api/config":
                    self._json(STATE.config_snapshot())
                elif u.path == "/api/spaces":
                    self._json(STATE.spaces_snapshot())
                elif u.path == "/api/config/schema":
                    from lmem.settings import schema_document
                    self._json(schema_document())
                elif u.path == "/api/records/overview":
                    with STATE.lock:
                        STATE.assert_view(self.headers.get("X-LMem-View"))
                        self._json(fact_overview(STATE._started_memory()))
                elif u.path == "/api/records":
                    qs = parse_qs(u.query)
                    with STATE.lock:
                        STATE.assert_view(self.headers.get("X-LMem-View"))
                        self._json(STATE.records((qs.get("q") or [""])[0],
                                                 (qs.get("kind") or [""])[0]))
                elif u.path == "/api/agents":
                    sts = autoconfig.detect_all()
                    self._json({"agents": sts,
                                "configured": sum(1 for s in sts if s["configured"])})
                elif u.path == "/api/onboarding/status":
                    query = {k: vs[0] for k, vs in parse_qs(u.query).items()}
                    self._json(STATE.assistant_setup("status", query, self.headers.get("X-LMem-View")))
                elif u.path == "/api/listen":
                    # Lifecycle prevents the queue root changing, without
                    # keeping State.lock while reading listener diagnostics.
                    with STATE._lifecycle_lock:
                        with STATE.lock:
                            STATE.assert_view(self.headers.get("X-LMem-View"))
                            revision = STATE.view_revision()
                        out = STATE.listen_overview()
                        out["memory_revision"] = revision
                        self._json(out)
                elif u.path == "/" or not u.path.startswith("/api/"):
                    rel = "index.html" if u.path in ("", "/") else u.path
                    if rel.startswith("/assets/"):
                        self._static(_ASSETS, rel[len("/assets"):])
                    else:
                        self._static(_WEBUI, rel)
                else:
                    self._error("not found", 404)
            except Exception as exc:  # noqa: BLE001 - HTTP exception boundary
                self._request_failure(exc, u.path if u else "")

        def do_POST(self):
            if not self._trusted():
                self._error("forbidden", 403)
                return
            u = None
            memory_lock = None
            try:
                u = self._request_url()
                body = self._body()
                # Keep the displayed target stable from validation through the
                # mutation. An old tab/dialog must not act on a replacement kernel.
                memory_routes = {"/api/ask", "/api/ingest", "/api/reset",
                                 "/api/records/delete", "/api/records/validity", "/api/session/purge",
                                 "/api/forget/preview", "/api/forget/confirm", "/api/forget/restore",
                                 "/api/forget/audit"}
                if u.path in memory_routes:
                    memory_lock = STATE.lock
                    memory_lock.acquire()
                    STATE.assert_view(self.headers.get("X-LMem-View"))
                if u.path == "/api/start":
                    self._json(STATE.start())
                elif u.path == "/api/config":
                    self._json(STATE.save_config(body))
                elif u.path == "/api/spaces":
                    self._json(STATE.select_space(body))
                elif u.path == "/api/config/validate":
                    self._json(STATE.validate_config(body))
                elif u.path == "/api/ask":
                    q = _string_field(body, "question").strip()
                    if not q:
                        raise InvalidRequest("问题不能为空")
                    axes = {key: _string_field(body, key)
                            for key in ("valid_at", "known_at", "conversation_id") if key in body}
                    self._json(STATE.ask(q, _string_field(body, "as_of"), **axes))
                elif u.path == "/api/ingest":
                    text = _string_field(body, "text")
                    if not text.strip():
                        raise InvalidRequest("导入内容不能为空")
                    conversation_id = _string_field(body, "conversation_id")
                    self._json(STATE.ingest(text, conversation_id=conversation_id)
                               if conversation_id else STATE.ingest(text))
                elif u.path == "/api/note":
                    self._json(STATE.save_note(body.get("text"),
                                               expected_view=self.headers.get("X-LMem-View")))
                elif u.path == "/api/try-offline":
                    self._json(offline_trial())
                elif u.path == "/api/demo":
                    out = STATE.demo(expected_view=self.headers.get("X-LMem-View"))
                    self._json(out)
                elif u.path == "/api/reset":
                    self._json(STATE.reset())
                elif u.path == "/api/profiles":
                    self._json(STATE.save_profile(_string_field(body, "original") or None,
                                                  _object_field(body, "profile") or {}))
                elif u.path == "/api/profiles/activate":
                    self._json(STATE.activate(_string_field(body, "name")))
                elif u.path == "/api/profiles/delete":
                    self._json(STATE.delete_profile(_string_field(body, "name")))
                elif u.path == "/api/embed":
                    self._json(STATE.set_embed(_string_field(body, "tier"), _object_field(body, "config")))
                elif u.path == "/api/test":
                    self._json(STATE.test_connection())
                elif u.path == "/api/records/delete":
                    self._json(STATE.delete_card(_string_field(body, "id")))
                elif u.path == "/api/session/purge":
                    self._json(STATE.purge_session(_string_field(body, "session_id"),
                                                  execute=body.get("execute", False)))
                elif u.path == "/api/records/validity":
                    self._json(STATE.set_validity(_string_field(body, "id"),
                                                  bool(body.get("active"))))
                elif u.path == "/api/forget/preview":
                    req = _string_field(body, "request").strip()
                    if not req:
                        raise InvalidRequest("遗忘请求不能为空")
                    self._json(STATE.forget_preview(
                        req, _string_field(body, "request_type") or "factual"))
                elif u.path == "/api/forget/confirm":
                    token = _string_field(body, "token").strip()
                    if not token:
                        raise InvalidRequest("缺少确认 token")
                    approved = body.get("approved_ids")
                    if approved is not None and (not isinstance(approved, list)
                                                 or any(not isinstance(item, str) for item in approved)):
                        raise InvalidRequest("approved_ids 必须是字符串列表")
                    self._json(STATE.forget_confirm(
                        token, approved, _string_field(body, "approval_hash")))
                elif u.path == "/api/forget/restore":
                    self._json(STATE.forget_restore(
                        _string_field(body, "request_id"), _string_field(body, "card_id")))
                elif u.path == "/api/forget/audit":
                    self._json(STATE.forget_audit())
                elif u.path == "/api/profiles/check":
                    self._json(STATE.check_draft(_object_field(body, "draft") or {}))
                elif u.path == "/api/profiles/models":
                    self._json(STATE.list_models(_object_field(body, "draft") or {}))
                elif u.path == "/api/status":
                    self._json(STATE.api_status())
                elif u.path in ("/api/onboarding/apply", "/api/onboarding/probe"):
                    self._json(STATE.assistant_setup(u.path.rsplit("/", 1)[-1], body,
                                                     self.headers.get("X-LMem-View")))
                elif u.path == "/api/agents/connect":
                    agent = _string_field(body, "agent")
                    if agent not in autoconfig.AGENT_ORDER:
                        raise InvalidRequest("未知助手")
                    out = autoconfig.connect(agent, embed=STATE.embed_tier,
                                              env=STATE.connection_env())
                    self._json(out)
                elif u.path == "/api/agents/disconnect":
                    agent = _string_field(body, "agent")
                    if agent not in autoconfig.AGENT_ORDER:
                        raise InvalidRequest("未知助手")
                    self._json(autoconfig.disconnect(agent))
                elif u.path == "/api/agents/custom":
                    path = _string_field(body, "path").strip()
                    if not path:
                        raise InvalidRequest("请填写配置文件的完整路径")
                    if Path(path).suffix.lower() != ".json":
                        raise InvalidRequest("自定义接入仅支持 .json（标准 mcpServers 结构）")
                    self._json(autoconfig.connect_custom(
                        path, embed=STATE.embed_tier, env=STATE.connection_env()))
                elif u.path == "/api/selfcheck":
                    self._json({"text": autoconfig.selfcheck_text(
                        env=STATE.connection_env())})
                elif u.path == "/api/listen/config":
                    self._json(STATE.listen_config(body))
                elif u.path == "/api/listen/source":
                    self._json(STATE.listen_source(body))
                elif u.path == "/api/listen/install":
                    from lmem.listener.hooks_install import HOOK_KINDS
                    agent = _string_field(body, "agent")
                    if agent not in HOOK_KINDS:
                        raise HTTPError(400, "此助手不支持自动监听")
                    self._json(STATE.listen_install(agent))
                elif u.path == "/api/listen/uninstall":
                    from lmem.listener.hooks_install import HOOK_KINDS
                    agent = _string_field(body, "agent")
                    if agent not in HOOK_KINDS:
                        raise HTTPError(400, "此助手不支持自动监听")
                    self._json(STATE.listen_uninstall(agent))
                elif u.path == "/api/listen/turn":
                    self._json(STATE.listen_turn(body))
                else:
                    self._error("not found", 404)
            except Exception as exc:  # noqa: BLE001 - HTTP exception boundary
                self._request_failure(exc, u.path if u else "")
            finally:
                if memory_lock is not None:
                    memory_lock.release()

    return Handler


class _NoReuseServer(ThreadingHTTPServer):
    """Windows 上 SO_REUSEADDR 语义 = 允许强绑他人已监听端口，双开实例会脑裂；
    显式关掉，端口被占时 bind 才会抛错走随机端口回退。"""

    allow_reuse_address = False


def _serve() -> ThreadingHTTPServer:
    try:
        return _NoReuseServer(("127.0.0.1", _PORT), make_handler())
    except OSError:   # 端口被占（上一实例还在）→ 随机端口
        srv = _NoReuseServer(("127.0.0.1", 0), make_handler())
        print(f"[LMem] 端口 {_PORT} 已被占用（可能已有一个实例在运行），"
              f"本次使用随机端口 {srv.server_address[1]}", flush=True)
        return srv


def _native_window(url: str) -> bool:
    try:
        import webview
        webview.create_window("LMem · 长交互式AI记忆系统", url, width=1280, height=860,
                              min_size=(1080, 760), background_color="#F4F4F2")
        webview.start()
        return True
    except Exception as exc:
        print(f"[LMem] 无法打开原生窗口（{type(exc).__name__}）。", flush=True)
        return False


def _show_desktop(url: str) -> bool:
    """Return after a native window closes, or leave the HTTP service available."""
    display = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    if not display and (sys.platform.startswith("linux") or
                        (sys.platform == "darwin" and os.environ.get("SSH_CONNECTION"))):
        print(f"[LMem] 未检测到图形会话。请在浏览器打开 {url}；按 Ctrl+C 停止服务。", flush=True)
        return False
    if sys.platform.startswith("linux"):
        # GTK/Qt can terminate the process if the display or its native libraries
        # are unavailable. Keep the loopback HTTP server in the parent process.
        try:
            child = subprocess.run([sys.executable, "-I", "-c",
                                    "import sys; from lmem.desktop import _native_window; "
                                    "sys.exit(0 if _native_window(sys.argv[1]) else 1)", url])
            if child.returncode == 0:
                return True
        except OSError:
            pass
    elif _native_window(url):
        return True
    try:
        opened = webbrowser.open(url)
    except (OSError, webbrowser.Error):
        opened = False
    message = "已请求系统浏览器打开" if opened else "请手动在浏览器打开"
    print(f"[LMem] {message} {url}；按 Ctrl+C 停止服务。", flush=True)
    return False


def main(argv=None) -> None:
    import argparse
    parser = argparse.ArgumentParser(description="LMem 桌面版 · CLI 共用 JSON 配置")
    parser.add_argument("--config", help="共享 JSON 配置文件路径（也可设 LMEM_CONFIG）")
    parser.add_argument("--store", help="本次运行使用的记忆数据库路径")
    parser.add_argument("--space", help="固定本次运行的记忆空间（也可设 LMEM_SPACE）")
    args = parser.parse_args(argv)
    global STATE
    if STATE is not None:
        STATE.close()
    STATE = State(store_path=args.store, config_path=args.config, space=args.space)
    server = _serve()
    _bound_port[0] = server.server_address[1]
    url = f"http://127.0.0.1:{_bound_port[0]}/"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        # 主动监听消费线程：随桌面服务常驻（未开启时 poll 直接返回，零开销）
        STATE.listener.start_background()
        print(f"[LMem] 桌面版服务已启动：{url}", flush=True)

        if _show_desktop(url):
            return
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass
    finally:
        server.shutdown()
        server.server_close()
        STATE.close()


if __name__ == "__main__":
    main()
