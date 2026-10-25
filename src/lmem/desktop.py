# -*- coding: utf-8 -*-
"""LMem 桌面版 v4 —— 终末地风格 Web UI。

架构：本地 HTTP 服务（stdlib，仅监听 127.0.0.1）托管 webui/ 静态文件 +
JSON API；界面用 pywebview 包成桌面窗口（推荐，装了 WebView2 即原生窗口），
未安装时自动回退系统浏览器。业务逻辑复用 InteractiveMemory /
apiprofiles / autoconfig。

启动：LMem桌面版.bat（或 .venv\\Scripts\\python -m lmem.desktop）
可选依赖：pip install -r requirements-desktop.txt   # pywebview
"""

from __future__ import annotations

import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from lmem import apiprofiles, autoconfig, embedlaunch
from lmem.apiprofiles import Profile

_WEBUI = Path(__file__).resolve().parent / "webui"
_ASSETS = Path(__file__).resolve().parent / "assets"
_PORT = 7870

DEMO_TEXT = """2024-01-10 | My name is Xiaoming. I live in Beijing and I work as a software engineer. I love hiking on weekends and my favorite color is blue.

2024-03-02 | I moved to Shanghai last month. My new job is data scientist. Now I prefer red jackets, and I swapped hiking for running. I also adopted a corgi named Biscuit.

2024-05-20 | I finished reading The Three-Body Problem in two weeks. Planning a trip to Japan this summer for the cherry blossoms."""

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


# ---------------------------------------------------------------- 共享状态
class State:
    """单实例桌面会话：记忆系统 + 配置档。所有请求经一把锁串行。"""

    def __init__(self, store_path: str | None = None) -> None:
        self.lock = threading.RLock()
        self.memory = None
        self.store_path = store_path or str(_ROOT / "runs" / "interactive.sqlite3")
        try:  # 与桌面版一致：先读 .env，默认连接才能感知密钥
            from lmem.cli import _load_env_file
            _load_env_file()
        except Exception:  # noqa: BLE001
            pass
        # 从其他 CWD 启动时，cli 的 .env（相对路径）读不到 → 回退仓库根
        root_env = Path(__file__).resolve().parents[2] / ".env"
        if root_env.exists():
            for line in root_env.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
        self.profiles, self.active_name, self.embed_tier = apiprofiles.load_profiles()
        if not self.profiles:
            p = apiprofiles.default_profile()
            self.profiles = [p]
            self.active_name = p.name
        if self.active_name not in {p.name for p in self.profiles}:
            self.active_name = self.profiles[0].name
        self.qa = 0
        self.ingest_sessions = 0

    # ------------------------------------------------------------ 快照
    def active_profile(self) -> Profile:
        for p in self.profiles:
            if p.name == self.active_name:
                return p
        return self.profiles[0]

    def snapshot(self) -> dict:
        # 轻锁只取引用与计数器；stats() 在锁外算——长问答持锁期间
        # 状态轮询也不会被卡住（sqlite 连接允许跨线程读，WAL 并发安全）
        with self.lock:
            mem = self.memory
            profiles = list(self.profiles)
            active_name = self.active_name
            embed_tier = self.embed_tier
            qa, ingest = self.qa, self.ingest_sessions
        running = mem is not None
        cards = active = sessions = 0
        by_kind: dict = {}
        llm = "—"
        embed_running = "未启动"
        if running:
            try:
                st = mem.stats()
                cards, active = st["cards"], st.get("active", 0)
                sessions = st.get("sessions", 0)
                by_kind = st.get("by_kind") or {}
                llm, embed_running = st["llm"], st["embed"]
            except Exception:  # noqa: BLE001 - 与写入并发时的瞬时错误
                pass
        return {
            "running": running, "cards": cards, "active": active,
            "sessions": sessions, "by_kind": by_kind,
            "llm": llm, "embed": embed_running, "embed_tier": embed_tier,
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
            "notice_overview": "" if running else
                "系统未启动：「连接」页选好连接与嵌入档位后，点右上「启动系统」。",
            "embed_server": (None if embed_tier not in embedlaunch.TIERS
                             else embedlaunch.healthy(embed_tier)),
        }

    # ------------------------------------------------------------ 动作
    def start(self) -> dict:
        with self.lock:
            from systems.interactive import EmbedChoice, InteractiveMemory
            # qwen4b/qwen8b 需要本地 GPU 嵌入服务：不在线则自动拉起
            if self.embed_tier in embedlaunch.TIERS:
                ok, msg = embedlaunch.ensure(self.embed_tier)
                if not ok:
                    raise RuntimeError(msg)
            profile = self.active_profile()
            old = self.memory
            mem = InteractiveMemory(
                llm=profile.to_llm_choice(),
                embed=EmbedChoice(tier=self.embed_tier),
                store_path=self.store_path)
            self.memory = mem
            if old is not None:   # 重启：释放旧库连接
                try:
                    old.store.conn.close()
                except Exception:  # noqa: BLE001
                    pass
            st = mem.stats()
            return {"llm": st["llm"], "embed": st["embed"], "cards": st["cards"]}

    def ask(self, question: str, as_of: str = "") -> dict:
        with self.lock:
            if self.memory is None:
                raise RuntimeError("系统未启动，请先点「启动系统」")
            out = self.memory.answer(question, as_of or None)
            self.qa += 1
            out["cards"] = self.memory.stats()["cards"]
            return out

    def ingest(self, text: str) -> dict:
        with self.lock:
            if self.memory is None:
                raise RuntimeError("系统未启动：请先到「总览」点「启动系统」，再导入记忆")
            out = self.memory.ingest_text(text)
            self.ingest_sessions += out.get("sessions", 0)
            return out

    def demo(self) -> dict:
        """载入示例记忆：系统未启动时自动用当前连接与档位启动（含嵌入服务）。"""
        with self.lock:
            if self.memory is None:
                self.start()
            return self.ingest(DEMO_TEXT)

    def records(self, query: str = "", kind: str = "") -> dict:
        """P1-3：支持按类型筛选（profile/atom/fact/note）。"""
        with self.lock:
            mem = self.memory
            if mem is None:
                return {"rows": [], "total": 0}
            total = mem.store.counts()["cards"]
            if query:
                hits = mem.search(query, 50)
                # 补上失效标记（search 不返回 valid_to）
                rows = []
                for r in hits:
                    card = mem.store.get(r["id"])
                    r["expired"] = bool(card and card.valid_to)
                    rows.append(r)
            else:
                rows = [{"id": c.id, "kind": c.kind, "date": c.valid_from,
                         "content": c.content, "expired": bool(c.valid_to)}
                        for c in mem.store.all_cards()[-50:]][::-1]
            if kind:
                rows = [r for r in rows if r["kind"] == kind]
            return {"rows": rows, "total": total}

    def delete_card(self, card_id: str) -> dict:
        """P1-3：删除单卡。"""
        with self.lock:
            return {"ok": self.memory.delete_card(card_id)}

    def set_validity(self, card_id: str, active: bool) -> dict:
        """P1-3：手动失效/恢复单卡（双时间轴入口）。"""
        with self.lock:
            return {"ok": self.memory.set_card_validity(card_id, active)}

    def reset(self) -> dict:
        with self.lock:
            if self.memory is not None:
                self.memory.reset()
            else:
                # 未启动也允许清库：直接对持久化文件操作（导入才必须启动）
                from lmem.memory.store import MemoryStore
                store = MemoryStore(self.store_path)
                for t in ("cards", "sessions", "meta", "atom_meta"):
                    try:
                        store.conn.execute(f"DELETE FROM {t}")
                    except Exception:  # noqa: BLE001
                        pass
                store.conn.commit()
                store.conn.close()
            return {"ok": True}

    # ------------------------------------------------------------ 配置档
    def save_profile(self, original: str | None, data: dict) -> dict:
        with self.lock:
            name = (data.get("name") or "").strip()
            if not name:
                raise RuntimeError("连接名称不能为空")
            if any(p.name == name and p.name != original for p in self.profiles):
                raise RuntimeError(f"已有名为「{name}」的连接，请换一个名字")
            p = Profile(name=name, protocol=data.get("protocol", "openai"),
                        base_url=(data.get("base_url") or "").strip(),
                        model=(data.get("model") or "").strip(),
                        api_key=(data.get("api_key") or "").strip())
            if original:
                for i, old in enumerate(self.profiles):
                    if old.name == original:
                        # 密钥留空 = 沿用旧值（避免每次编辑都要重输）
                        if not p.api_key:
                            p.api_key = old.api_key
                        self.profiles[i] = p
                        if self.active_name == original:
                            self.active_name = name
                        break
                else:
                    raise RuntimeError("要编辑的连接不存在")
            else:
                self.profiles.append(p)
            self._persist()
            return {"ok": True}

    def activate(self, name: str) -> dict:
        with self.lock:
            if not any(p.name == name for p in self.profiles):
                raise RuntimeError(f"连接「{name}」不存在")
            self.active_name = name
            self._persist()
            return {"ok": True}

    def delete_profile(self, name: str) -> dict:
        with self.lock:
            if len(self.profiles) <= 1:
                raise RuntimeError("至少保留一个连接配置")
            self.profiles = [p for p in self.profiles if p.name != name]
            if self.active_name == name:
                self.active_name = self.profiles[0].name
            self._persist()
            return {"ok": True}

    def set_embed(self, tier: str) -> dict:
        with self.lock:
            if tier not in {t for t, _ in apiprofiles.EMBED_TIERS}:
                raise RuntimeError(f"未知嵌入档位: {tier}")
            self.embed_tier = tier
            self._persist()
            return {"ok": True}

    def _persist(self) -> None:
        apiprofiles.save_state(self.profiles, self.active_name, self.embed_tier)

    # ------------------------------------------------------------ 测试
    def check_draft(self, draft: dict) -> dict:
        """用表单草稿（未保存）直接测试 API 连接：分类诊断 + 建议。"""
        from systems.config import load_env
        from systems.health import check_llm
        load_env()
        proto = draft.get("protocol") or "openai"
        key = (draft.get("api_key") or "").strip()
        h = check_llm(proto, (draft.get("base_url") or "").strip() or None,
                      key or None, (draft.get("model") or "").strip() or None)
        return h.as_dict() | {"summary": h.summary()}

    def list_models(self, draft: dict) -> dict:
        """查询端点可用模型列表；失败返回 ok=False（前端降级为手输）。"""
        from systems.config import load_env
        from systems.health import list_models
        load_env()
        url = (draft.get("base_url") or "").strip()
        key = (draft.get("api_key") or "").strip()
        if not url:
            return {"ok": False, "models": [], "message": "请先填写 Base URL"}
        models = list_models(url, key or None)
        if models:
            return {"ok": True, "models": models,
                    "message": f"查到 {len(models)} 个模型，点击模型名输入框选择"}
        return {"ok": False, "models": [],
                "message": "端点不提供模型查询，请直接输入模型名"}

    def api_status(self) -> dict:
        """API 可用性报告（限流/余额/密钥/网络分类 + 嵌入 + 降级链）。"""
        import os
        with self.lock:
            from systems.config import load_env
            from systems.health import health_report
            load_env()
            profile = self.active_profile()
            c = profile.to_llm_choice()
            key = c.api_key
            if not key:
                for env in (("ZAI_CODING_KEY", "DEEPSEEK_API_KEY")
                            if c.protocol == "openai"
                            else ("ANTHROPIC_API_KEY",)):
                    if os.environ.get(env):
                        key = f"ENV:{env}"
                        break
            r = health_report(c.protocol, c.base_url, key, c.model)
            mem = self.memory.stats() if self.memory else {}
            r["degraded_to"] = mem.get("degraded_to", "")
            r["llm_status"] = mem.get("llm_status", "")
            return r

    def test_connection(self) -> dict:
        import os
        with self.lock:
            profile = self.active_profile()
            saved = os.environ.get("EMBED_BACKEND")
            try:
                from systems.interactive import EmbedChoice, InteractiveMemory
                mem = InteractiveMemory(llm=profile.to_llm_choice(),
                                        embed=EmbedChoice(tier="none"),
                                        store_path=":memory:")
                comp = mem.backend.complete(
                    task="generate", model_cfg=mem._model_cfg(),  # noqa: SLF001
                    system="You are a connectivity test. Reply with exactly: OK",
                    user="ping")
                reply = (comp.text or "").strip()[:120] or "(空回复)"
                return {"ok": True,
                        "message": f"{profile.name} 连接正常。模型回复：{reply}"}
            except Exception as e:  # noqa: BLE001
                return {"ok": False, "message": f"{profile.name} 连接失败：{e}"}
            finally:
                if saved is None:
                    os.environ.pop("EMBED_BACKEND", None)
                else:
                    os.environ["EMBED_BACKEND"] = saved


_ROOT = Path(__file__).resolve().parents[2]
STATE = State()
_bound_port = [_PORT]   # 实际监听端口（默认端口被占回退时更新）


# ---------------------------------------------------------------- HTTP
def make_handler() -> type:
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
                if not (origin.startswith(f"http://127.0.0.1:{port}") or
                        origin.startswith(f"http://localhost:{port}")):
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

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if not n:
                return {}
            if n > self.MAX_BODY:
                raise RuntimeError("请求体过大（上限 10MB）")
            raw = self.rfile.read(n)
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = raw.decode("gbk", "replace")   # GBK 控制台下的 curl 兼容
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                raise RuntimeError("请求体不是有效 JSON")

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
            u = urlparse(self.path)
            if not self._trusted():
                self._error("forbidden", 403)
                return
            try:
                if u.path == "/api/state":
                    self._json(STATE.snapshot())
                elif u.path == "/api/records":
                    qs = parse_qs(u.query)
                    self._json(STATE.records((qs.get("q") or [""])[0],
                                             (qs.get("kind") or [""])[0]))
                elif u.path == "/api/agents":
                    sts = autoconfig.detect_all()
                    self._json({"agents": sts,
                                "configured": sum(1 for s in sts if s["configured"])})
                elif u.path == "/" or not u.path.startswith("/api/"):
                    rel = "index.html" if u.path in ("", "/") else u.path
                    if rel.startswith("/assets/"):
                        self._static(_ASSETS, rel[len("/assets"):])
                    else:
                        self._static(_WEBUI, rel)
                else:
                    self._error("not found", 404)
            except Exception as e:  # noqa: BLE001
                self._error(e, 500)

        def do_POST(self):
            u = urlparse(self.path)
            if not self._trusted():
                self._error("forbidden", 403)
                return
            try:
                body = self._body()
                if u.path == "/api/start":
                    self._json(STATE.start())
                elif u.path == "/api/ask":
                    q = (body.get("question") or "").strip()
                    if not q:
                        raise RuntimeError("问题不能为空")
                    self._json(STATE.ask(q, body.get("as_of") or ""))
                elif u.path == "/api/ingest":
                    text = (body.get("text") or "").strip()
                    if not text:
                        raise RuntimeError("导入内容不能为空")
                    self._json(STATE.ingest(text))
                elif u.path == "/api/demo":
                    out = STATE.demo()
                    self._json(out)
                elif u.path == "/api/reset":
                    self._json(STATE.reset())
                elif u.path == "/api/profiles":
                    self._json(STATE.save_profile(body.get("original"),
                                                  body.get("profile") or {}))
                elif u.path == "/api/profiles/activate":
                    self._json(STATE.activate(body.get("name") or ""))
                elif u.path == "/api/profiles/delete":
                    self._json(STATE.delete_profile(body.get("name") or ""))
                elif u.path == "/api/embed":
                    self._json(STATE.set_embed(body.get("tier") or ""))
                elif u.path == "/api/test":
                    self._json(STATE.test_connection())
                elif u.path == "/api/records/delete":
                    self._json(STATE.delete_card(body.get("id") or ""))
                elif u.path == "/api/records/validity":
                    self._json(STATE.set_validity(body.get("id") or "",
                                                  bool(body.get("active"))))
                elif u.path == "/api/profiles/check":
                    self._json(STATE.check_draft(body.get("draft") or {}))
                elif u.path == "/api/profiles/models":
                    self._json(STATE.list_models(body.get("draft") or {}))
                elif u.path == "/api/status":
                    self._json(STATE.api_status())
                elif u.path == "/api/agents/connect":
                    agent = body.get("agent") or ""
                    profile = STATE.active_profile()
                    out = autoconfig.connect(agent, embed=STATE.embed_tier,
                                              env=profile.to_env())
                    self._json(out)
                elif u.path == "/api/agents/disconnect":
                    self._json(autoconfig.disconnect(body.get("agent") or ""))
                elif u.path == "/api/agents/custom":
                    path = (body.get("path") or "").strip()
                    if not path:
                        raise RuntimeError("请填写配置文件的完整路径")
                    profile = STATE.active_profile()
                    self._json(autoconfig.connect_custom(
                        path, embed=STATE.embed_tier, env=profile.to_env()))
                elif u.path == "/api/selfcheck":
                    st = STATE.snapshot()
                    self._json({"text": autoconfig.selfcheck_text(
                        llm=st.get("llm", "mock"),
                        embed=st.get("embed_tier", "none"))})
                else:
                    self._error("not found", 404)
            except Exception as e:  # noqa: BLE001
                self._error(e, 400)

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


def main() -> None:
    server = _serve()
    _bound_port[0] = server.server_address[1]
    url = f"http://127.0.0.1:{_bound_port[0]}/"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"[LMem] 桌面版服务已启动：{url}", flush=True)

    try:  # 首选：pywebview 桌面窗口（需要 requirements-desktop.txt）
        import webview  # noqa: PLC0415
        webview.create_window("LMem · 长交互式AI记忆系统", url,
                              width=1280, height=860, min_size=(1080, 760),
                              background_color="#F4F4F2")
        webview.start()
        server.shutdown()
        return
    except ImportError:
        pass
    except Exception as e:  # noqa: BLE001 - webview 初始化失败也回退浏览器
        print(f"[LMem] 桌面窗口不可用（{e}），回退浏览器")

    webbrowser.open(url)
    print(f"[LMem] 已在浏览器打开 {url}。安装 pywebview 可获得桌面窗口："
          "pip install -r requirements-desktop.txt。关闭本窗口即退出。")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
