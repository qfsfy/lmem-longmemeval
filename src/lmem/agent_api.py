"""REST API —— 供外部 AGENT（电脑代理/自动化脚本）链接记忆系统。

启动：
    lmem api --port 8000          # 或 lmem serve --api --api-port 8000 同进程并行

端点（均返回 JSON）：
    GET  /health                  存活检查
    GET  /stats                   记忆库统计（卡片数/分型/后端/嵌入档位）
    POST /memory/add              {"text": "...", "date": "YYYY-MM-DD"?}   写入记忆
    POST /memory/search           {"query": "...", "k": 8}                  检索记忆
    POST /chat                    {"question": "...", "as_of": "YYYY-MM-DD"?} 问 memory 系统
    POST /reset                   {}                                        清空记忆库

鉴权：默认监听 127.0.0.1；非回环监听要求设置 LMEM_API_TOKEN。
    配置令牌后，受保护端点要求 Authorization: Bearer <token>。
"""

from __future__ import annotations

import hmac
import os
from ipaddress import ip_address
from typing import Optional


def is_loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def create_app(memory, *, owns_memory: bool = False, host: str | None = None,
               port: int | None = None) -> "FastAPI":  # noqa: F821
    from fastapi import FastAPI, Header, HTTPException
    from lmem.mcp_server import SearchWhitelist

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            if owns_memory:
                memory.close()

    app = FastAPI(lifespan=lifespan, title="LMem Memory API",
                  description="长交互式AI记忆系统 —— AGENT 接入端点",
                  version="1.0.0")
    token = os.environ.get("LMEM_API_TOKEN", "").strip()
    local = host is None or is_loopback_host(host)
    if not local and not token:
        raise ValueError("Non-loopback REST requires LMEM_API_TOKEN.")
    port = port if port is not None else os.environ.get("LMEM_API_PORT", "8000")
    authorities = {"127.0.0.1", "localhost", "[::1]"}
    wildcard_bind = host in {"0.0.0.0", "::"}
    if host is not None and not wildcard_bind:
        authorities.add(f"[{host.lower()}]" if ":" in host else host.lower())
    allowed_hosts = {f"{authority}:{port}" for authority in authorities}
    if str(port) == "80":
        allowed_hosts.update(authorities)
    if host is None:
        allowed_hosts.add("testserver")
    expected_auth = f"Bearer {token}".encode()
    _whitelist = SearchWhitelist()

    @app.middleware("http")
    async def _request_guard(request, call_next):
        from fastapi.responses import JSONResponse
        authority = (request.headers.get("host") or "").lower()
        if not wildcard_bind and authority not in allowed_hosts:
            return JSONResponse(status_code=403, content={"detail": "forbidden host"})
        origin = request.headers.get("origin")
        if origin and origin.lower() != f"{request.url.scheme}://{authority}":
            return JSONResponse(status_code=403, content={"detail": "forbidden origin"})
        scope_fields = {"space", "namespace", "tenant_id"}
        selectors = scope_fields.intersection(request.query_params)
        if request.method in {"POST", "PUT", "PATCH"}:
            try:
                payload = await request.json()
            except ValueError:
                payload = None  # Normal request validation reports invalid JSON.
            if isinstance(payload, dict):
                selectors |= scope_fields.intersection(payload)
        if selectors:
            return JSONResponse(status_code=422, content={
                "detail": "This service is bound to one memory space. Select a space at startup, "
                          "not in individual requests."})
        response = await call_next(request)
        response.headers["X-LMem-Space"] = getattr(memory, "space", "default")
        return response

    def _auth(authorization: str | None) -> None:
        if token and not hmac.compare_digest((authorization or "").encode(), expected_auth):
            raise HTTPException(status_code=401, detail="invalid token")

    def _string(payload: dict, field: str, default: str = "") -> str:
        value = payload.get(field, default)
        if value is None:
            return default
        if not isinstance(value, str):
            raise HTTPException(status_code=422, detail=f"{field} must be a string")
        return value

    def _boolean(payload: dict, field: str, default: bool) -> bool:
        value = payload.get(field, default)
        if not isinstance(value, bool):
            raise HTTPException(status_code=422, detail=f"{field} must be a boolean")
        return value

    def _string_list(payload: dict, field: str) -> list[str] | None:
        value = payload.get(field)
        if value is not None and (
            not isinstance(value, list) or any(not isinstance(item, str) for item in value)
        ):
            raise HTTPException(status_code=422, detail=f"{field} must be an array of strings")
        return value

    def _conversation_options(payload: dict) -> dict[str, str]:
        conversation_id = _string(payload, "conversation_id")
        return {"conversation_id": conversation_id} if conversation_id else {}

    @app.get("/health")
    def health():
        out = {"status": "ok", "service": "lmem-memory"}
        st = memory.stats()
        out["space"] = st.get("space", "default")
        out["persistent"] = st.get("persistent", True)
        if st.get("llm_status") and st["llm_status"] != "ok":
            out["llm_status"] = st["llm_status"]
        if st.get("degraded_to"):
            out["degraded_to"] = st["degraded_to"]
        return out

    @app.get("/api-status")
    def api_status(authorization: Optional[str] = Header(default=None)):
        """API 可用性详报（限流/余额/密钥/网络分类 + 降级链）。与其余端点同口径鉴权。"""
        _auth(authorization)
        return memory.api_health()

    @app.get("/stats")
    def stats(authorization: Optional[str] = Header(default=None)):
        _auth(authorization)
        return memory.stats()

    @app.post("/memory/add")
    def memory_add(payload: dict, authorization: Optional[str] = Header(default=None)):
        _auth(authorization)
        text = _string(payload, "text")
        if not text.strip():
            raise HTTPException(status_code=400, detail="text is required")
        date = _string(payload, "date") or None
        conversation = _conversation_options(payload)
        return memory.ingest_text(text, date, **conversation)

    @app.post("/memory/search")
    def memory_search(payload: dict, authorization: Optional[str] = Header(default=None)):
        """Search memory with optional conversation context for typed retrieval."""
        _auth(authorization)
        q = _string(payload, "query").strip()
        if not q:
            raise HTTPException(status_code=400, detail="query is required")
        try:   # D6 修复：k 非数值返回 422 而非 500
            k = int(payload.get("k", 8))
        except (TypeError, ValueError):
            raise HTTPException(status_code=422, detail="k must be an integer")
        rows = memory.search(q, k, **_conversation_options(payload))
        sid = _whitelist.put([r["id"] for r in rows])
        return {"query": q, "search_id": sid, "results": rows}

    @app.post("/memory/touch")
    def memory_touch(payload: dict, authorization: Optional[str] = Header(default=None)):
        """引用即强化（REST 同口径）：回告 search_id 结果中实际引用的卡。"""
        _auth(authorization)
        sid = _string(payload, "search_id").strip()
        ids = _string_list(payload, "card_ids") or []
        if not sid:
            raise HTTPException(status_code=400, detail="search_id 与 card_ids 列表必填")
        return _whitelist.touch(memory, sid, ids)

    @app.post("/memory/forget")
    def memory_forget(payload: dict, authorization: Optional[str] = Header(default=None)):
        """自然语言遗忘（默认 dry_run 预览优先）。"""
        _auth(authorization)
        req = _string(payload, "request").strip()
        if not req:
            raise HTTPException(status_code=400, detail="request is required")
        request_type = _string(payload, "request_type", "factual")
        dry_run = _boolean(payload, "dry_run", True)
        return memory.forget(req, request_type, dry_run=dry_run)

    @app.post("/memory/forget/confirm")
    def memory_forget_confirm(payload: dict,
                              authorization: Optional[str] = Header(default=None)):
        _auth(authorization)
        token = _string(payload, "token").strip()
        if not token:
            raise HTTPException(status_code=400, detail="token is required")
        approved_ids = _string_list(payload, "approved_ids")
        approval_hash = _string(payload, "approval_hash") or None
        return memory.forget_confirm(token, approved_ids, approval_hash)

    @app.post("/memory/restore")
    def memory_restore(payload: dict, authorization: Optional[str] = Header(default=None)):
        """恢复遗忘（request_id XOR card_id）。"""
        _auth(authorization)
        rid = _string(payload, "request_id") or None
        cid = _string(payload, "card_id") or None
        if (rid is None) == (cid is None):
            raise HTTPException(status_code=400,
                                detail="request_id 与 card_id 恰传一个")
        return memory.restore_forget(request_id=rid, card_id=cid)

    @app.post("/chat")
    def chat(payload: dict, authorization: Optional[str] = Header(default=None)):
        """Answer with optional conversation context for typed retrieval."""
        _auth(authorization)
        q = _string(payload, "question").strip()
        if not q:
            raise HTTPException(status_code=400, detail="question is required")
        axes = {key: value for key in ("valid_at", "known_at")
                if (value := _string(payload, key))}
        as_of = _string(payload, "as_of") or None
        conversation = _conversation_options(payload)
        try:
            return memory.answer(q, as_of, **axes, **conversation)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/memory/delete")
    def memory_delete(payload: dict, authorization: Optional[str] = Header(default=None)):
        _auth(authorization)
        cid = _string(payload, "id").strip()
        if not cid:
            raise HTTPException(status_code=400, detail="id is required")
        return {"ok": memory.delete_card(cid), "source_retained": True,
                "note": "Only the derived card is removed; use /memory/purge-session for source deletion."}

    @app.post("/memory/purge-session")
    def memory_purge_session(payload: dict, authorization: Optional[str] = Header(default=None)):
        """Preview a source purge; execute=true explicitly removes source and derived data."""
        _auth(authorization)
        sid = _string(payload, "session_id").strip()
        if not sid:
            raise HTTPException(status_code=400, detail="session_id is required")
        execute = _boolean(payload, "execute", False)
        return memory.purge_session(sid, preview=not execute)

    @app.post("/memory/validity")
    def memory_validity(payload: dict, authorization: Optional[str] = Header(default=None)):
        _auth(authorization)
        cid = _string(payload, "id").strip()
        if not cid:
            raise HTTPException(status_code=400, detail="id is required")
        active = _boolean(payload, "active", True)
        return {"ok": memory.set_card_validity(cid, active)}

    @app.post("/reset")
    def reset(payload: dict, authorization: Optional[str] = Header(default=None)):
        _auth(authorization)
        memory.reset()
        return {"status": "cleared"}

    return app


def create_server(memory, host: str = "127.0.0.1", port: int = 8000):
    import uvicorn
    app = create_app(memory, host=host, port=port)
    return uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))


def run_api(memory, host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run a server borrowing its memory; the calling owner controls cleanup."""
    create_server(memory, host, port).run()
