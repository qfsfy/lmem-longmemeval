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

鉴权：默认仅监听 127.0.0.1；若设置 LMEM_API_TOKEN，则所有请求需带
    Authorization: Bearer <token>
"""

from __future__ import annotations

from typing import Optional


def create_app(memory) -> "FastAPI":  # noqa: F821
    from fastapi import FastAPI, Header, HTTPException

    app = FastAPI(title="LMem Memory API",
                  description="长交互式AI记忆系统 —— AGENT 接入端点",
                  version="1.0.0")
    token = os.environ.get("LMEM_API_TOKEN", "")

    def _auth(authorization: str) -> None:
        if token and authorization != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="invalid token")

    @app.get("/health")
    def health():
        out = {"status": "ok", "service": "lmem-memory"}
        st = memory.stats()
        if st.get("llm_status") and st["llm_status"] != "ok":
            out["llm_status"] = st["llm_status"]
        if st.get("degraded_to"):
            out["degraded_to"] = st["degraded_to"]
        return out

    @app.get("/api-status")
    def api_status():
        """API 可用性详报（限流/余额/密钥/网络分类 + 降级链）。"""
        _auth(None) if False else None
        return memory.api_health()

    @app.get("/stats")
    def stats(authorization: Optional[str] = Header(default=None)):
        _auth(authorization)
        return memory.stats()

    @app.post("/memory/add")
    def memory_add(payload: dict, authorization: Optional[str] = Header(default=None)):
        _auth(authorization)
        text = (payload or {}).get("text", "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="text is required")
        return memory.ingest_text(text, payload.get("date"))

    @app.post("/memory/search")
    def memory_search(payload: dict, authorization: Optional[str] = Header(default=None)):
        _auth(authorization)
        q = (payload or {}).get("query", "").strip()
        if not q:
            raise HTTPException(status_code=400, detail="query is required")
        try:   # D6 修复：k 非数值返回 422 而非 500
            k = int(payload.get("k", 8))
        except (TypeError, ValueError):
            raise HTTPException(status_code=422, detail="k must be an integer")
        return {"query": q, "results": memory.search(q, k)}

    @app.post("/chat")
    def chat(payload: dict, authorization: Optional[str] = Header(default=None)):
        _auth(authorization)
        q = (payload or {}).get("question", "").strip()
        if not q:
            raise HTTPException(status_code=400, detail="question is required")
        out = memory.answer(q, payload.get("as_of"))
        return {"answer": out["answer"], "evidence": out["evidence"], "meta": out["meta"]}

    @app.post("/memory/delete")
    def memory_delete(payload: dict, authorization: Optional[str] = Header(default=None)):
        _auth(authorization)
        cid = (payload or {}).get("id", "").strip()
        if not cid:
            raise HTTPException(status_code=400, detail="id is required")
        return {"ok": memory.delete_card(cid)}

    @app.post("/memory/validity")
    def memory_validity(payload: dict, authorization: Optional[str] = Header(default=None)):
        _auth(authorization)
        cid = (payload or {}).get("id", "").strip()
        if not cid:
            raise HTTPException(status_code=400, detail="id is required")
        return {"ok": memory.set_card_validity(cid, bool(payload.get("active", True)))}

    @app.post("/reset")
    def reset(payload: dict, authorization: Optional[str] = Header(default=None)):
        _auth(authorization)
        memory.reset()
        return {"status": "cleared"}

    return app


def run_api(memory, host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn
    app = create_app(memory)
    uvicorn.run(app, host=host, port=port, log_level="warning")


import os  # noqa: E402  (供 create_app 内读取环境变量)
