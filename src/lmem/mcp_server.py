"""MCP (Model Context Protocol) stdio 服务 —— 供电脑 AGENT（Claude Desktop / Cursor 等）链接。

启动：
    lmem --llm mock --embed none mcp

Claude Desktop / Cursor 配置示例（claude_desktop_config.json）：
{
  "mcpServers": {
    "lmem-memory": {
      "command": "<仓库>/.venv/Scripts/python.exe",
      "args": ["-m", "lmem.mcp_server"],
      "env": {"LMEM_CONFIG": "<配置目录>/lmem.json"}
    }
  }
}
（实际接入无需手写——桌面版「接入」页或 `run.bat connect <agent>` 一键完成）

提供工具：
    add_memory(text, date?)      写入记忆（自动抽取/分层/索引；返回本次**落库**原子数
                                 与提示——抽取条数可能更高，去重/墓碑会让落库数小于抽取数；
                                 含 info/warning 与降级告警）
    search_memory(query, k?)     检索相关记忆（返回 search_id + 结构化结果，供 touch 回告）
    touch_memories(sid, ids)     引用即强化：回告实际引用的卡（LRU 白名单，限当次搜索子集）
    answer_question(question)    让记忆系统回答问题（带证据与拒答门控）
    memory_stats()               记忆库统计（含 LLM 降级状态）
    api_status()                 查询 LLM/嵌入端点可用性（限流/余额/网络分类诊断）
    delete_memory(card_id)       删除派生单卡及证据链接（保留原始会话）
    set_memory_validity(id, a)   手动失效/恢复单卡（双时间轴入口）
    forget(request, ...)         自然语言遗忘（默认 dry_run 预览；软失效可恢复）
    forget_confirm(token, ...)   确认执行遗忘计划（token/approval_hash 校验）
    restore_memory(...)          恢复被遗忘的卡（按请求 id 或卡 id，二选一）
    listen_turn(role, content)   主动监听：上报一轮对话文本（攒够用户设定轮数自动存记忆）

错误暴露约定：所有工具在 API 层失败时返回以 [API_ERROR] 开头的文本（含分类
与处置建议），agent 应原样转告用户，不要静默吞掉。
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

# 自举：独立以 `python -m lmem.mcp_server` 启动时，确保 src 与仓库根可导入
_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT / "src"), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_repo_env() -> None:
    """agent 拉起的子进程没有 .env 里的密钥——启动时补读（不覆盖已有变量）。"""
    from systems.config import load_checkout_env
    load_checkout_env(_ROOT)


class SearchWhitelist:
    """外部 search_id 白名单（design §3.3）：有界 LRU + TTL + 逐对一次 touch。

    - 最近 8 个 search_id → {ordered_ids, created_at}，TTL 1800 秒；
    - touch_memories：ids 必须为该搜索子集、去重后 ≤20；
      每个 (search_id, card_id) 只允许成功 touch 一次（重复 already_touched）；
    - 支持"搜索 A→搜索 B→综合两轮回告"：A 未过期仍有效。
    """

    def __init__(self, capacity: int = 8, ttl_s: float = 1800.0) -> None:
        self.capacity = capacity
        self.ttl_s = ttl_s
        self._entries: dict[str, dict] = {}   # 有序：最早在前
        self._lock = threading.Lock()

    def put(self, ordered_ids: list[str]) -> str:
        import secrets as _secrets
        import time as _time
        sid = "sr-" + _secrets.token_hex(8)
        with self._lock:
            self._entries[sid] = {"ids": list(ordered_ids), "created_at": _time.monotonic(),
                                  "touched": set()}
            while len(self._entries) > self.capacity:
                self._entries.pop(next(iter(self._entries)))
        return sid

    def get(self, search_id: str) -> list[str] | None:
        with self._lock:
            entry = self._get_locked(search_id)
            return list(entry["ids"]) if entry is not None else None

    def _get_locked(self, search_id: str) -> dict | None:
        import time as _time
        entry = self._entries.get(search_id)
        if entry is None:
            return None
        if _time.monotonic() - entry["created_at"] > self.ttl_s:
            del self._entries[search_id]
            return None
        return entry

    def touch(self, memory, search_id: str, card_ids: list[str]) -> dict:
        ids = list(dict.fromkeys(card_ids))[:20] if card_ids else []
        out = {"touched": 0, "already_touched": 0, "rejected": 0, "unknown": 0}
        with self._lock:
            entry = self._get_locked(search_id)
            if entry is None:
                out["rejected"] = len(ids)
                out["reason"] = "unknown_or_expired_search_id"
                return out
            allowed = set(entry["ids"])
            confirmed = entry["touched"]
            subset = [cid for cid in ids if cid in allowed]
            fresh = [cid for cid in subset if cid not in confirmed]
            out["rejected"] = len(ids) - len(subset)
            out["already_touched"] = len(subset) - len(fresh)
            if fresh:
                res = memory.store.touch(fresh)
                out["touched"] = res["touched"]
                out["unknown"] = res["unknown"]
                confirmed.update(fresh)
        return out


class LazyMemory:
    """构造失败（写锁风暴超出重试预算等）时的延迟门面。

    评审 Bug1/Bug2：MCP 首启时若记忆库被监听写入风暴长期持锁，构造抛
    DatabaseBusy；此前异常直接冒出 main() → 进程死 → zcode 判启动失败。
    这里先让 stdio 服务就绪，每次工具调用前尝试重建；未恢复前抛带
    memory_unavailable 标记的可重试错误，恢复后自动透明切回真实门面。
    """

    def __init__(self, factory, initial_error: Exception) -> None:
        self._factory = factory
        self._error = initial_error
        self._real = None
        self._closed = False
        self._lock = threading.Lock()

    def _resolve(self):
        if self._closed:
            raise RuntimeError("Memory service is closed")
        if self._real is not None:
            return self._real
        with self._lock:
            if self._closed:
                raise RuntimeError("Memory service is closed")
            if self._real is None:
                try:
                    self._real = self._factory()
                except Exception as exc:  # noqa: BLE001 - 保持可重试语义
                    self._error = exc
                    raise RuntimeError(
                        f"memory_unavailable（可重试）：初始化仍未完成 "
                        f"{type(exc).__name__}: {str(exc)[:160]}") from exc
        return self._real

    def close(self):
        # Closing an unresolved proxy must never construct a memory merely to
        # release it, especially when startup failed because the store was busy.
        with self._lock:
            if self._closed:
                return
            self._closed = True
            real = self._real
        if real is not None:
            real.close()

    def __getattr__(self, name):
        return getattr(self._resolve(), name)


def main(argv: list[str] | None = None, *, config=None) -> None:
    from lmem.runtime import RuntimeConfig
    import argparse
    parser = argparse.ArgumentParser(prog="lmem-mcp")
    parser.add_argument("--config", help="Shared JSON configuration file")
    parser.add_argument("--space", help="Memory space bound to this MCP process")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args(argv)
    _load_repo_env()
    config = config or RuntimeConfig.load({"space": args.space}, config_path=args.config)
    for diagnostic in getattr(config, "diagnostics", ()):
        print(f"[lmem config] {diagnostic}", file=sys.stderr)
    if args.selfcheck:
        # 自检：不启动 stdio 循环，仅验证记忆系统可构造、工具可注册
        import json as _json
        memory = config.create_memory()
        try:
            st = memory.stats()
            tools = ["add_memory", "search_memory", "touch_memories",
                     "answer_question", "memory_stats", "api_status",
                     "delete_memory", "purge_session", "set_memory_validity",
                     "forget", "forget_confirm", "restore_memory", "listen_turn"]
            # F3 加固：真实探一次 LLM 端点（提前暴露 429/402/模型名错），仅非 mock 时
            health = {}
            if config.protocol != "mock":
                try:
                    from systems.health import check_llm
                    c = memory.llm_choice
                    memory._model_cfg()
                    r = memory._resolved_cache
                    h = check_llm(c.protocol, r.get("base_url"), r.get("key"),
                                  r.get("model"))
                    health = h.as_dict()
                except Exception as e:  # noqa: BLE001
                    health = {"status": "probe_failed", "detail": str(e)[:80]}
            print(_json.dumps({"ok": True, "tools": tools, "cards": st["cards"],
                               "space": getattr(config, "space", "default"),
                               "llm": st["llm"], "embed": st["embed"],
                               "requested_embed": config.embed_tier,
                               "llm_health": health}, ensure_ascii=False))
            return
        finally:
            memory.close()
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        raise SystemExit('MCP 服务需要安装: pip install "lmem[mcp]"')

    # 记忆库默认落在仓库 runs/ 下（与桌面版/CLI 共享同一份记忆），
    # 不依赖 agent 启动时的当前目录；可用 LMEM_STORE 覆盖。
    default_store = getattr(config, "effective_store_path", config.store_path)
    embed_tier = config.embed_tier
    # Shared kernel handles unavailable embedding services with lexical retrieval.
    # Starting MCP never launches a GPU process or downloads an optional model.
    def _build_memory():
        return config.create_memory(embed_tier=embed_tier)

    try:
        memory = _build_memory()
    except Exception as exc:  # noqa: BLE001 - 启动期绝不让 MCP 进程死掉
        # 评审 Bug1/Bug2：全新库首启 + 监听写入风暴持锁超过重试预算时，
        # 构造会抛 DatabaseBusy。stdio 服务照常就绪（工具调用时再重试初始化），
        # 否则异常冒出 main() → zcode 判启动失败 → 僵尸进程。
        print(f"[lmem-mcp] 记忆系统初始化未完成（{type(exc).__name__}: "
              f"{str(exc)[:160]}）；服务先就绪，工具调用时自动重试",
              file=sys.stderr, flush=True)
        memory = LazyMemory(_build_memory, exc)

    try:
        _serve_mcp(memory, config, default_store, FastMCP)
    finally:
        memory.close()


def _serve_mcp(memory, config, default_store, FastMCP) -> None:
    """Register tools and run the server while main owns the kernel lifetime."""
    def _api_error_text(exc: Exception, action: str) -> str:
        """把一切"用户可通过配置解决"的失败翻译成 agent 可读、可转述的
        诊断文本（分类 + 具体配置建议）。绝不静默吞错。

        设计约定（2026-10-22 泛化）：返回前缀 [API_ERROR:分类]；
        agent 应将建议部分原样转告用户。分类覆盖：限流/余额/密钥/模型名/
        嵌入服务/配置缺失/网络/未知。
        """
        from systems.interactive import InteractiveMemory
        cls = type(exc).__name__
        msg = str(exc)
        detail = msg[:160]
        try:
            st = memory.stats()
            degraded = st.get("degraded_to", "")
        except Exception:  # noqa: BLE001 - 记忆库尚不可用时不掩盖原始错误
            degraded = ""

        def _wrap(kind: str, advice: str) -> str:
            extra = f"（已自动降级 {degraded}，本次{action}可能仍部分成功）" if degraded else ""
            return (f"[API_ERROR:{kind}] {cls}: {detail}{extra}\n"
                    f"建议（请转告用户）：{advice}")

        # 写入风暴/初始化未完成（显著优先于"未知错误"：可重试，不是配置问题）
        if ("database is locked" in msg or "DatabaseBusy" in cls
                or "memory_unavailable" in msg):
            return _wrap("写锁繁忙",
                         "记忆库正被其他进程写入（监听回填/桌面写入风暴）。"
                         "稍后重试同一操作即可；期间请勿连续重试。"
                         "若持续超过 1 分钟，检查桌面版/监听 consumer 是否在"
                         "回填大批会话。")
        # 嵌入服务类（GPU 服务未启动 / 档位不可用）
        if "嵌入服务未启动" in msg or "embed" in cls.lower():
            return _wrap("嵌入服务",
                         "两种解决方式任选：① 运行 scripts/start_embed_server.bat"
                         "（4B）或 start_embed8b_server.bat（8B）后重试；"
                         "② 告知用户改用 --embed small（CPU 降级档）或 --embed auto。")
        # 余额不足
        if "402" in msg or "balance" in msg.lower() or "Insufficient" in msg:
            return _wrap("余额不足",
                         "API 账户余额不足：请用户充值或更换 API Key（.env / 连接配置）。"
                         "期间写入会自动走备用供应商或规则兜底。")
        # 限流
        if "429" in msg or "RateLimit" in cls or "1308" in msg:
            reset = ""
            import re as _re
            m = _re.search(r"(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2})?)", msg)
            if m:
                reset = f"重置时刻约 {m.group(1)}。"
            return _wrap("限流",
                         f"端点限流中，{reset}可调用 api_status 查看实时状态；"
                         "等待重置前不要连续重试写操作，期间写入自动走备用/规则兜底。")
        # 认证
        if "401" in msg or "403" in msg or "auth" in cls.lower() or "Unauthorized" in msg:
            return _wrap("密钥无效",
                         "API Key 无效或过期：请检查 .env / 连接配置中的密钥"
                         "（支持 ENV:变量名 引用），修正后重启系统。")
        # 模型名/参数
        if "400" in msg or "model" in msg.lower()[:80] and "not" in msg.lower():
            return _wrap("模型或参数错误",
                         "模型名可能不被端点支持：请用户在新建连接时点「查询模型」"
                         "获取可用列表；不支持查询的服务可按其文档输入模型名。")
        # 未配置
        if "未配置" in msg or "not_configured" in msg or "ZHIPU_EMBED_KEY" in msg:
            return _wrap("配置缺失", str(exc)[:200] + "——请用户在 .env 中补上对应配置。")
        # 网络/连接（含可降级的 infra 族）
        if InteractiveMemory._is_infra_error(exc):
            return _wrap("限流或连接失败",
                         "调用 api_status 查看端点状态；检查网络/代理；稍后重试。"
                         "写入会自动降级（备用供应商→规则情景卡）。")
        # 未知
        return _wrap("未知错误",
                     "调用 api_status 诊断；检查输入与连接配置；"
                     "若持续出现请把上方错误信息反馈给用户/开发者。")

    mcp = FastMCP("lmem-memory")
    _whitelist = SearchWhitelist()

    # 主动监听：MCP 侧上报通道（与 hook 写同一个 spool；消费在桌面版/lmem listen）。
    # 根目录与身份都经唯一 resolver / 归一化：LMEM_AGENT 只是归组标签，不是认证。
    from lmem.listener.config import bind_shared_config, normalize_agent
    from lmem.listener.paths import resolve_listen_root
    _listen_root = (config.listen_root() if hasattr(config, "listen_root") else
                    resolve_listen_root(store_path=config.store_path))
    _listener_binding_error = ""
    if getattr(config, "config_path", None):
        try:
            bind_shared_config(_listen_root, config.config_path, space=config.space,
                               store_path=config.effective_store_path,
                               store_override=config.store_path if config.store_overridden else None)
        except Exception as exc:
            # Capture must not fall back to an unrelated legacy authorization.
            # Memory tools remain usable when the listener directory is locked
            # or unwritable, including while LazyMemory retries the database.
            _listener_binding_error = type(exc).__name__
            print(f"[lmem-mcp] 共享监听配置绑定失败（{_listener_binding_error}）；"
                  "监听上报已关闭，记忆工具仍可用", file=sys.stderr, flush=True)
    _agent_tag = normalize_agent(os.environ.get("LMEM_AGENT") or "custom")

    def record_usage(action):
        if not _listener_binding_error:
            from lmem.listener.recall import record_mcp_usage
            record_mcp_usage(_listen_root, _agent_tag, action)

    @mcp.tool()
    def listen_turn(role: str, content: str, session_id: str = "") -> str:
        """主动监听模式：上报一轮对话文本（role=user 或 assistant），按用户设定轮次自动存记忆。

        用户在桌面版「监听」页开启主动监听并允许本来源后，系统每攒够设定轮数
        （默认 5 轮）自动提取并保存长期记忆。建议每个回合按实际说话方各调用一次：
        用户提问后 role=user；你回复完成后 role=assistant。
        若本来源已安装 hook 通道（hook 在每回合原生上报同一对话），本工具会
        跳过不重复记录——同一对话只允许一个上报通道，防止双写重复入库。
        未开启监听或本来源未启用时本次不记录（返回提示，不算错误）；
        本工具必定秒回，不会阻塞对话。
        """
        from lmem.listener import fileops, spool
        from lmem.listener.config import ListenConfig
        if _listener_binding_error:
            return (f"监听配置暂不可用（{_listener_binding_error}），本次未记录。"
                    "请检查共享配置路径与监听目录权限后重启 MCP；其他记忆工具仍可使用。")
        role_n = role.strip().lower()
        if role_n not in ("user", "assistant"):
            return "[API_ERROR:参数] role 必须是 user 或 assistant。"
        # 原文完整进入 spool；容量不足由 spool 明确拒绝，不能静默截断尾部。
        cfg, _st = ListenConfig.load_with_status(_listen_root / "config.json")
        # 双通道互斥（评审 Bug3 根因）：hook 已安装且该来源开启时，hook 已在
        # 每回合原生上报同一对话；MCP 再报就是同一对话的第二份 spool。消费者
        # 侧账本虽能兜底，但源头不双写才是根治。
        if cfg.capture_allowed(_agent_tag):
            state = fileops.load_state(_listen_root / "state.json")
            meta = state.get("source_meta") if isinstance(
                state.get("source_meta"), dict) else {}
            hook_on = bool((meta.get(_agent_tag) or {}).get("hook_installed_at"))
            if hook_on:
                return ("此来源已安装 hook 通道并在每回合原生上报，本通道不重复"
                        "记录（同一对话只保留一份）。")
        result = spool.append_event_result(_listen_root, {
            "ts": spool.now_ts(), "agent": _agent_tag, "channel": "mcp",
            "session_id": (session_id or "").strip()[:64] or "mcp",
            "event": "turn", "role": role_n,
            "content": content or ""},
            wait_budget_s=spool.CHANNEL_BUDGET_S)
        if result.accepted:
            return f"已上报 1 条 {role_n} 文本。"
        if result.reason == "disabled":
            return ("监听未开启：本次未记录。可请用户在 LMem 桌面版「监听」页"
                    "打开总开关并允许本 Agent 来源。")
        if result.reason == "source_disabled":
            return ("此来源未启用：本次未记录。可请用户在 LMem 桌面版「监听」页"
                    "允许本 Agent 来源。")
        if result.reason == "config_unsupported":
            return ("监听配置为未知新版本：请先从桌面版或 CLI 完成配置迁移/升级，"
                    "本次未记录。")
        if result.reason in ("session_capacity", "inbox_capacity"):
            return ("上报被容量护栏丢弃（收件箱或单会话超容量），本次不监听；"
                    "可提醒用户检查 runs/listener/。")
        return (f"上报暂存失败（{result.reason}），本次不监听；"
                "可提醒用户稍后重试或检查 runs/listener/hook.log。")

    @mcp.tool()
    def add_memory(text: str, date: str = "", conversation_id: str = "") -> str:
        """写入一条或多条长期记忆；可用 "YYYY-MM-DD | 内容" 指定会话日期。

        仅写入本服务启动时绑定的记忆空间，memory_stats 可查看空间名。
        同一对话的多次写入可传相同 conversation_id，以补全此前的指代；不同对话使用不同值。

        返回本次**落库**原子数（atoms_added）与提示；抽取条数（atoms_extracted）
        可能更高，去重/墓碑会让落库数小于抽取数。LLM 不可用会自动降级
        （备用供应商→规则情景卡），info/warning 与降级信息都会出现在返回文本中
        ——请如实转告用户，不要重试超过一次。
        """
        try:
            out = (memory.ingest_text(text, date or None, conversation_id=conversation_id)
                   if conversation_id else memory.ingest_text(text, date or None))
        except Exception as exc:  # noqa: BLE001 - 暴露给 agent
            return _api_error_text(exc, "写入")
        if any(out.get(k, 0) for k in ("atoms_added", "note_cards_added", "rule_cards_added")):
            record_usage("write")
        msg = (f"空间 {getattr(config, 'space', 'default')}：已写入 {out['sessions']} 个会话，"
               f"落库 {out.get('atoms_added', 0)} 条记忆原子"
               f"（抽取 {out.get('atoms', 0)} 条），"
               f"记忆库现有 {out['cards']} 张卡片。")
        # §3.9 评审第 11 条：用本次 out 的局部 trace，不用 stats() 的全局值
        if out.get("degraded_to"):
            msg += f"（当前经备用供应商 {out['degraded_to']} 写入）"
        if out.get("info"):
            msg += "\n" + str(out["info"])[:400]
        if out.get("warning"):
            msg += "\n⚠ " + str(out["warning"])[:400]
        return msg

    @mcp.tool()
    def search_memory(query: str, k: int = 8, conversation_id: str = "") -> str:
        """按语义+关键词检索记忆库（当前有效记忆，排除已失效/已遗忘）。

        返回 JSON：{"search_id": "...", "results": [{id, kind, date, content, score}]}。
        开启记忆分型时，结果包含 memory_type。同一对话的查询可传入写入记忆时使用的 conversation_id。
        引用了某些条目时，请随后调用 touch_memories(search_id, [id...]) 回告
        （只传实际引用的 id，最多 20 个）——这是"引用即强化"管道的信用分配。
        search_id 30 分钟内有效，支持"搜索 A→搜索 B→综合两轮回告"。
        """
        import json as _json
        try:
            options = {"conversation_id": conversation_id} if conversation_id else {}
            rows = memory.search(query, k, **options)
        except Exception as exc:  # noqa: BLE001
            return _api_error_text(exc, "检索")
        if not rows:
            return "记忆库中没有匹配的记忆。"
        record_usage("read")
        sid = _whitelist.put([r["id"] for r in rows])
        return _json.dumps({"space": getattr(config, "space", "default"), "search_id": sid, "results": [
            {"id": r["id"], "kind": r["kind"], "date": r["date"],
             "content": r["content"], "score": r["score"],
             **({"memory_type": r["memory_type"]} if "memory_type" in r else {})} for r in rows
        ]}, ensure_ascii=False)

    @mcp.tool()
    def touch_memories(search_id: str, card_ids: list[str]) -> str:
        """引用即强化：回告刚才 search_memory 结果中实际被引用的卡 id。

        规则（防滥用）：card_ids 必须是该 search_id 结果的子集、去重后至多 20 个；
        每个 (search_id, card_id) 只允许成功 touch 一次，重复返回 already_touched；
        search_id 未知/过期（30 分钟）拒绝。跨搜索 id、未知 id 分项回报。
        """
        try:
            out = _whitelist.touch(memory, search_id, card_ids)
        except Exception as exc:  # noqa: BLE001
            return _api_error_text(exc, "强化回告")
        return (f"已强化 {out['touched']} 张卡（access_count+1、last_accessed 更新）；"
                f"already_touched={out['already_touched']}，rejected={out['rejected']}，"
                f"unknown_id={out['unknown']}。")

    @mcp.tool()
    def forget(request: str, request_type: str = "factual",
               dry_run: bool = True) -> str:
        """自然语言遗忘：按请求定位记忆并软失效（不物理删除、可恢复）。

        默认 dry_run=true 只返回预览（候选卡+证据跨度+token）；确认后用
        forget_confirm 执行。request_type ∈ factual|temporal|replacement。
        返回 status：dry_run/needs_confirmation（带 token，5 分钟内确认，最多 3 次）、
        no_match、already_forgotten、broad_request（范围过宽，请改窄）。
        """
        import json as _json
        try:
            out = memory.forget(request, request_type, dry_run=dry_run)
        except Exception as exc:  # noqa: BLE001
            return _api_error_text(exc, "遗忘预览")
        return _json.dumps(out, ensure_ascii=False, default=str)

    @mcp.tool()
    def forget_confirm(token: str, approved_ids: list[str] | None = None,
                       approval_hash: str = "") -> str:
        """确认执行遗忘计划。approved_ids 可取消子集（必须是预览 selected 的子集）；
        approval_hash 传预览返回值以防漂移。过期/重用/越界均拒绝。"""
        import json as _json
        try:
            out = memory.forget_confirm(token, approved_ids,
                                        approval_hash or None)
        except Exception as exc:  # noqa: BLE001
            return _api_error_text(exc, "遗忘执行")
        return _json.dumps(out, ensure_ascii=False, default=str)

    @mcp.tool()
    def restore_memory(request_id: str = "", card_id: str = "") -> str:
        """恢复被遗忘的记忆：request_id 与 card_id 恰传一个（双空/双给均拒绝）。
        只清除遗忘标记（可及性恢复），不改动事实时间轴。"""
        try:
            out = memory.restore_forget(request_id=request_id or None,
                                        card_id=card_id or None)
        except Exception as exc:  # noqa: BLE001
            return _api_error_text(exc, "恢复")
        if out["status"] == "restored":
            return f"已恢复 {len(out['restored'])} 张卡（request {out['request_id']}）。"
        return f"恢复未执行：{out['status']}（{out.get('reason_code', '')}）"

    @mcp.tool()
    def answer_question(question: str, as_of: str = "", valid_at: str = "", known_at: str = "",
                        conversation_id: str = "") -> str:
        """回答记忆问题。valid_at 指事实日期，known_at 指知识截止日。as_of 为兼容参数。

        开启记忆分型时，同一对话的问题可传入写入记忆时使用的 conversation_id。
        """
        try:
            options = {k: v for k, v in (("valid_at", valid_at), ("known_at", known_at),
                                        ("conversation_id", conversation_id)) if v}
            out = memory.answer(question, as_of or None, **options)
        except Exception as exc:  # noqa: BLE001
            return _api_error_text(exc, "回答")
        if out.get("evidence"):
            record_usage("read")
        head = f"答：{out['answer']}"
        for item in out.get("claim_citations", []):
            refs = ", ".join(f"[{i}] {out['evidence'][i-1]['id']}" for i in item["citations"])
            head += f"\n{item['claim']} — {refs}"
        # §3.9 第 5 条：只在本次确有生成（generated=True）且生成走了备用时
        # 追加该行；拒答/早退一律省略，不回落 stats()（旧降级不得冒充本次生成）
        if out.get("generated") and out.get("degraded_to"):
            head += f"\n（经备用供应商 {out['degraded_to']} 生成）"
        return head

    @mcp.tool()
    def memory_stats() -> str:
        """返回当前固定记忆空间及统计；工具调用不能切换空间。"""
        st = memory.stats()
        out = (f"空间 {st.get('space', 'default')} · "
               f"{'持久存储' if st.get('persistent', True) else '临时内存，退出即丢失'}；"
               f"卡片 {st['cards']} 张（active {st['active']}），"
               f"llm={st['llm']}，embed={st['embed']}")
        if st.get("llm_status") and st["llm_status"] != "ok":
            out += f"，llm_status={st['llm_status'][:80]}"
        if st.get("degraded_to"):
            out += f"，degraded_to={st['degraded_to']}"
        return out

    @mcp.tool()
    def delete_memory(card_id: str) -> str:
        """删除指定 id 的记忆卡（id 可从 search_memory 返回或 memory_stats 查询获得）。

        只删除派生卡及其证据链接，原始会话仍保留。纠错可用本工具；用户要求
        忘记事实时使用 forget，删除原文及依赖记录时先预览 purge_session。
        """
        try:
            ok = memory.delete_card(card_id)
        except Exception as exc:  # noqa: BLE001
            return _api_error_text(exc, "删除")
        return (f"已删除记忆卡 {card_id}；原始会话仍保留。" if ok
                else f"未找到 id 为 {card_id} 的记忆卡。")

    @mcp.tool()
    def purge_session(session_id: str, execute: bool = False) -> str:
        """Preview source-session deletion by default. After reviewing the preview,
        execute=true permanently removes its original text and derived records.
        This also removes cross-session cards that depend on the deleted source.
        """
        if not isinstance(execute, bool):
            return "execute must be a boolean"
        try:
            out = memory.purge_session(session_id, preview=not execute)
            import json
            return json.dumps(out, ensure_ascii=False)
        except Exception as exc:
            return _api_error_text(exc, "purge")

    @mcp.tool()
    def set_memory_validity(card_id: str, active: bool) -> str:
        """手动失效（active=false，保留历史可 as-of 查询）或恢复一张记忆卡。

        用户说"这件事已经不对了/不再是事实"时优先用失效而非删除——历史仍可追溯。
        """
        try:
            ok = memory.set_card_validity(card_id, active)
        except Exception as exc:  # noqa: BLE001
            return _api_error_text(exc, "失效/恢复")
        return (f"记忆卡 {card_id} 已{'恢复为生效' if active else '标记为失效（历史保留）'}。"
                if ok else f"未找到 id 为 {card_id} 的记忆卡。")

    @mcp.tool()
    def api_status() -> str:
        """查询 LLM/嵌入 API 可用性：限流(429, 含重置时刻)/余额不足(402)/密钥无效/
        网络不通/正常 分类诊断，并报告备用供应商是否可用。

        建议在收到任何 [API_ERROR] 后、以及每个长会话开始时调用一次；
        限流未重置前不要反复重试写操作。
        """
        try:
            r = memory.api_health()
        except Exception as exc:  # noqa: BLE001
            return _api_error_text(exc, "健康检查")
        lines = [f"LLM：{r['llm_summary']}",
                 f"备用模型：{'已配置' if r['fallback']['available'] else '未配置'}；离线规则始终可用"]
        if r.get("embed_summary"):
            lines.append(f"嵌入：{r['embed_summary']}")
        st = memory.stats()
        if st.get("degraded_to"):
            lines.append(f"当前实际使用：{st['degraded_to']}（熔断窗口内）")
        tip = {"rate_limited": "限流中：请等待重置时刻后再写入，期间写入将自动走备用或规则兜底。",
               "insufficient_balance": "余额不足：请用户充值或更换 API Key。",
               "auth_error": "密钥无效：请检查 .env 中的 Key。",
               "network_error": "网络不通：检查代理/防火墙；写入将自动降级。",
               "model_error": "模型名错误：检查 --llm-model / .env 配置。",
               "not_configured": "连接配置不完整：可先用离线规则保存和检索记忆。"}.get(
                   r["llm"]["status"], "")
        if tip:
            lines.append(f"处置建议：{tip}")
        return "\n".join(lines)

    consumer = lookup = None
    if (not _listener_binding_error and _agent_tag in ("codex", "claude-code")
            and os.environ.get("LMEM_ASSISTANT_AUTOMATIC") == "1"
            and os.environ.get("LMEM_ONBOARD_PROBE") != "1"):
        from lmem.listener.service import ListenerService
        candidate = ListenerService(_listen_root, ingest_fn=lambda s: memory.ingest_session(s))
        if candidate.config.capture_allowed(_agent_tag):
            # One heartbeat per process. The desktop and other assistant sessions share
            # the queue's reservations, so a turn is still ingested just once.
            candidate.start_background()
            consumer = candidate
            try:
                from lmem.listener.host_lookup import start_lookup
                lookup = start_lookup(_listen_root, _agent_tag, lambda q: memory.recall_for_host(q))
            except (OSError, ImportError):
                # Isolated lookup remains available where loopback is restricted.
                pass
    try:
        mcp.run(transport="stdio")
    finally:
        if lookup is not None:
            lookup.close()
        if consumer is not None:
            # Short noninteractive sessions may close stdio before the first poll.
            # A later consumer can also finish events queued just after disconnect.
            try:
                consumer.poll()
            finally:
                consumer.stop_background()


if __name__ == "__main__":
    main()
