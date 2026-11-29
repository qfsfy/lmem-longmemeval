"""lmem 命令行入口（argparse 版，规范协议与嵌入档位的启动方式）。

用法总览：
    lmem [全局参数] <命令> [命令参数]

全局参数：
    --llm {mock,openai,anthropic}   LLM 协议（默认 mock 离线规则）
    --llm-model M                   指定服务返回的模型名
    --llm-url URL                   指定服务 Base URL
    --api-key KEY | ENV:NAME        覆盖密钥（可用 ENV:VARNAME 引用环境变量）
    --embed {none,openai,...}        嵌入方式（默认 none；旧档位保留兼容）
    --embed-url URL                 通用嵌入服务地址
    --embed-model M                 嵌入模型名
    --embed-api-key KEY | ENV:NAME   嵌入密钥（无鉴权服务可留空）
    --store PATH                    记忆库文件（优先于 LMEM_STORE 和共享默认路径）

示例：
    lmem demo                                   # 无 API 离线演示
    lmem --llm openai chat                      # OpenAI 兼容协议对话
    lmem --llm anthropic --llm-model claude-sonnet-4-20250514 chat
    lmem --embed qwen4b serve --api             # Web GUI + REST（GPU 嵌入）
    lmem --llm mock mcp                         # MCP stdio（供电脑 AGENT 接入）
    lmem eval -- --system v5 --backend zhipu    # 透传评测驱动
"""

from __future__ import annotations

import argparse
import json
import os
import time
import sys
from pathlib import Path

# ---------------------------------------------------------------- 参数解析

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lmem",
                                description="长交互式AI记忆系统 —— CLI / Web GUI / AGENT 接入",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__.split("用法总览：")[-1])
    p.add_argument("--llm", choices=["mock", "openai", "anthropic"], default=None,
                   help="LLM 协议：mock=无API离线；openai=OpenAI兼容(智谱/DeepSeek)；anthropic=Messages协议")
    p.add_argument("--llm-model", default=None, help="覆盖模型名")
    p.add_argument("--llm-url", default=None, help="覆盖端点 base url")
    p.add_argument("--api-key", default=None,
                   help="密钥明文，或 ENV:VARNAME 引用环境变量")
    p.add_argument("--embed",
                   choices=["openai", "qwen4b", "qwen8b", "small", "auto", "none", "zhipu", "onnx", "onnx_sub"],
                   default=None,
                   help="文本嵌入：默认 none=纯词法；openai=兼容嵌入 API；旧档位保留兼容")
    p.add_argument("--embed-url", default=None, help="嵌入服务 Base URL")
    p.add_argument("--embed-model", default=None, help="嵌入模型名")
    p.add_argument("--embed-api-key", default=None, help="嵌入密钥或 ENV:VARNAME")
    p.add_argument("--store", default=None,
                   help="记忆库文件路径（默认锚定仓库根，防 cwd 漂移分库）")
    p.add_argument("--version", action="store_true", help="打印版本")
    p.add_argument("--config", default=None, help="CLI、桌面与 MCP 共用的 JSON 配置文件")
    p.add_argument("--space", default=None, help="本次运行绑定的记忆空间，例如 personal 或 work")
    sub = p.add_subparsers(dest="cmd")

    cfg = sub.add_parser("config", help="管理共享 JSON 配置（默认隐藏密钥）")
    cfg.add_argument("--config", default=argparse.SUPPRESS)
    operations = cfg.add_subparsers(dest="config_action", required=True)
    operations.add_parser("init", help="创建默认配置或迁移已有桌面配置")
    repair = operations.add_parser("repair", help="备份损坏配置并恢复离线默认")
    repair.add_argument("--force", action="store_true", help="确认先备份，再替换损坏的文档")
    show = operations.add_parser("show", help="显示有效配置")
    show.add_argument("--show-secrets", action="store_true")
    operations.add_parser("validate", help="验证配置并报告错误")
    schema = operations.add_parser("schema", help="输出 JSON Schema")
    schema.add_argument("--output", type=Path)
    imp = operations.add_parser("import", help="验证并导入 JSON 文档")
    imp.add_argument("file", type=Path)
    exp = operations.add_parser("export", help="导出配置，默认隐藏密钥")
    exp.add_argument("file", nargs="?", type=Path)
    exp.add_argument("--show-secrets", action="store_true")
    setting = operations.add_parser("set", help="设置字段，例如 resilience.llm_timeout_s 10")
    setting.add_argument("key")
    setting.add_argument("value", help="JSON 值，字符串需要 JSON 双引号")

    sp = sub.add_parser("serve", help="启动 Web GUI（含 REST AGENT 端点）")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=7860)
    sp.add_argument("--api", dest="api", action="store_true", default=True,
                    help="并行启动 REST AGENT 端点（默认开）")
    sp.add_argument("--no-api", dest="api", action="store_false")
    sp.add_argument("--api-port", type=int, default=8000)
    sp.add_argument("--share", action="store_true", help="创建 gradio 公网临时链接")

    ap = sub.add_parser("api", help="仅启动 REST AGENT 端点（无 GUI）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)

    chat = sub.add_parser("chat", help="命令行多轮对话（REPL）")
    chat.add_argument("--conversation-id", default="", help="关联同一对话中的记忆写入和提问")
    chat.add_argument("--as-of", help="使用兼容日期查询（YYYY-MM-DD）")
    chat.add_argument("--valid-at", help="要查询的事实发生日期（YYYY-MM-DD）")
    chat.add_argument("--known-at", help="只使用截至此日已知的信息（YYYY-MM-DD）")
    ingest = sub.add_parser("ingest", help="导入记忆文本（文本参数、文件或标准输入）")
    ingest.add_argument("text", nargs="?", help="要导入的文本；省略时读取标准输入")
    ingest.add_argument("--file", type=Path, help="读取 UTF-8 文本文件")
    ingest.add_argument("--date", default=None, help="默认会话日期 YYYY-MM-DD")
    ingest.add_argument("--conversation-id", default="", help="关联同一对话中的多次记忆写入")
    purge = sub.add_parser("purge-session", help="Preview or permanently purge one source session")
    purge.add_argument("session_id")
    purge.add_argument("--execute", action="store_true", help="Execute the irreversible purge; default is preview")
    sub.add_parser("mcp", help="MCP stdio 服务（供电脑 AGENT 链接）")
    sub.add_parser("demo", help="载入示例记忆并演示问答（无需任何 API）")
    lp = sub.add_parser("listen",
                        help="主动监听守护：消费 agent 对话事件，每 N 轮自动存记忆（无头模式，桌面版无需运行）")
    lp.add_argument("--interval", type=float, default=None,
                    help="轮询间隔秒（默认读 runs/listener/config.json）")
    lp.add_argument("--enable", action="store_true",
                    help="顺带开启主动监听总开关（等同桌面版打开开关）")
    lp.add_argument("--once", action="store_true", help="只消费一轮即退出（调试）")

    ep = sub.add_parser("eval", help="历史版本 LongMemEval 评测；比赛派生模式见 scripts/benchmark_product_oracle.py")
    ep.add_argument("args", nargs=argparse.REMAINDER, help="例如 -- --system v5 --backend zhipu")

    jp = sub.add_parser("judge", help="官方口径判分")
    jp.add_argument("hyp_file")
    jp.add_argument("--ref", default="data/longmemeval/longmemeval_oracle.json")

    sub.add_parser("probe", help="探测 LLM/嵌入端点连通性")
    sub.add_parser("spaces", help="列出本地记忆空间与本次运行绑定的空间")
    cp = sub.add_parser("connect", help="一键把记忆系统接入电脑 AGENT（Claude Code / Codex / Cursor 等 7 种）")
    cp.add_argument("agent",
                    choices=["claude-code", "claude-desktop", "cursor", "codex",
                             "opencode", "trae", "zcode", "all", "status"],
                    help="目标 AGENT；all=全部接入；status=只查看状态")
    cp.add_argument("--remove", action="store_true", help="移除接入（保留备份）")
    cp.add_argument("--llm", dest="mcp_llm", default=None, help="写入 MCP 环境的 LLM 协议")
    cp.add_argument("--embed", dest="mcp_embed", default=None, help="写入 MCP 环境的嵌入档位")
    return p


# ---------------------------------------------------------------- 组装

def runtime_config(args):
    from lmem.runtime import RuntimeConfig
    config = RuntimeConfig.load({
        "protocol": args.llm, "model": args.llm_model,
        "base_url": args.llm_url, "api_key": args.api_key,
        "embed_tier": args.embed,
        "embed_url": args.embed_url,
        "embed_model": getattr(args, "embed_model", None),
        "embed_api_key": getattr(args, "embed_api_key", None),
        "store_path": args.store,
        "space": getattr(args, "space", None),
    }, config_path=getattr(args, "config", None))
    args.store, args.embed = config.store_path, config.embed_tier
    for diagnostic in config.diagnostics:
        print(f"[lmem config] {diagnostic}", file=sys.stderr)
    return config


def make_memory(args):
    return runtime_config(args).create_memory()


def _load_env_file() -> None:
    """读 CWD 和应用根的 .env，不覆盖已设置的环境变量。"""
    from systems.config import load_env
    load_env(".env")
    load_env(Path(__file__).resolve().parents[2] / ".env")


# ---------------------------------------------------------------- 命令

def cmd_config(args) -> int:
    """All configuration edits validate the complete document before atomic save."""
    from lmem import settings
    try:
        if args.config_action == "schema":
            content = json.dumps(settings.schema_document(), ensure_ascii=False, indent=2) + "\n"
            if args.output:
                if args.output.resolve() == settings.config_path(args.config).resolve():
                    raise ValueError("Schema 输出不能覆盖正在使用的配置")
                args.output.write_text(content, encoding="utf-8")
            else:
                print(content, end="")
            return 0
        _load_env_file()
        loaded = settings.load_document(path=args.config)
        for diagnostic in loaded.diagnostics:
            print(f"[lmem config] {diagnostic}", file=sys.stderr)
        if args.config_action == "repair":
            if not args.force:
                raise ValueError("修复需显式 --force；操作会备份原文件并恢复离线默认")
            if loaded.valid:
                raise ValueError("配置有效，无需修复")
            repaired = settings.save_document(loaded.document, path=loaded.path,
                                               expected_revision=loaded.revision, force=True)
            for diagnostic in repaired.diagnostics:
                print(f"[lmem config] {diagnostic}", file=sys.stderr)
            print(f"配置已修复：{loaded.path}")
            return 0
        if not loaded.valid:
            print("配置未通过验证；原文件保持不变。", file=sys.stderr)
            return 1
        action = args.config_action
        if action == "validate":
            settings.validate_document(loaded.document)
            print(f"配置有效：{loaded.path} ({loaded.source})")
            return 0
        if action in ("show", "export"):
            document = (loaded.document if args.show_secrets else
                        settings.redact_document(loaded.document))
            content = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
            output = getattr(args, "file", None)
            if output:
                if output.resolve() == loaded.path.resolve():
                    raise ValueError("导出文件不能覆盖正在使用的配置，请使用 config set 或 import")
                output.write_text(content, encoding="utf-8")
            else:
                print(content, end="")
            return 0
        document = loaded.document
        if action == "init":
            if loaded.file_exists:
                raise ValueError("配置文件已存在；使用 config set 或 import 修改")
        elif action == "import":
            document = settings.parse_document(args.file.read_text(encoding="utf-8-sig"))
            document = settings.merge_redacted(document, loaded.document)
        elif action == "set":
            value = json.loads(args.value)
            parts = args.key.split(".")
            node = document
            for part in parts[:-1]:
                node = node[int(part)] if isinstance(node, list) else node[part]
            last = int(parts[-1]) if isinstance(node, list) else parts[-1]
            node[last] = value
        settings.save_document(document, path=loaded.path, expected_revision=loaded.revision)
        print(f"配置已保存：{loaded.path}")
        return 0
    except (settings.ConfigError, ValueError, OSError, KeyError, IndexError, TypeError) as exc:
        print(f"配置操作失败：{exc}", file=sys.stderr)
        return 1

def cmd_serve(args) -> int:
    _load_env_file()
    memory = make_memory(args)
    server = thread = None
    try:
        st = memory.stats()
        print(f"[lmem] space={memory.space} llm={st['llm']}  embed={st['embed']}  store={memory.store.path}")
        if args.api:
            import threading
            from lmem.agent_api import create_server
            server = create_server(memory, "127.0.0.1", args.api_port)
            thread = threading.Thread(target=server.run, daemon=True, name="lmem-rest")
            thread.start()
            print(f"[lmem] REST: http://127.0.0.1:{args.api_port}/docs")
        from lmem.ui.app import launch
        launch(memory, host=args.host, port=args.port, share=args.share,
               api_port=args.api_port if args.api else None)
        return 0
    finally:
        if server is not None:
            server.should_exit = True
        if thread is not None:
            thread.join(timeout=5)
            if thread.is_alive():
                # Keep borrowed memory alive until outstanding HTTP work stops.
                import threading
                def close_after_server():
                    thread.join()
                    memory.close()
                threading.Thread(target=close_after_server, daemon=True,
                                 name="lmem-rest-cleanup").start()
            else:
                memory.close()
        else:
            memory.close()


def cmd_api(args) -> int:
    _load_env_file()
    memory = make_memory(args)
    try:
        from lmem.agent_api import run_api
        print(f"[lmem] space={memory.space} REST 端点: http://{args.host}:{args.port}/docs")
        run_api(memory, args.host, args.port)
        return 0
    finally:
        memory.close()


def cmd_chat(args) -> int:
    from lmem.memory.timebase import query_dates
    try:
        dates = query_dates(getattr(args, "as_of", None), getattr(args, "valid_at", None),
                            getattr(args, "known_at", None))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    axes = {field: day for field, day in zip(("as_of", "valid_at", "known_at"), dates) if day}
    conversation_id = getattr(args, "conversation_id", "")
    context = {"conversation_id": conversation_id} if conversation_id else {}
    _load_env_file()
    memory = make_memory(args)
    try:
        st = memory.stats()
        print(f"[lmem chat] space={memory.space} llm={st['llm']} embed={st['embed']}（/help 查看指令，/quit 退出）")
        while True:
            try:
                line = input("你> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not line:
                continue
            if line in ("/quit", "/exit", "/q"):
                return 0
            if line == "/stats":
                print(memory.stats())
                continue
            if line == "/help":
                print("/stats 统计 | /quit 退出；其余输入默认为提问，"
                      "以 `:记忆 ` 开头则写入记忆")
                continue
            if line.startswith(":记忆 ") or line.startswith(":m "):
                text = line.split(" ", 1)[1]
                print(memory.ingest_text(text, **context))
                continue
            out = memory.answer(line, **axes, **context)
            print(f"lmem> {out['answer']}")
            for claim in out.get("claim_citations", []):
                refs = "；".join(f"[{i}] {out['evidence'][i-1]['content'][:50]}"
                                for i in claim["citations"])
                print(f"   {claim['claim']} — {refs}")
    finally:
        memory.close()


def cmd_ingest(args) -> int:
    if args.file and args.text is not None:
        raise SystemExit("text 与 --file 只能选择一个")
    text = (args.file.read_text(encoding="utf-8-sig") if args.file
            else args.text if args.text is not None else sys.stdin.read())
    if not text.strip():
        raise SystemExit("导入内容不能为空")
    _load_env_file()
    memory = make_memory(args)
    try:
        out = (memory.ingest_text(text, args.date, conversation_id=args.conversation_id)
               if args.conversation_id else memory.ingest_text(text, args.date))
        print(json.dumps(out, ensure_ascii=False))
        return 0
    finally:
        memory.close()


def cmd_purge_session(args) -> int:
    _load_env_file()
    memory = make_memory(args)
    try:
        print(json.dumps(memory.purge_session(args.session_id, preview=not args.execute),
                         ensure_ascii=False))
        return 0
    finally:
        memory.close()


def cmd_mcp(args) -> int:
    _load_env_file()
    from lmem.mcp_server import main as mcp_main
    return mcp_main([], config=runtime_config(args)) or 0


def cmd_listen(args) -> int:
    """主动监听无头守护：与桌面版共用同一监听根目录（唯一 resolver）。

    适用场景：桌面版不常开、但希望 agent 对话持续被监听入库。
    启动消费者前执行唯一迁移入口（v1 → v2）；未知新版本拒绝启动且不改文件。
    注意：与桌面版同时运行是安全的（ingest.lock 规划 + ingest-side-effect.lock
    串行实际副作用 + 条件提交），但推荐只跑一个消费者。
    """
    _load_env_file()
    from lmem.listener import ListenerService, migration
    config = runtime_config(args)
    listen_root = config.listen_root()
    from lmem.listener.config import bind_shared_config
    bind_shared_config(listen_root, config.config_path, space=config.space,
                       store_path=config.effective_store_path,
                       store_override=config.store_path if config.store_overridden else None)
    mig = migration.migrate_listen_config(listen_root)
    for note in mig.notices:
        print(f"[lmem listen] {note}")
    if mig.schema_status == "unsupported":
        print("[lmem listen] 配置为未知新版本，拒绝启动消费（未修改文件）。")
        return 1
    memory = config.create_memory()
    try:
        service = ListenerService(listen_root, ingest_fn=memory.ingest_session,
                                  memory_ready=lambda: True)
        if args.interval:
            service.set_poll_interval(args.interval)
        if args.enable:
            service.set_config(enabled=True)
        cfg = service.config
        if not cfg.enabled:
            print("[lmem listen] 主动监听未开启：先在桌面版「监听」页开启，"
                  "或运行 lmem listen --enable")
            return 0
        selected = cfg.selected_sources()
        if not selected:
            print("[lmem listen] 已开总开关，但尚未选择 Agent，不会记录："
                  "请到桌面版「监听」页选择允许的来源。")
        st = memory.stats()
        print(f"[lmem listen] 守护启动：llm={st['llm']} embed={st['embed']} "
              f"space={config.space} store={config.effective_store_path}｜root={listen_root}｜"
              f"每 {cfg.rounds_per_store} 轮自动入库（Ctrl+C 退出）")
        from lmem.listener import alive
        if args.once:
            try:
                service.poll()
                print(json.dumps(service.status(), ensure_ascii=False)[:600])
                return 0
            finally:
                alive.clear(listen_root)
        service.start_background()
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n[lmem listen] 已退出")
        finally:
            service.stop_background()
        return 0
    finally:
        memory.close()


def cmd_demo(args) -> int:
    _load_env_file()
    memory = make_memory(args)
    try:
        print("[lmem demo] 载入示例记忆（无 API 也可运行）")
        memory.ingest_text(
            "2024-01-10 | My name is Xiaoming. I live in Beijing and I work as a software "
            "engineer. I love hiking on weekends and my favorite color is blue.\n\n"
            "2024-03-02 | I moved to Shanghai last month. My new job is data scientist. "
            "Now I prefer red jackets, and I swapped hiking for running. I also adopted a "
            "corgi named Biscuit.")
        for q in ("Where do I live now?", "What did I use to do on weekends?",
                  "What pets do I have?"):
            out = memory.answer(q)
            print(f"Q: {q}\nA: {out['answer']}")
        print("[lmem demo] 试试: lmem serve --llm mock 打开 Web GUI")
        return 0
    finally:
        memory.close()


def cmd_eval(args) -> int:
    from systems.run_eval import main as eval_main
    rest = [a for a in args.args if a != "--"]
    eval_main(rest)
    return 0


def cmd_judge(args) -> int:
    _load_env_file()
    from systems.judge_official import judge_file
    judge_file(args.hyp_file, args.ref)
    return 0


def cmd_connect(args) -> int:
    from lmem import autoconfig
    if args.agent == "status":
        for st in autoconfig.detect_all():
            if st["configured"]:
                flag = "✅ 已接入"
            elif st["config_exists"]:
                flag = "⚠️ 未接入（配置文件存在，可能来自曾安装过的应用）"
            else:
                flag = "⚪ 未检测到"
            print(f"{flag}  {st['name']:<16} {st['config_path']}")
        return 0
    agents = list(autoconfig.AGENT_NAMES) if args.agent == "all" else [args.agent]
    connection_env = None
    if not args.remove:
        from dataclasses import replace
        from lmem.runtime import connection_env as runtime_connection_env
        _load_env_file()
        overridden = any(getattr(args, field, None) is not None for field in (
            "llm", "llm_model", "llm_url", "api_key", "embed", "embed_url",
            "embed_model", "embed_api_key", "store", "mcp_llm", "mcp_embed"))
        config = runtime_config(args)
        config = replace(config, protocol=args.mcp_llm or config.protocol,
                         embed_tier=args.mcp_embed or config.embed_tier)
        connection_env = runtime_connection_env(config, snapshot=overridden)
    for a in agents:
        out = autoconfig.disconnect(a) if args.remove else autoconfig.connect(a, env=connection_env)
        print(f"✅ {out.get('name', a)}: {out.get('note', '')}")
        if out.get("config_path"):
            print(f"   配置文件: {out['config_path']}")
        if out.get("backup"):
            print(f"   备份: {out['backup']}")
    print("提示: 请完全退出并重新打开 AGENT 应用后生效。状态查看: lmem connect status")
    return 0


def cmd_probe(args) -> int:
    _load_env_file()
    memory = make_memory(args)
    try:
        st = memory.stats()
        print("LLM 协议:", st["llm"], "| 嵌入档位:", st["embed"])
        # API 可用性报告（限流/余额/密钥/网络分类诊断 + 降级链）
        try:
            r = memory.api_health()
            print("API 状态:", r["llm_summary"])
            if r.get("embed_summary"):
                print("嵌入端点:", r["embed_summary"])
            print("备用模型:", "已配置（运行时失败会继续退回离线规则）"
                  if r["fallback"]["available"] else "未配置；离线规则和词法检索可用")
            if r["llm"]["status"] == "rate_limited":
                print("⚠ 当前限流中：写入将自动走备用/规则兜底；重置时刻见上")
            elif r["llm"]["status"] == "insufficient_balance":
                print("⚠ 余额不足：请充值或更换 Key 后再用")
        except Exception as e:  # noqa: BLE001
            print("API 状态探测失败:", str(e)[:100])
        t0 = time.time()
        out = memory.answer("Say OK if you can hear me.")
        print(f"生成连通: {out['answer'][:60]}  ({time.time()-t0:.1f}s)")
        if memory.embedder is not None:
            t0 = time.time()
            v = memory.embedder.embed(["probe"])
            print(f"嵌入连通: dim={len(v[0])}  ({time.time()-t0:.1f}s)")
        else:
            print("嵌入: none（纯词法）")
        if st.get("degraded_to"):
            print(f"⚠ 当前处于降级态: {st['degraded_to']}（{st.get('llm_status','')[:60]}）")
        return 0
    finally:
        memory.close()


def cmd_spaces(args) -> int:
    from lmem.spaces import list_spaces
    _load_env_file()
    config = runtime_config(args)
    print(json.dumps({"space": config.space, "store_path": config.effective_store_path,
                      "spaces": list_spaces(config.store_path)}, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        from lmem import __version__
        print(f"lmem {__version__}")
        return 0
    if not args.cmd:
        parser.print_help()
        return 0
    handlers = {"serve": cmd_serve, "api": cmd_api, "chat": cmd_chat, "ingest": cmd_ingest, "mcp": cmd_mcp,
                "demo": cmd_demo, "eval": cmd_eval, "judge": cmd_judge, "probe": cmd_probe,
                "connect": cmd_connect, "listen": cmd_listen, "purge-session": cmd_purge_session,
                "config": cmd_config, "spaces": cmd_spaces}
    return handlers[args.cmd](args) or 0


if __name__ == "__main__":
    if not __package__:
        source = Path(__file__).resolve().parents[1]
        if (source.parent / "systems" / "__init__.py").is_file():
            sys.path[:0] = [str(source), str(source.parent)]
    sys.exit(main())
