<div align="center">
  <img src="src/lmem/assets/isla-avatar.png" width="144" height="144" alt="《可塑性记忆》艾拉的 Q 版头像，LMem 项目图标" />
  <h1>LMem · 长交互式 AI 记忆系统</h1>
  <p><strong>让对话留下可追溯的记忆。</strong></p>
  <p>本地存储 · 共享 JSON 配置 · CLI / 桌面 / MCP / REST · 离线降级</p>
  <p>
    <img src="https://img.shields.io/badge/version-0.2.1-5b78b8" alt="版本 0.2.1" />
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB" alt="Python 3.10 及以上" />
    <img src="https://img.shields.io/badge/config-JSON-78a18c" alt="JSON 配置" />
    <img src="https://img.shields.io/badge/license-MIT-a18abb" alt="MIT 许可证" />
  </p>
  <p>
    <a href="#快速安装">快速安装</a> ·
    <a href="#第一次使用">第一次使用</a> ·
    <a href="#一份-json多个入口">JSON 配置</a> ·
    <a href="#接入-ai-助手">Agent 接入</a> ·
    <a href="docs/安装部署.md">完整部署手册</a>
  </p>
</div>

---

LMem 把对话原文和派生记忆保存在本地 SQLite 中，为 AI 助手提供写入、检索、更新、带证据回答和遗忘能力。CLI、桌面版、MCP 和 REST 使用相同的记忆内核；指向同一个 JSON 文件即可共享配置和数据库。

**没有模型密钥也能开始。** 默认使用离线规则抽取与 BM25 关键词检索。配置远程模型或独立嵌入服务后可增强效果；服务失败时继续保存来源文本，并按配置降级。生成不可用时会明确提供检索证据。

## 选择你的入口

| 你想做什么 | 建议入口 | 可选依赖 |
|---|---|---|
| 管理记忆、模型连接和完整配置 | 桌面版 `lmem-desktop` | `desktop`；窗口不可用时回退浏览器 |
| 在终端写入、查询与导入文本 | CLI `lmem` | 基础依赖 |
| 让 AI 助手调用记忆工具 | MCP `lmem-mcp` | `mcp` |
| 给 bot 或程序提供 HTTP 接口 | REST `lmem api` | `api` |
| 使用对话式网页界面 | Gradio `lmem serve` | `ui`；并行 REST 另需 `api` |

> 当前版本 **0.2.1**。wheel 是 Python 安装包，需要 Python 运行环境。默认安装不下载模型、GPU 工具或评测数据。

## 快速安装

准备 **Python 3.10 及以上**，建议使用 Python 3.12。选择 wheel 或源码安装中的一种即可。首次安装依赖需要网络，离线规则模式不需要模型服务。

### 方式 A：安装干净软件包

把 `lmem-0.2.1-py3-none-any.whl` 放入安装目录。发布产物包括 wheel、源码 ZIP、源码分发包和 SHA-256 清单。

**Windows / PowerShell：**

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "./lmem-0.2.1-py3-none-any.whl[mcp,api,desktop]"
.\.venv\Scripts\lmem.exe --version
.\.venv\Scripts\lmem-desktop.exe --config .\state\lmem.json
~~~

**Linux / macOS：**

~~~bash
python3 -m venv .venv
.venv/bin/python -m pip install "./lmem-0.2.1-py3-none-any.whl[mcp,api]"
.venv/bin/lmem --version
.venv/bin/lmem-desktop --config ./state/lmem.json
~~~

Linux/macOS 的上述安装使用系统浏览器打开桌面页面。需要原生窗口时另装 `desktop` 可选依赖及操作系统所需图形组件，见 [部署手册](docs/安装部署.md#桌面窗口与浏览器模式)。

下文的 `lmem`、`lmem-mcp`、`lmem-desktop` 均指安装虚拟环境中的命令。可以激活该环境，也可以继续使用完整路径。PowerShell 无法执行激活脚本时，直接使用 `.\.venv\Scripts\lmem.exe` 即可。

### 方式 B：从源码安装

克隆仓库，或解压干净源码 ZIP 后进入含 `pyproject.toml` 的目录：

~~~bash
git clone https://github.com/qfsfy/lmem-longmemeval.git
cd lmem-longmemeval
~~~

| 系统 | 安装命令 | 启动命令 |
|---|---|---|
| Windows | `scripts\install.bat --with-agent --with-desktop --with-web` | 双击 `LMem桌面版.bat` |
| Linux/macOS | `bash scripts/install.sh --with-agent --with-web` | `.venv/bin/lmem-desktop --config ./state/lmem.json` |

Windows 首次双击 `LMem桌面版.bat` 会自动安装 MCP 和桌面依赖；`启动记忆系统.bat` 提供 Gradio 入口。已有虚拟环境时启动器复用它，可重新执行安装脚本补齐可选依赖。

| 安装选项 | 用途 |
|---|---|
| 不加选项 | CLI 与基础内核 |
| `--with-agent` | MCP |
| `--with-desktop` | pywebview 原生桌面窗口 |
| `--with-web` | Gradio 与 REST |
| `--with-embeddings` | CPU 嵌入依赖，首次启用可能下载模型 |
| `--dev` | 构建工具 |

`--data` 和 `--with-gpu-embed` 供本地 GPU 模型或数据迁移使用，普通安装无需选择。完整参数可通过安装脚本的 `--help` 查看。

## 第一次使用

### 桌面版

1. 启动 `lmem-desktop --config ./state/lmem.json`。
2. 在「总览」点击 **启动系统**；首次默认是离线规则与 BM25。
3. 在「记忆库」导入文本或载入示例记忆，再检索关键词。
4. 在「连接」设置模型，在「接入」连接 AI 助手，在「配置」编辑、校验和导入导出完整 JSON。

「连接」页支持通用 OpenAI 兼容、Anthropic、Ollama 和自托管模板。填写服务地址及其需要的密钥后，点击 **查询模型**，无需先填写模型名。嵌入服务使用独立地址、密钥和 **查询嵌入模型** 按钮；服务不提供列表时可手动输入 ID。

保存配置后，在总览重新启动系统以加载变更；独立 CLI、MCP 或 Agent 进程需要重启。

### 命令行

~~~text
lmem --config ./state/lmem.json config init
lmem --config ./state/lmem.json ingest "2026-11-10 | 我喜欢茉莉花茶。" --conversation-id first-run
lmem --config ./state/lmem.json chat
~~~

交互终端支持：

~~~text
你> :记忆 我的猫叫布丁。
你> 我的猫叫什么？
你> /stats
你> /quit
~~~

`config init` 只用于尚未初始化的配置，已有文件可直接使用。演示会写入示例数据，建议放在独立目录：

~~~text
lmem --config ./demo-state/lmem.json --llm mock --embed none demo
~~~

## 一份 JSON，多个入口

统一使用同一个绝对配置路径，避免因启动目录不同而连接到另一份数据库：

~~~text
lmem --config /absolute/path/lmem.json chat
lmem-desktop --config /absolute/path/lmem.json
lmem-mcp --config /absolute/path/lmem.json
lmem --config /absolute/path/lmem.json api --port 8000
~~~

配置文件选择优先级为 **`--config` → `LMEM_CONFIG` → 数据目录下的 `lmem.json`**。有效 JSON 存在后，旧模型环境变量不再覆盖它；显式 CLI 模型参数只影响本次运行。

最小离线配置：

~~~json
{
  "version": 1,
  "active_profile": null,
  "embedding": { "tier": "none" },
  "storage": { "path": "interactive.sqlite3" }
}
~~~

缺失字段补齐默认值。`storage.path` 相对于 **JSON 文件所在目录** 解析，上例数据库保存在配置旁边。全部字段见 [完整模板](configs/lmem.example.json) 和 [配置文档](docs/统一JSON配置.md)。

| 配置节 | 作用 |
|---|---|
| `profiles` / `active_profile` | 连接与当前模型，`null` 表示离线 |
| `embedding` | 独立嵌入服务，`tier: "none"` 使用 BM25 |
| `fallback` | 显式启用的备用模型 |
| `resilience` | 超时、故障冷却、索引等待与重试 |
| `memory` | 容量、证据预算、冲突替换、触达与衰减 |
| `storage` | 基础数据库路径与记忆空间 |
| `listener` | 总开关、来源开关和批量入库策略 |

密钥可以写为 `ENV:MY_LLM_KEY`，从启动环境读取。普通查看和导出默认隐藏密钥。脱敏占位符只适合回填同名、同协议、同端点的原连接；迁移到新机器需重新配置密钥或环境变量。

~~~text
lmem --config ./state/lmem.json config validate
lmem --config ./state/lmem.json config show
lmem --config ./state/lmem.json config set resilience.llm_timeout_s 20
lmem --config ./state/lmem.json config export ./lmem-export.json
lmem --config ./state/lmem.json config import ./lmem-export.json
lmem config schema --output ./lmem.schema.json
~~~

桌面配置页提供相同的校验与保存能力，并检测其他进程修改造成的修订冲突。配置 HTTP 接口见 [统一 JSON 配置](docs/统一JSON配置.md)。

## 按记忆空间隔离

个人、工作、项目等记忆可以放入独立空间。旧数据库继续属于 `default`；新空间不会自动继承旧记忆。

~~~text
lmem --config ./state/lmem.json --space personal ingest "我喜欢茉莉花茶。"
lmem --config ./state/lmem.json --space work ingest "项目 Alpha 周五发布。"
lmem --config ./state/lmem.json --space personal chat
lmem --config ./state/lmem.json spaces
~~~

JSON 的 `storage.space` 保存默认选择，桌面「配置」页可选择已有空间或填写新空间。CLI、桌面、MCP、REST、Gradio 和 Python 内核均在启动时绑定空间；原文、检索、遗忘、清空及监听队列按空间隔离。详见 [调研与使用说明](docs/记忆空间与隔离.md)。

## 接入 AI 助手

### MCP：桌面 AI 与编码助手

安装 `mcp` 依赖，在桌面「接入」页选择目标，或执行：

~~~text
lmem --config ./state/lmem.json connect status
lmem --config ./state/lmem.json connect claude-code
~~~

支持 Claude Code、Claude Desktop、Cursor、Codex CLI、OpenCode、Trae、ZCode 和自定义 MCP JSON。接入时合并配置并备份原文件，完成后重启目标 Agent。

通用 MCP 手动配置示例，路径替换为本机绝对路径：

~~~json
{
  "mcpServers": {
    "lmem": {
      "command": "C:/apps/lmem/.venv/Scripts/python.exe",
      "args": ["-m", "lmem.mcp_server", "--config", "D:/lmem-state/lmem.json"]
    }
  }
}
~~~

Linux/macOS 的 `command` 改为实际虚拟环境的 Python 绝对路径。使用 `ENV:` 密钥引用时，确保 Agent 启动的子进程可读取对应环境变量。

核心工具包括 `add_memory`、`search_memory`、`answer_question`、`memory_stats`，另有状态、来源、触达和遗忘工具。自检：

~~~text
lmem-mcp --config ./state/lmem.json --selfcheck
~~~

### REST：bot 与后台服务

~~~text
lmem --config ./state/lmem.json api --host 127.0.0.1 --port 8000
~~~

访问 `http://127.0.0.1:8000/docs` 查看交互接口。设置 `LMEM_API_TOKEN` 后，业务请求需带 `Authorization: Bearer <token>`，`/health` 保留存活检查。

~~~bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/memory/add \
  -H "Content-Type: application/json" \
  -d '{"text":"I like jasmine tea.","conversation_id":"bot-demo"}'
curl -X POST http://127.0.0.1:8000/memory/search \
  -H "Content-Type: application/json" \
  -d '{"query":"jasmine tea","k":5}'
~~~

上例在 Bash 中运行；启用鉴权后增加 Bearer 请求头。PowerShell 示例、systemd 常驻部署与 SSH 访问见 [完整部署手册](docs/安装部署.md)。REST 默认校验本机 Host，远程访问可使用 SSH 端口转发。

### 主动监听：默认关闭

「监听」页需要同时打开 **来源开关** 和 **总开关**。安装 hook 不会自动启用捕获。ZCode 与 Claude Code 支持 hook，其他 Agent 通过 MCP 或 REST 主动上报。监听数据、消费进度和日志属于运行数据，备份时需一并考虑，见 [使用说明书](docs/使用说明书.md)。

桌面「监听」的 **记忆系统关闭时继续采集** 默认关闭。开启后，已接入且允许的 Agent Hook 可以把新事件暂存到本机。记忆内核运行后，消费者按全局批次间隔分批入库，默认每批相隔 30 秒。

## 部署、升级与备份

| 场景 | 做法 |
|---|---|
| 个人桌面使用 | 安装 wheel，指定固定 `--config`，在界面设置连接 |
| Linux 后台服务 | 安装 `mcp,api`，使用 systemd 启动 REST |
| Gradio 网页 | 安装 `ui,api` 后执行 `lmem … serve --host 127.0.0.1 --port 7860` |
| 多入口共享记忆 | 指向同一份配置与数据库，变更后重启相关进程 |
| 更换机器 | 停止写入，复制配置、数据库与监听数据，调整绝对路径及密钥 |
| 版本升级 | 先备份，在原虚拟环境安装新版 wheel，校验配置后重启 |

源码运行默认数据目录是仓库 `runs/`，wheel 安装默认使用用户应用数据目录。部署时建议显式指定 `LMEM_DATA_DIR` 和 `--config`。平台路径、备份边界及恢复步骤见 [部署手册](docs/安装部署.md)。

## 故障与降级

| 情况 | 系统行为或处理 |
|---|---|
| 没有模型或密钥 | 离线规则写入与 BM25 检索 |
| 主模型失败 | 尝试显式备用；仍失败则规则写入、返回证据并注明生成失败 |
| 嵌入失败 | 使用 BM25，按配置冷却并重试 |
| 配置校验失败 | 保留可验证的存储路径和空间并离线运行；身份未知时仅使用不持久化的临时内存库 |
| 已初始化配置被删除 | 保持离线，不重新启用旧监听授权，需显式修复 |
| 桌面窗口打不开 | 自动回退浏览器，地址见终端输出 |
| 数据库损坏、磁盘满或无权限 | 如实报错，需要修复存储环境 |

修复操作先备份损坏原文，再写入离线配置：

~~~text
lmem --config ./state/lmem.json config repair --force
~~~

修复后检查数据库路径，重新配置服务和监听授权，再重启相关进程。

<details>
<summary><strong>常见安装问题</strong></summary>

- **找不到命令**：使用虚拟环境里的完整路径，或激活该环境。
- **缺少 mcp、fastapi 或 gradio**：向同一虚拟环境安装相应可选依赖。
- **WebView2 / 图形组件不可用**：使用浏览器模式；无桌面的服务器使用 REST 或 MCP。
- **查询模型返回 401/403**：核对服务地址、密钥和权限，模型名可以先留空。
- **模型列表中存在多种用途**：聊天和嵌入需分别选择支持对应接口的模型。
- **配置修改未生效**：检查所有入口的 `--config`，重新启动系统与独立 Agent。
- **config init 提示文件已存在**：通过配置页、`config set` 或 `config import` 修改。

</details>

## 重新打包与安装验证

在源码目录执行：

~~~text
python -m pip install -e ".[dev,mcp,api]"
python scripts/build_release.py --output dist/release-0.2.1
python scripts/check_wheel_install.py --wheel-dir dist/release-0.2.1
~~~

构建按白名单生成四项产物，排除真实配置、密钥、数据库、监听记录、模型、外部 bot 集成及个人音频素材。安装验证会新建虚拟环境，从仓库外运行 CLI、MCP、桌面 HTTP、共享 JSON 与数据库检查。

## 项目结构

~~~text
src/lmem/
  settings.py        # JSON 配置、校验、迁移、原子保存与锁
  runtime.py         # 各入口共享运行时与内核装配
  desktop.py         # 桌面本地 HTTP 服务与原生窗口
  cli.py             # 配置、导入、交互与服务启动
  mcp_server.py      # MCP 工具
  agent_api.py       # REST API
  memory/            # 来源、记忆、SQLite 和遗忘
  webui/             # 桌面静态页面
  schemas/           # JSON Schema
systems/             # 检索、嵌入、模型适配与历史策略
configs/             # 配置示例
docs/                # 使用、部署、配置与隔离
scripts/             # 安装、构建与安装验证
~~~

## 文档导航

| 文档 | 内容 |
|---|---|
| [安装部署](docs/安装部署.md) | 各平台安装、常驻服务、鉴权、远程访问、升级、备份与卸载 |
| [使用说明书](docs/使用说明书.md) | 桌面、Gradio、记忆管理、监听与 Agent |
| [统一 JSON 配置](docs/统一JSON配置.md) | 字段、优先级、迁移、密钥、修复与配置 API |
| [记忆空间与隔离](docs/记忆空间与隔离.md) | 调研取舍、空间配置、各入口使用与隔离边界 |
| [架构设计文档](docs/架构设计文档.md) | 分层架构、数据模型、写入/检索/降级与监听流程 |
| [项目架构与短板](docs/项目架构与短板.md) | 可缩放架构图、信息更新路径及 Work 与陪伴场景的适用范围 |
| [时间状态更新实测](docs/时间状态更新实测.md) | 真实变化、追溯更正、疑似口误的成对测试及复现入口 |
| [接口文档](docs/接口文档.md) | Python、MCP 和 REST |

源代码按 [MIT 许可证](LICENSE) 发布。本项目独立设计记忆系统。

项目头像为《可塑性记忆》艾拉的 AI 生成非官方二创。
