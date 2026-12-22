<p align="center">
  <img src="src/lmem/assets/isla-avatar-v2.png" width="96" height="96" alt="LMem 图标">
</p>

<h1 align="center">LMem · 长交互式 AI 记忆系统</h1>

<p align="center">
  <strong>为 Claude Code、Codex、Cursor 及自建智能体打造的本地化、可追溯跨会话记忆引擎</strong>
</p>

<p align="center">
  <a href="https://github.com/qfsfy/lmem-longmemeval/actions/workflows/ci.yml">
    <img src="https://github.com/qfsfy/lmem-longmemeval/actions/workflows/ci.yml/badge.svg" alt="CI Status">
  </a>
  <img src="https://img.shields.io/badge/OS-Windows%20%7C%20macOS%20%7C%20Linux-2563eb" alt="Supported OS">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Protocols-OpenAI%20%7C%20Anthropic%20%7C%20Gemini%20%7C%20Ollama-0f766e" alt="LLM Protocols">
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-2f855a" alt="MIT License">
  </a>
</p>

<p align="center">
  <a href="#快速上手">快速上手</a> ·
  <a href="#核心特性">核心特性</a> ·
  <a href="#连接主流大模型">连接大模型</a> ·
  <a href="#接入-ai-助手">接入 AI 助手</a> ·
  <a href="#架构与评测">架构与评测</a> ·
  <a href="#开发者指南">开发者指南</a> ·
  <a href="#文档导航">文档导航</a>
</p>

<p align="center">
  <img src="docs/assets/lmem-first-note.png" width="760" alt="LMem 桌面端记忆库与关键词检索界面">
</p>

---

## 核心特性

| 能力维度 | 说明 |
| --- | --- |
| **本地优先，开箱即用** | 记忆与监听数据全程存储在本地 SQLite。发布版**不内置任何本机默认配置或供应商密钥**，首次启动默认进入零依赖离线模式（规则抽取 + BM25 词法检索）。 |
| **跨平台自动装配环境** | Windows、macOS、Linux 启动入口统一归档在 `launch/`。首次运行自动检测 Python 3.11+，缺失时下载并校验项目专用运行时到隔离环境 `.lmem-runtime`，环境就绪后支持完全离线重启。 |
| **全面兼容主流大模型协议** | 主连接与备用降级均原生支持 **OpenAI Chat Completions、OpenAI Responses、Anthropic Messages、Google Gemini、Ollama**；向量检索支持 **BM25 / OpenAI / Gemini / Ollama**。 |
| **双时间轴与可追溯证据** | 同时维护“事实有效时间”与“系统获知时间”，自动识别信息更新与口误更正；支持按历史时间点回溯查询，并可附带原文摘录溯源。[时间状态更新实测](docs/时间状态更新实测.md) |
| **空间隔离与精细遗忘** | 支持按独立记忆空间（如 `personal`、`work`）隔离数据，支持单条记忆软遗忘/恢复及按会话彻底清除。[记忆空间与隔离](docs/记忆空间与隔离.md) |
| **多端共享同一记忆内核** | 桌面端、Gradio 网页版、CLI、MCP 与 REST API 共享同一份 JSON 配置与数据库，一站式接入主流 AI 编程与对话助手。 |

---

## 快速上手

### 1. 获取源码

点击 **[下载源码 ZIP](https://github.com/qfsfy/lmem-longmemeval/archive/refs/heads/main.zip)** 并**完整解压到可写目录**（请勿直接在压缩包预览窗口中双击运行），或使用 Git 克隆：

```bash
git clone https://github.com/qfsfy/lmem-longmemeval.git
cd lmem-longmemeval
```

### 2. 按系统启动

所有平台入口按操作系统整理在 `launch/` 目录下，均支持在项目根目录运行（Windows 与 macOS 的桌面/网页入口也可直接双击）：

| 操作系统 | 桌面版（推荐） | 网页版（Web UI + REST） | 命令行（CLI） | 环境诊断与切换 |
| --- | --- | --- | --- | --- |
| **Windows** | `.\launch\windows\lmem-desktop.bat` | `.\launch\windows\lmem-web.bat` | `.\launch\windows\lmem.bat demo` | `.\launch\windows\setup.bat --status` |
| **macOS** | `./launch/macos/LMem-Desktop.command` | `./launch/macos/LMem-Web.command` | `./launch/macos/lmem.sh demo` | `./launch/macos/setup.sh --status` |
| **Linux / WSL** | `./launch/linux/lmem-desktop.sh` | `./launch/linux/lmem-web.sh` | `./launch/linux/lmem.sh demo` | `./launch/linux/setup.sh --status` |

> [!TIP]
> - **首次启动请保持联网**：脚本会自动检测本机 Python 3.11+，如未安装则自动下载并校验项目专用 Python，再按所选入口安装所需依赖；安装完成后即可离线启动。
> - **国内网络加速**：如首次下载较慢，可在终端提前设置 `PIP_INDEX_URL`、`LMEM_PYTHON_MIRROR`（Windows）或 `UV_PYTHON_INSTALL_MIRROR`（macOS / Linux），详见 [镜像与下载排错](docs/安装部署.md#镜像与下载排错)。
> - **无图形界面支持**：在 Linux 服务器或 WSL 中启动桌面版时，若未检测到图形会话会自动打印本地访问 URL，直接在浏览器打开即可。
> - **其他安装方式**：也支持通过 `pip` 安装预构建 wheel，或在 Windows x64 上使用安装版（`setup.exe`）与便携版（`LMem.exe`），详见 [安装部署手册](docs/安装部署.md)。

### 3. 三步完成首次体验

1. **离线试用**：进入桌面端 **总览** 页，点击 **离线试用**，在不写入正式数据库的前提下快速体验记忆保存与召回。
2. **保存并检索**。点击 **记录一条记忆 → 保存笔记**，输入“我喜欢乌龙茶。”，再到 **记忆库** 搜索“乌龙茶”。未识别出事实时会提示笔记是否暂存。
3. **自由传参（可选）**：三个平台的统一 CLI 入口均支持 `desktop`、`web`、`demo`、`connect` 等子命令，例如指定自定义配置与端口启动网页版：

```bash
# macOS / Linux（Windows 将脚本路径替换为 .\launch\windows\lmem.bat）
./launch/macos/lmem.sh web --config ./state/lmem.json --port 7861
```

---

## 连接主流大模型

LMem 首次运行始终以离线规则（`mock`）与词法检索（`none`）启动，不会扫描或偷偷读取宿主机上已有的供应商密钥。需要使用大模型增强抽取、冲突裁决与问答时，在桌面端 **连接** 页选择协议、填入你的服务地址与密钥（推荐使用 `ENV:MY_LLM_KEY` 引用环境变量），点击 **查询模型**，从查询结果选择模型并保存。将连接设为当前后，启动或重启系统。

在 **配置 → 问答预算** 可设置回答输出上限、检索证据上限和回答超时。默认检索证据为 6000 token，单轮生成上限为 8192 token，思考和正文共用。普通回答从 1024 token 开始，出现截断且剩余额度充足时最多补试一次。补试会重复发送输入，核验和抽取另计。详见[思考模式与单轮回答](docs/统一JSON配置.md#思考模式与单轮回答)。

在桌面版 **记忆库 → 画像与关联** 可以查看当前个人事实、状态变更及同一消息中的关联。自适应检索默认关闭，可单独试用。查看[记忆质量实验与回退](docs/记忆质量与回退.md)了解抽取规则、离线快照、实测收益与局限。

### 支持的接口协议

| 类型 | 协议标识 | 适用服务 | 关键说明 |
| --- | --- | --- | --- |
| **LLM** | `mock` | 离线规则引擎（默认） | 零依赖、无需密钥或模型服务 |
| **LLM** | `openai` | OpenAI 及全部 Chat Completions 兼容服务 | 覆盖 OpenAI、DeepSeek、通义千问、智谱、Moonshot、OpenRouter、Groq、vLLM、LM Studio、llama.cpp 等；遇到不支持 `response_format` 或部分参数的端点时自动兼容降级 |
| **LLM** | `openai_responses` | OpenAI Responses API | 适配 `POST /responses` 新一代接口与兼容网关 |
| **LLM** | `anthropic` | Anthropic Messages API | 适配官方及兼容代理网关（`x-api-key` + `anthropic-version`） |
| **LLM** | `gemini` | Google Gemini 原生 REST API | 通过 `x-goog-api-key` 请求头鉴权（不拼入 URL），支持分页模型发现 |
| **LLM** | `ollama` | Ollama 原生 API | 直连 `/api/chat` 与 `/api/tags`，本地服务无需密钥 |
| **Embedding** | `none` | 离线 BM25 词法检索（默认） | 零模型、零延迟 |
| **Embedding** | `openai` / `gemini` / `ollama` | 对应原生/兼容向量接口 | 独立配置端点与模型；与主 LLM 解耦，可自由混搭 |

> [!NOTE]
> 主连接与 **备用降级连接（Fallback）** 均独立支持上述全部在线 LLM 协议。当主服务限流或不可用时，系统可按配置自动切换备用模型，或安全回退到离线检索证据模式。详细配置示例见 [设置远程模型](docs/安装部署.md#设置远程模型) 与 [统一 JSON 配置](docs/统一JSON配置.md)。

---

## 接入 AI 助手

LMem 可作为外部长期记忆层接入主流 AI 编程工具与桌面客户端，支持 **Claude Code、Claude Desktop、Codex CLI、Cursor、OpenCode、Trae、ZCode** 以及任意自定义 MCP 客户端。

### 方式一：桌面端向导一键接入（推荐）

1. 在桌面端选定目标记忆空间，打开 **助手接入** 页面。
2. 选择目标助手与模式（**自动记忆**：每轮对话自动沉淀并按需召回；**按需记忆**：通过 MCP 工具显式读写），点击 **开启接入**。向导会自动备份原配置、安全合并配置块并完成自检。
3. 完全退出并重启对应 AI 助手后即生效；在 **最近写入** 与 **最近自动回忆** 面板中可实时核验记忆流转。[助手跨会话验收](docs/助手跨会话验收.md)

### 方式二：命令行 MCP 接入

```bash
# 以 Linux 为例（Windows 使用 .\launch\windows\lmem.bat，macOS 使用 ./launch/macos/lmem.sh）
./launch/linux/lmem.sh --config ./state/lmem.json connect status
./launch/linux/lmem.sh --config ./state/lmem.json connect claude-code
```

暴露的核心 MCP 工具包括 `add_memory`、`search_memory`、`answer_question` 与 `memory_stats`。

<details>
<summary><b>展开查看：REST API 启动与调用示例（适合自建 Bot / 后端集成）</b></summary>

```bash
# 启动纯 REST API 服务（运行后访问 http://127.0.0.1:8000/docs 查看 OpenAPI 文档）
./launch/linux/lmem.sh --config ./state/lmem.json api --host 127.0.0.1 --port 8000
```

写入与检索示例：

```bash
curl -X POST http://127.0.0.1:8000/memory/add \
  -H "Content-Type: application/json" \
  -d '{"text":"我喜欢喝茉莉花茶，最近在准备去京都旅行。","conversation_id":"bot-demo"}'

curl -X POST http://127.0.0.1:8000/memory/search \
  -H "Content-Type: application/json" \
  -d '{"query":"喜欢喝什么茶","k":5}'
```

**安全提示**：配置 `LMEM_API_TOKEN` 后所有业务接口需携带 `Authorization: Bearer <token>`；非回环地址监听 REST 必须设置令牌，Gradio 对外监听或使用 `--share` 时必须同时配置 `LMEM_UI_USERNAME` 与 `LMEM_UI_PASSWORD`。详见 [接口文档](docs/接口文档.md)。

</details>

---

## 架构与评测

<p align="center">
  <img src="docs/项目架构总览.svg" width="820" alt="LMem 项目架构总览">
</p>

### 公开评测记录

下列评测的原文使用范围和判分条件不同。历史记录保留逐题结果，新评测只发布聚合统计与校验摘要。

- **中文语境的无原文对照**从 `87bc1e2` 主线重新写入。中文 330 题主评从 175 到 171，时间推理从 29/82 到 36/82，知识更新从 109/188 到 99/188。混排复评的总分方向相反。另一套中文译本从 75/240 到 77/240。尚无充分证据表明整体提升。英文 Oracle 两版均为 424/500，相同请求复用响应，逐题证据和答案一致。详见[中文记忆评测](docs/中文记忆评测.md)和[聚合统计](docs/evidence/zh-context-20261222/summary.json)。

- **清理原文后的结构化事实**在早期 LongMemEval Oracle 冻结快照上答对 **436/500（87.2%）**。固定读答器后，起点事实答对 422 题。助手陈述从 38/56 提高至 45/56，时间推理由 120/133 变为 119/133。旧配置允许使用原文，复测答对 453 题。这一历史分数仅对应当时的快照和判分条件。

  事实里仍可能保留标题、专名和短语。若进一步删除与原话连续重合 7 个词元的整张卡，结构化事实答对 346/500。详见[评测条件、独立对照与局限](docs/结构化事件评测.md)和[聚合统计](docs/evidence/event-frames-20261220/summary.json)。

- **LongMemEval Oracle 500 题历史快照（2026-11-27）**记录的端到端单次作答成绩为 **469 / 500（93.8%）**，其中可答题 441 / 470（93.8%）、拒答题 28 / 30（93.3%）。该次评测使用 `glm-5.3-flash` + `embedding-3` 并在 Oracle 证据会话下由 `gpt-6.1-sol` 批量裁判（非官方 GPT-4o 裁判，亦不代表 LongMemEval-S/M 全历史检索分数），全部 500 条预测与逐题判分见 [benchmark.json](docs/evidence/oracle500-20261127/benchmark.json)。
- **分型与检索**的设置保留在桌面和网页版，默认显示语义、情景等类型。要启用新版排序，可在桌面「系统配置 → 记忆检索与问答预算」开启「分型重排」，或设置 `memory.typed_memory=true` 后重启。读写传入相同的 `conversation_id` 可使用近期事实处理追问。无需开启原文摘录。

2026-12-12 的复测从上次真实模型证据包还原出 4,445 张精炼事实。400 道留出题中，首条证据命中标记来源的题数为关闭 216、旧版 224、上一版局部重排 221、新版 261。新版前三覆盖从旧版的 434 轮增加至 470 轮，前八少 1 轮。该指标只衡量来源，模型作答另测。分型重排与原文摘录仍为独立选项，默认关闭。详见[分型实验与复现命令](docs/记忆类型实验.md)。

---

### 原文与事实分开保存

新写入的事实会保留事件的时间参照、数量单位和助手建议的选项位置。用户说“我昨天预订了第二个”时，系统可以用已核实的清单确定名称，用用户发言确定日期。即使原文仍在暂存，也无需为这类明确选择重发旧正文。选项缺失时，只能从同一修订的同一助手轮次补证。无法核实时不猜测。其他输入在抽取时仍可能使用暂存区的上下文。已有归档不会被自动重新抽取。

参见[结构化事件与助手答复](docs/结构化事件与助手答复.md)了解写入规则、清理原文后的追问、离线测试和兼容回退。早期中文测试和 Oracle 对照见[结构化事实抽取与泛化验证](docs/结构化事实抽取与泛化.md)。

主库只保留精炼卡片、来源位置与管理信息。默认将新会话原文与待确认引文放在配对的 `<主库文件名>.archive.sqlite3`，抽取完成后暂存 30 分钟，失败待重试的正文最多暂存 24 小时。到期后禁用正文，服务运行期间定期清理，关闭期间到期的内容在下次打开时清理。已有无期限历史归档不会被追溯删除。

桌面「系统配置 → 原文保留与回查」可选抽取后立即清除、定时清除或长期归档。问答先看精炼事实。仅在主模型明确拒答、问题指向具体细节且命中有来源的事实时，才可能用一条完整的关联原句补答。原句不会变成记忆卡，也不参与常规搜索和向量索引。关闭回查后，普通问答只用事实。若要求从不向原文库写入正文，请使用独立的纯派生空间，详见[配置说明](docs/统一JSON配置.md)。

升级前请先关闭所有旧客户端并备份。新版首次打开旧空间会先复制、核验，再迁移主库。缺失可信事实的旧片段只保留在归档中，卡片数量可能减少。完成后请将两库作为一组备份和恢复。详见[安装与升级](docs/安装部署.md#8-升级备份与恢复)。

---

## 开发者指南

### 项目目录结构

```text
lmem-longmemeval/
├── launch/                 # 按平台与用途整理的统一启动入口
│   ├── windows/            #   Windows 桌面、网页、CLI 与环境管理（.bat）
│   ├── macos/              #   macOS Finder 双击（.command）与终端入口（兼容 Bash 3.2）
│   ├── linux/              #   Linux / WSL 桌面、网页、CLI 与环境管理（.sh）
│   └── dev/                #   跨平台 Python 入口（lmem.py）与开发期本地 GPU 服务脚本
├── src/lmem/               # 产品核心包（记忆模型、监听服务、协议客户端、桌面与 Web UI）
├── systems/                # 共享记忆内核、检索引擎、健康探测与评测实现
├── scripts/                # 底层环境自举、白名单构建打包、独立验收与基准脚本
├── configs/                # 零密钥、协议中立的配置示例（default.yaml / lmem.example.json）
├── tests/                  # 跨平台启动、多协议、网络安全与发布回归测试
└── docs/                   # 使用说明、部署手册、架构设计、接口规范与实验报告
```

### 开发模式与用户模式隔离

为避免开发机环境与 GitHub 普通用户环境相互污染，LMem 严格区分两套隔离环境：

| 模式 | 虚拟环境 | 默认数据目录 | 触发条件 |
| --- | --- | --- | --- |
| **用户模式（默认）** | `.lmem-runtime/`（非可编辑安装） | 系统用户应用数据目录（旧目录自动沿用已有 `runs/`） | GitHub 克隆 / 源码 ZIP 解压后的默认模式 |
| **开发模式** | `.venv/`（可编辑安装，改码即生效） | 仓库根目录 `runs/` | 运行各平台 `setup` 脚本加 `--dev` 后写入 `.venv/.lmem-dev` |

常用开发命令：

```bash
# 1. 初始化开发模式（Windows 用 .\launch\windows\setup.bat --dev；macOS 换 macos/setup.sh）
./launch/linux/setup.sh --dev --with-web --with-agent

# 2. 运行回归测试、历史评测与判分（跨平台通用）
python launch/dev/lmem.py test
python launch/dev/lmem.py eval --help
python launch/dev/lmem.py judge --help

# 3. 随时只读体检环境（模式来源、Python、7 个依赖组、WebView2、Agent MCP 路径）
./launch/linux/setup.sh --doctor

# 4. 无损切回用户模式（仅移除 .venv/.lmem-dev 标记，保留 .venv 与数据）
./launch/linux/setup.sh --user
```

在同一份源码目录中临时切换验证另一套环境，只需设置环境变量 `LMEM_LAUNCH_MODE=user` 或 `LMEM_LAUNCH_MODE=dev`。

<details>
<summary><b>展开查看：发布包构建、独立验收与 Windows 安装包构建</b></summary>

#### 1. 构建源码 ZIP、wheel、sdist 并执行仓库外独立冒烟验收

```bash
python launch/dev/lmem.py test
python scripts/build_release.py --output dist/release-build
python scripts/check_wheel_install.py --wheel-dir dist/release-build
```

构建脚本严格按白名单打包，自动排除 `.env`、`.venv`、`.lmem-runtime`、`runs/`、模型权重与本地临时目录，并生成 `SHA256SUMS.txt` 清单及保留 Unix/macOS 入口的 `0755` 可执行位。

#### 2. 在 Windows x64 构建图形安装版（EXE）与便携版（ZIP）

准备与当前构建 Python 主次版本一致的官方 x64 嵌入式 Python ZIP 以及 Inno Setup 6 的 `ISCC.exe`：

```powershell
python scripts/build_release.py --windows `
  --embedded-python "C:\tools\python-embed-amd64.zip" `
  --iscc "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" `
  --output dist/windows-build
```

追加 `--windows-web-ui` 可一并构建带可选 Gradio 网页组件的安装包。详见 [可选组件与依赖](docs/安装部署.md#可选组件与依赖)。

</details>

---

## 文档导航

| 主题 | 文档 |
| --- | --- |
| 日常使用、记忆管理与主动监听 | [使用说明书](docs/使用说明书.md) · [助手跨会话验收](docs/助手跨会话验收.md) |
| 安装部署、离线迁移与镜像排错 | [安装部署手册](docs/安装部署.md) · [统一 JSON 配置](docs/统一JSON配置.md) |
| REST 接口字段与鉴权规范 | [接口文档](docs/接口文档.md) |
| 记忆架构、更新链路与已知短板 | [架构设计文档](docs/架构设计文档.md) · [项目架构与短板](docs/项目架构与短板.md) |
| 评测实验与发布安全审查 | [记忆类型实验](docs/记忆类型实验.md) · [时间状态更新实测](docs/时间状态更新实测.md) · [发布审查记录](docs/release-audit-2026-11-29.md) |
| 第三方依赖与素材许可 | [第三方材料说明](THIRD_PARTY_NOTICES.md) |

---

## 开源许可

本项目源代码基于 **[MIT License](LICENSE)** 开源，第三方依赖与内置字体遵循其各自许可协议。项目图标为《可塑性记忆》艾拉的 AI 生成非官方二创素材，保留范围与署名说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
