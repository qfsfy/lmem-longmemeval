<p align="center">
  <img src="src/lmem/assets/isla-avatar-v2.png" width="88" height="88" alt="LMem 的艾拉头像">
</p>
<h1 align="center">LMem · 长交互式 AI 记忆系统</h1>
<p align="center">为 Codex、Claude Code 和自建助手提供可追溯的跨会话记忆</p>
<p align="center">
  <a href="https://github.com/qfsfy/lmem-longmemeval/actions/workflows/ci.yml"><img src="https://github.com/qfsfy/lmem-longmemeval/actions/workflows/ci.yml/badge.svg" alt="构建、回归与依赖审计"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.11+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-2f855a" alt="源代码使用 MIT 许可证"></a>
</p>
<p align="center">
  <a href="#下载与启动">快速上手</a> ·
  <a href="#接入-ai-助手">接入助手</a> ·
  <a href="#实验结果">实验结果</a> ·
  <a href="docs/接口文档.md">接口文档</a> ·
  <a href="docs/release-audit-2026-11-29.md">发布审查</a>
</p>

## 下载与启动

**[下载源码 ZIP](https://github.com/qfsfy/lmem-longmemeval/archive/refs/heads/main.zip)** · [各平台安装](#源码与-wheel) · [构建 Windows 安装包](#构建和验证)

1. **启动 LMem。** Windows 从源码双击 `start_desktop.bat`，或从已解压的便携目录打开 `LMem.exe`。安装版可从开始菜单打开。macOS / Linux 安装后运行 `lmem-desktop`。
2. **离线试用。** 在 **总览** 点击 **离线试用**，用临时内存体验保存和搜索。
3. **保存笔记。** 点击 **记录一条记忆 → 保存笔记**，再到 **记忆库** 搜索关键词。保存时会自动启动当前空间。

<p align="center">
  <img src="docs/assets/lmem-first-note.png" width="680" alt="在 LMem 记忆库用关键词查找刚保存的笔记">
</p>

## 能力

| 能做什么 | 实际行为 |
| --- | --- |
| 记住对话 | 导入文本、通过 API 写入，或在支持的助手上启用自动记忆。默认保存本地原文与派生卡，亦可在配置中选择仅保留派生记忆。 |
| 找到证据 | 用 BM25 检索记忆，按需配置独立的嵌入服务。开启原文摘录后，回答可引用有出处的会话片段。 |
| 处理变化与更正 | 保留事实有效时间和系统获知时间，支持查询历史状态，也能区分信息变化与口误更正。[时间状态更新实测](docs/时间状态更新实测.md) |
| 控制记忆范围 | 用独立空间区分工作和个人记忆。支持按条遗忘、恢复和按会话清除。[记忆空间与隔离](docs/记忆空间与隔离.md) |
| 使用多种入口 | 桌面、CLI、MCP、REST 和 Gradio 复用记忆内核。指向同一份配置和空间即可共享数据库。 |

**数据与模型。** SQLite 和监听数据留在本机。启用外部模型或嵌入服务时，系统按配置向该服务发送用于抽取、检索或作答的内容。助手自动监听由使用者开启。[使用说明书](docs/使用说明书.md)

配置生成模型后，LMem 可根据检索证据作答。生成服务不可用时，界面会标明状态并提供检索证据。

## 实验结果

记忆分型会按问题调整工作记忆、事件记忆和事实记忆在证据包中的顺序。下面比较相同语料、预算和评测口径下关闭与开启分型的结果。

| 测试 | 指标 | 关闭 | 开启 |
| --- | --- | ---: | ---: |
| 12 道合成同会话追问 | 正确证据排第一 | 2/12 | **9/12** |
| 12 道合成同会话追问 | 本机 Qwen 作答命中目标值且避开干扰值 | 2/12 | **4/12** |
| LongMemEval Oracle 500 题 | 搜索前八条覆盖的金标轮次 | 767/896 | 769/896 |
| LongMemEval Oracle 500 题 | 最终证据覆盖的金标轮次 | 871/896 | 871/896 |
| LongMemEval Oracle 分层抽样 60 题 | 同一本机 Qwen 代判通过 | 41/60 | 39/60 |

12 题使用手写的同会话指代和词法干扰，Oracle 没有当前会话 ID。分型在同会话专项改善了取证，长期问答的提升仍待验证。该开关默认关闭。[评测设置、局限与复现命令](docs/记忆类型实验.md)

试用时把配置中的 `memory.typed_memory` 和 `memory.source_excerpts` 都设为 `true`，并在同一对话的写入和读取中传入相同的 `conversation_id`。[开启方法](docs/记忆类型实验.md#开启方法)

## 接入 AI 助手

### Claude Code 与 Codex

1. 在桌面选定记忆空间，打开 **助手接入**，选择目标助手和 **自动记忆**，点击 **开启自动记忆**。向导会备份并合并配置，再验证本机服务。
2. 重启助手。Codex 要求审阅时，在 `/hooks` 或桌面 Hooks 设置中核对本次安装的两项 Hook。
3. 让助手记住一条可核对的事实，等 **最近写入** 出现后，新建会话提问。可在 **最近自动回忆** 确认是否实际向助手送入了卡片。

按需使用可选择 **按需记忆**。自动模式在一轮对话结束后提取记忆，随后按相关性返回少量卡片。[跨会话验收](docs/助手跨会话验收.md)

### MCP

桌面接入向导支持 Claude Code、Claude Desktop、Cursor、Codex CLI、OpenCode、Trae、ZCode 和自定义 MCP JSON。也可用 CLI 查看状态或接入。

~~~sh
lmem --config ./state/lmem.json connect status
lmem --config ./state/lmem.json connect claude-code
lmem-mcp --config ./state/lmem.json --selfcheck
~~~

常用工具有 `add_memory`、`search_memory`、`answer_question` 和 `memory_stats`。手动配置时使用虚拟环境的 Python 绝对路径，以 `-m lmem.mcp_server --config <绝对配置路径>` 启动。[手动配置与部署](docs/安装部署.md#mcp)

### REST

~~~sh
lmem --config ./state/lmem.json api --host 127.0.0.1 --port 8000
~~~

在服务运行后打开 [OpenAPI 文档](http://127.0.0.1:8000/docs)。可用以下请求写入和检索记忆。

~~~bash
curl -X POST http://127.0.0.1:8000/memory/add \
  -H "Content-Type: application/json" \
  -d '{"text":"I like jasmine tea.","conversation_id":"bot-demo"}'
curl -X POST http://127.0.0.1:8000/memory/search \
  -H "Content-Type: application/json" \
  -d '{"query":"jasmine tea","k":5}'
~~~

配置 `LMEM_API_TOKEN` 后，业务请求需携带 `Authorization: Bearer <token>`。非回环地址启动 REST 必须配置令牌；Host 校验用于防 DNS 重绑定，不能代替鉴权。Gradio 对外监听或使用 `--share` 时，必须设置独立的 `LMEM_UI_USERNAME` 和 `LMEM_UI_PASSWORD`。部署边界见 [安全说明](SECURITY.md)，接口字段见 [接口文档](docs/接口文档.md)。

## 源码与 wheel

源码与 wheel 安装依赖 **Python 3.11+**。本次发布审查提高了最低版本，以使用已修复的图片处理和文件锁依赖；旧 Python 3.10 环境需要先升级。首次安装需获取 pip 依赖，已有本地依赖包时可完全离线安装。[各平台安装与离线安装](docs/安装部署.md)

~~~sh
git clone https://github.com/qfsfy/lmem-longmemeval.git
cd lmem-longmemeval
~~~

| 系统 | 源码安装 | 打开桌面 |
| --- | --- | --- |
| Windows | `scripts\install.bat --with-agent --with-desktop --with-web` | 双击 `start_desktop.bat` |
| macOS / Linux | `bash scripts/install.sh --with-agent --with-web` | `.venv/bin/lmem-desktop --config ./state/lmem.json` |

也可在虚拟环境用 `python -m pip install` 安装已有的 wheel，按需选择 `mcp,api,desktop,ui` 依赖组。安装 `ui` 后可用 `lmem serve --no-api` 打开 Gradio。要同时开启 REST，可安装 `ui,api` 后运行 `lmem serve`。桌面无法打开原生窗口时会回退到系统浏览器。

从终端试用时，先激活安装所在的虚拟环境。下例把示例记忆写入独立的演示配置目录。

~~~sh
lmem --config ./demo-state/lmem.json --llm mock --embed none demo
~~~

### 英文运行入口

| 用途 | 源码运行入口 |
| --- | --- |
| Windows 桌面 | `start_desktop.bat` |
| Windows 网页界面 | `start_web.bat` |
| CLI | Windows：`run.bat`；macOS / Linux：`bash run.sh`；通用：`python run.py` |
| 安装依赖 | `scripts/install.bat` / `bash scripts/install.sh` |
| 构建发布包 | `python scripts/build_release.py` |
| 独立安装验收 | `python scripts/check_wheel_install.py` |

原中文启动脚本已更名，已有快捷方式请更新目标。网页界面需要 `ui` 依赖组，CLI 和桌面命令详见 [安装部署](docs/安装部署.md)。

## 项目结构

```text
lmem-longmemeval/
├── src/lmem/           # 入口、配置与记忆领域模块
│   ├── memory/        # 存储、来源、时间语义、遗忘与检索
│   ├── listener/      # 助手监听、队列、Hook 与会话适配
│   ├── llm/           # 模型连接与请求处理
│   ├── pipeline/      # 兼容接口与证据生成流程
│   ├── evals/         # 评测适配
│   └── webui/, ui/    # 桌面网页资源与 Gradio 界面
├── systems/           # 共享运行内核、索引、写入与评测实现
├── scripts/           # 安装、构建、验收和基准脚本
├── tests/             # 发布回归测试
├── configs/           # 无密钥的配置示例
└── docs/              # 使用、架构、实验及发布审查文档
```

`lmem` 与 `systems` 一起安装进 wheel。源码包按白名单收集；模型、用户数据库、原始会话、本地答辩交付副本和未发布研究脚本不进入发行包。[架构与已知短板](docs/项目架构与短板.md)

## 配置与维护

桌面、CLI、MCP 与 REST 可以指向同一个绝对配置路径。配置选择顺序是 `--config`、`LMEM_CONFIG`、数据目录中的 `lmem.json`。JSON 中的相对 `storage.path` 以配置文件所在目录为基准。

~~~sh
lmem --config ./state/lmem.json config init
lmem --config ./state/lmem.json config validate
lmem --config ./state/lmem.json --space personal chat
~~~

已有配置直接用 `config validate` 校验。模型连接和独立嵌入端点可在桌面 **连接** 页配置。密钥支持 `ENV:MY_LLM_KEY` 形式，常规查看和导出会隐藏密钥。配置字段和修复方法见 [JSON 配置参考](docs/统一JSON配置.md) 与 [配置模板](configs/lmem.example.json)。

迁移或升级前先停止写入并备份配置、数据库和监听数据。运行 `config repair --force` 会先备份损坏的配置，再写入离线配置。Linux 常驻部署、鉴权、恢复和卸载见 [部署手册](docs/安装部署.md)。

Windows 安装版与便携版默认使用同一份 `%LOCALAPPDATA%\lmem` 用户数据。需要独立数据目录时可显式设置 `LMEM_DATA_DIR`。

### 构建和验证

~~~sh
python -m pip install --upgrade "pip>=26.2"
python -m pip install -e ".[dev,mcp,api,ui]"
python -m pytest -q tests
python scripts/build_release.py --output dist/release-build
python scripts/check_wheel_install.py --wheel-dir dist/release-build
~~~

构建脚本按白名单打包 wheel、源码 ZIP、源码分发包和 SHA-256 清单。安装检查会在仓库外的新虚拟环境验证 CLI、MCP、桌面 HTTP、共享配置与数据库。

在 Windows x64 上可额外构建安装版和便携版。准备与构建 Python 相同主次版本的官方 x64 嵌入式 Python ZIP，以及 Inno Setup 的 `ISCC.exe`，将下面的路径替换为本机路径。

~~~powershell
python scripts/build_release.py --windows `
  --embedded-python "C:\tools\python-embed-amd64.zip" `
  --iscc "C:\tools\Inno Setup 6\ISCC.exe" `
  --output dist/windows-build
~~~

Windows 10/11 x64 构建生成 `lmem-0.2.2-windows-x64-setup.exe`、`lmem-0.2.2-windows-x64-portable.zip` 和 SHA-256 清单。原生窗口使用系统 WebView2，窗口不可用时回退浏览器。

追加 `--windows-web-ui` 可构建 `lmem-0.2.2-windows-x64-setup-with-web.exe`。向导会显示依赖和离线状态，勾选网页界面后才展开独立的 Python 和 Gradio 环境。两种界面默认共用配置和记忆库。[可选组件与依赖](docs/安装部署.md#可选组件与依赖)

## 文档

| 想了解 | 文档 |
| --- | --- |
| 界面、记忆管理与监听 | [使用说明书](docs/使用说明书.md) · [助手验收](docs/助手跨会话验收.md) |
| 安装、服务、数据迁移 | [安装部署](docs/安装部署.md) · [统一 JSON 配置](docs/统一JSON配置.md) |
| 数据模型、来源和检索链路 | [架构设计](docs/架构设计文档.md) · [项目架构与短板](docs/项目架构与短板.md) |
| 评测设置与局限 | [记忆类型实验](docs/记忆类型实验.md) |
| 安全边界、素材许可与发布验收 | [安全说明](SECURITY.md) · [第三方材料](THIRD_PARTY_NOTICES.md) · [最终审查](docs/release-audit-2026-11-29.md) |

源代码使用 [MIT 许可证](LICENSE)。字体和第三方依赖遵循各自许可。项目头像为《可塑性记忆》艾拉的 AI 生成非官方二创，按团队内部使用范围保留。[第三方材料说明](THIRD_PARTY_NOTICES.md)
