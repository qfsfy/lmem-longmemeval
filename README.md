<img src="src/lmem/assets/isla-avatar-v2.png" align="right" width="104" alt="LMem 的艾拉头像">

# LMem · 长交互式 AI 记忆系统

给 Codex、Claude Code 和自建助手提供可追溯的跨会话记忆。对话和记忆卡存入本地 SQLite，可按来源检查、更新、隔离或遗忘。

**[下载与启动](#下载与启动)** · [接入 AI 助手](#接入-ai-助手) · [实验结果](#实验结果) · [接口文档](docs/接口文档.md)

## 下载与启动

1. **获取。** 下载源码 ZIP，或在 Windows 10/11 x64 上构建内置 Python 的安装版和便携版。[下载源码 ZIP](https://github.com/qfsfy/lmem-longmemeval/archive/refs/heads/main.zip) · [源码与 wheel 安装](#源码与-wheel) · [Windows 构建方法](#构建和验证)
2. **打开。** 安装版运行向导后，从开始菜单打开 **LMem**。便携版解压后双击 **`LMem.exe`**。从源码启动时，Windows 双击 **`LMem桌面版.bat`**，macOS / Linux 安装后运行 `lmem-desktop`。
3. **试用。** 在 **总览** 点击 **离线试用**，在临时内存体验保存和搜索。要保存自己的内容，点击 **记录一条记忆** 和 **保存笔记**，再到 **记忆库** 搜索关键词。

Windows 构建会在指定目录生成 `lmem-0.2.1-windows-x64-setup.exe`、`lmem-0.2.1-windows-x64-portable.zip` 和 SHA-256 清单。原生窗口使用系统 WebView2，窗口不可用时回退浏览器。

需要 Gradio 网页界面时，构建时追加 `--windows-web-ui` 生成 `lmem-0.2.1-windows-x64-setup-with-web.exe`。向导会显示依赖与离线状态，勾选网页界面后才在安装目录展开独立的 Python 和 Gradio 环境。两个界面默认共用同一份配置和记忆库。[可选组件与依赖](docs/安装部署.md#可选组件与依赖)

保存笔记会自动启动当前记忆空间。配置生成模型后，系统可以根据检索证据作答。生成服务不可用时，界面会标明状态并提供检索证据。

![在 LMem 记忆库中用关键词找到刚保存的一条笔记](docs/assets/lmem-first-note.png)

## 能力

| 能做什么 | 实际行为 |
| --- | --- |
| 记住对话 | 导入文本、通过 API 写入，或在支持的助手上启用自动记忆。默认保存本地原文与派生卡，亦可在配置中选择仅保留派生记忆。 |
| 找到证据 | 用 BM25 检索记忆，按需配置独立的嵌入服务。开启原文摘录后，回答可引用有出处的会话片段。 |
| 处理变化与更正 | 保留事实有效时间和系统获知时间，支持查询历史状态，也能区分信息变化与口误更正。[时间状态更新实测](docs/时间状态更新实测.md) |
| 控制记忆范围 | 用独立空间区分工作和个人记忆。支持按条遗忘、恢复和按会话清除。[记忆空间与隔离](docs/记忆空间与隔离.md) |
| 使用多种入口 | 桌面、CLI、MCP、REST 和 Gradio 复用记忆内核。指向同一份配置和空间即可共享数据库。 |

**数据与模型。** SQLite 和监听数据留在本机。启用外部模型或嵌入服务时，系统按配置向该服务发送用于抽取、检索或作答的内容。助手自动监听由使用者开启。[使用说明书](docs/使用说明书.md)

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

配置 `LMEM_API_TOKEN` 后，业务请求需携带 `Authorization: Bearer <token>`。服务默认校验本机 Host。Python 接口、时间查询、遗忘及证据字段见 [接口文档](docs/接口文档.md)。

## 源码与 wheel

源码与 wheel 安装依赖 Python 3.10+。首次安装需获取 pip 依赖，已有本地依赖包时可完全离线安装。[各平台安装与离线安装](docs/安装部署.md)

~~~sh
git clone https://github.com/qfsfy/lmem-longmemeval.git
cd lmem-longmemeval
~~~

| 系统 | 源码安装 | 打开桌面 |
| --- | --- | --- |
| Windows | `scripts\install.bat --with-agent --with-desktop --with-web` | 双击 `LMem桌面版.bat` |
| macOS / Linux | `bash scripts/install.sh --with-agent --with-web` | `.venv/bin/lmem-desktop --config ./state/lmem.json` |

也可在虚拟环境用 `python -m pip install` 安装已有的 wheel，按需选择 `mcp,api,desktop,ui` 依赖组。安装 `ui` 后可用 `lmem serve --no-api` 打开 Gradio。要同时开启 REST，可安装 `ui,api` 后运行 `lmem serve`。桌面无法打开原生窗口时会回退到系统浏览器。

从终端试用时，先激活安装所在的虚拟环境。下例把示例记忆写入独立的演示配置目录。

~~~sh
lmem --config ./demo-state/lmem.json --llm mock --embed none demo
~~~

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
python -m pip install -e ".[dev,mcp,api]"
python scripts/build_release.py --output dist/release-build
python scripts/check_wheel_install.py --wheel-dir dist/release-build
~~~

构建脚本按白名单打包 wheel、源码 ZIP、源码分发包和 SHA-256 清单。安装检查会在仓库外的新虚拟环境验证 CLI、MCP、桌面 HTTP、共享配置与数据库。

在 Windows x64 上可额外构建安装版和便携版。准备与构建 Python 相同主次版本的官方 x64 嵌入式 Python ZIP，以及 Inno Setup 的 `ISCC.exe`，将下面的路径替换为本机路径。

~~~powershell
python scripts/build_release.py --windows --embedded-python "C:\tools\python-embed-amd64.zip" --iscc "C:\tools\Inno Setup 6\ISCC.exe" --output dist/windows-build
~~~

构建带可选 Gradio 环境的安装器时追加 `--windows-web-ui`。构建阶段准备两个运行环境，目标机安装时直接从 EXE 展开选中的组件。

## 文档

| 想了解 | 文档 |
| --- | --- |
| 界面、记忆管理与监听 | [使用说明书](docs/使用说明书.md) · [助手验收](docs/助手跨会话验收.md) |
| 安装、服务、数据迁移 | [安装部署](docs/安装部署.md) · [统一 JSON 配置](docs/统一JSON配置.md) |
| 数据模型、来源和检索链路 | [架构设计](docs/架构设计文档.md) · [项目架构与短板](docs/项目架构与短板.md) |
| 评测设置与局限 | [记忆类型实验](docs/记忆类型实验.md) |

源代码使用 [MIT 许可证](LICENSE)。项目头像为《可塑性记忆》艾拉的 AI 生成非官方二创。
