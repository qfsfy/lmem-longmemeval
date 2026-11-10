# 长交互式AI记忆系统（Long-term Interactive AI Memory System）

> D.I.V.E.（赛诺菲 × 四川大学）个人赛交付 ｜ LongMemEval Oracle 统一基准评测
> 立项 2026-09-21 ｜ 当前：多版本迭代评测阶段

一套**与底层 LLM 解耦**的记忆中间层，覆盖记忆五能力（积累 / 更新 / 检索 / 复用 / 遗忘），
以多个渐进版本实现并通过 **LongMemEval Oracle 500 题**统一基准做可复现评估，
每次迭代只改一个变量，逐版本归因增益（详见 [ITERATIONS.md](ITERATIONS.md)）。

## 版本总览

2026-11-10 · **0.2.0**：CLI、桌面和 MCP 共用版本化 JSON，覆盖连接、嵌入、备用模型、超时与冷却、记忆和监听策略。桌面提供完整 JSON 编辑、校验与导入导出；使用通用服务模板和按钮查询模型。见 [统一 JSON 配置](docs/统一JSON配置.md)、[可用性与降级](docs/可用性与降级.md) 和 [发布说明](docs/发布说明.md)。

2026-11-03 工程收尾：MCP、CLI、GUI 和公开 Python API 共享记忆内核，补齐来源上下文、安装入口与资源释放。详见 [最新技术栈与交付报告](reports/closure-engineering-report-2026-11-03.md)；[11 月 2 日输入改造报告](reports/input-kernel-tech-stack-2026-11-02.md)保留为历史记录。下表分数为历史版本结果；新版尚未取得新的全量 Oracle 官方裁判得分。

| 版本 | 一句话 | 写入 | 检索 | 读取 | 状态 |
|---|---|---|---|---|---|
| V1 词法笔记 | 零 LLM 的透明基线 | 规则信息句（寒暄过滤/身份归一） | 自研 BM25 + 画像直取 | LLM 短答案 + 计数协议 | 全量 **0.782**ᶻ |
| V2 稠密语义 | +向量混合检索 | 同 V1 | BM25 ∥ bge-small 余弦 → RRF | 同 V1 | 全量 0.812ᶻ |
| V3 分层记忆 | 语义原子 + 情景保底 | LLM 记忆原子 + 规则句双层 | 混合 + 原子引文去重 | 时序/聚合读取协议 | 全量 0.840ᶻ |
| V4 路由+恢复 | 读取端两杠杆 | 同 V1 | 同 V1 | 题型路由旗舰 + 假拒答 two-pass 捞回 | 全量 0.820ᶻ |
| V5 融合旗舰 | V3 × V4 | 双层原子 | 混合 + 去重 | 路由 + 恢复 | 全量 0.898ᶻ |
| V7 GPU稠密升级 | V5 + Qwen3-Embedding-4B | 同 V5 | Qwen3-Embedding-4B(GPU) + RRF | 同 V5 | 全量 **0.906**ᶻ |
| V8.2 时序确定性 | V7 + 条件时间线 + 校准路由 | 同 V5 | 同 V7 | + 确定性时间线(仅temporal/ku) + ku走flash | sub120 0.900（vs V5 同集 0.842） |
| **V8.2 + 8B 嵌入（最佳交付）** | V8.2 + Qwen3-Embedding-8B | 同 V5 | **Qwen3-Embedding-8B(GPU,8323)** | 同 V8.2 | 全量 **0.922**ᶻ（--embed qwen8b） |
| V6 优化尝试 | 核验 + 偏好个性化 | 同 V5 | 同 V5（V6.0 曾试 embedding-3） | 路由 + 恢复 + 证据核验 | V6.0 0.838 / V6.1 0.892 / V6.2 0.894ᶻ——未超 V5，**交付 V5** |

ᶻ = 智谱口径（glm-5.3-flash 答题/判分，难题路由 glm-5.3），官方 grader prompt；
另有口径D（DeepSeek）快照：V1 0.714 / V2 0.696。正式得分由项目组以 GPT-4o judge 统一复跑。

## 🧭 小白快速上手（推荐新手，三步接入 + 可选监听）

1. **双击 `LMem桌面版.bat`** —— 首次运行自动安装依赖，打开原生桌面应用（也可以用 `启动记忆系统.bat` 走浏览器版）；
2. **导入记忆**：启动系统后到「记忆库」页点「载入示例记忆」（也可以粘贴你自己的对话）；首次默认为离线规则 + BM25（`mock` + `none`），无需密钥、GPU 或嵌入模型；
3. **连接 AGENT**：到「接入」页一键接入 **Claude Code / Claude Desktop / Cursor / Codex CLI / OpenCode / Trae / ZCode**（或任意自定义 mcp.json 路径）——自动检测配置文件、合并写入、写前备份，重启 AGENT 后即可直接说“帮我记住……”“我之前说过什么？”；
4. **主动监听（可选，两层开关默认全关）**：到「监听」页先**允许来源**、再开**总开关**（有隐私确认），并可给 ZCode / Claude Code **安装监听 hook**（安装不代替你开关）；hook 来源对话全自动被动记录、按设定轮数（默认 5 轮）存入长期记忆，其余 AGENT 走 MCP `listen_turn` 工具或 REST `POST /api/listen/turn` **主动上报**（一律归入 custom 来源，不采纳上报方自填的 Agent 名）。

自定义 API：桌面版「连接」页选择通用 OpenAI 兼容、Anthropic、Ollama 等模板，填写 Base URL 和可选密钥后点 **查询模型**，无需预先知道模型名。嵌入单独选择通用 API 模板，点 **查询嵌入模型** 后选择支持嵌入的模型。密钥支持 `ENV:变量名`；列表不受本机模型或供应商密钥影响，不支持列表查询的服务可手动输入模型名。保存后重启系统生效。

模型或嵌入服务不可用时，系统保留来源文本、规则记忆与 BM25 检索；生成失败会明确返回检索证据。配置步骤、备用服务和限制见 [可用性与降级](docs/可用性与降级.md)。接入状态可用 `run.bat connect status` 查看。

## 快速开始

配置一次，多入口共用：

```text
lmem --config ./my-config/lmem.json config init
lmem-desktop --config ./my-config/lmem.json
lmem --config ./my-config/lmem.json chat
lmem-mcp --config ./my-config/lmem.json
```

不指定路径时统一读取数据目录中的 `lmem.json`；源码模式默认为 `runs/lmem.json`。已有 JSON 优先于旧模型环境变量，显式 CLI 参数仅覆盖本次运行。完整示例见 [configs/lmem.example.json](configs/lmem.example.json)。

> **环境说明**：评测流水线只依赖轻量 Python 包，**无需 conda**（官方 LongMemEval 的
> conda 环境仅在复现其 RAG/长上下文基线时需要，本仓库只用其数据集与判分协议）。
> CUDA 仅在启用本地 llama.cpp 备用后端 / GPU 嵌入时需要。

### 1️⃣ 一键安装（仓库只含源码，依赖由脚本自动安装）

```bash
git clone https://github.com/qfsfy/lmem-longmemeval.git
cd lmem-longmemeval
scripts\install.bat --with-web --with-agent --data    # Windows
./scripts/install.sh --with-web --with-agent --data   # Linux/macOS
```

安装器通过 `pip install -e ".[可选组]"` 安装项目；所有 Python 依赖只在
`pyproject.toml` 定义。基础安装包含 CLI 与共享内核，不下载 GPU 模型。

| 安装选项 | `pyproject.toml` 可选组 | 用途 |
|---|---|---|
| `--with-web` | `ui,api` | Gradio Web GUI + REST |
| `--with-agent` | `mcp` | MCP stdio 服务 |
| `--with-desktop` | `desktop` | pywebview 桌面窗口 |
| `--with-embeddings` | `embeddings` | CPU 嵌入；首次使用可能下载模型 |
| `--dev` | `dev` | 测试与构建工具 |
| `--data` | — | 下载 LongMemEval Oracle 数据集 |
| `--with-gpu-embed` | — | 显式下载 4B 模型；Windows 同时下载 llama.cpp |

Linux/macOS 的 GPU 服务需另备本平台的 llama.cpp。`--no-gpu-embed` 保留兼容，
基础安装本就关闭 GPU 下载。无需模型的首次验证：

```text
run.bat --llm mock --embed none demo
# Linux/macOS: bash run.sh --llm mock --embed none demo
```

也可以在已有环境直接运行 `python -m pip install -e ".[mcp,api,desktop]"`。
安装后提供 `lmem`、`lmem-mcp`、`lmem-desktop` 三个命令；它们通过共享工厂构造同一个
`InteractiveMemory` 内核。`run.bat` / `run.sh` 是源码仓库兼容入口。

### 2️⃣ 启动方式总览（协议 × 嵌入档位矩阵）

```
run.bat [全局参数] <命令>            # Windows（Linux/macOS: ./run.sh）

全局参数：
  --llm {mock,openai,anthropic}  LLM 协议（未配置时默认 mock）
  --llm-model M / --llm-url URL  指定查询得到的模型名与服务地址
  --api-key KEY 或 ENV:NAME      密钥；无鉴权服务可留空
  --embed {none,openai,...}      默认 none：纯词法 BM25，无需模型
  --embed-url URL               通用嵌入服务地址
  --embed-model M               嵌入模型名
  --embed-api-key KEY 或 ENV:NAME 嵌入密钥
       qwen4b/qwen8b/small/zhipu/onnx/onnx_sub/auto 保留显式旧配置兼容

命令：demo / chat / ingest / serve / api / mcp / connect / listen / eval / judge / probe
```

| 场景 | 命令 |
|---|---|
| 无 API、无嵌入模型演示 | `run.bat --llm mock --embed none demo` |
| OpenAI 兼容协议对话 | `run.bat --llm openai --llm-url https://api.openai.com/v1 --llm-model YOUR_CHAT_MODEL --api-key ENV:MY_LLM_KEY chat` |
| Anthropic 协议对话 | `run.bat --llm anthropic --llm-url https://api.anthropic.com --llm-model YOUR_CHAT_MODEL --api-key ENV:MY_LLM_KEY chat` |
| **Web GUI**（+REST AGENT 端点） | `run.bat --llm mock --embed none serve --api` |
| 保留对话上下文的导入 | `run.bat --llm mock --embed none ingest --file dialogue.txt --conversation-id family` |
| GPU 嵌入服务 | `scripts\start_embed_server.bat`（Qwen3-Embedding-4B，端口 8322） |
| LongMemEval 评测 | `run.bat eval -- --system v7 --backend zhipu` |
| 官方口径判分 | `run.bat judge runs/v5/hyp_v5_full_zh_qe4b.jsonl` |

### 3️⃣ Web GUI 与 AGENT 接入

`lmem serve` 打开五页 GUI：**💬 对话**（带证据与检索元信息）、**🧠 记忆库**（浏览/搜索/清空）、
**📥 导入记忆**（含示例数据一键载入）、**🔌 Agent 接入**、**⚙️ 状态**。

电脑 AGENT 的三种标准链接方式（GUI 的「Agent 接入」页有可复制的完整配置）：

| 方式 | 说明 |
|---|---|
| **REST API** | `POST /chat` `/memory/add` `/memory/search`，任何能发 HTTP 的 AGENT 可用（`/docs` 有 OpenAPI 文档） |
| **MCP** | `run.bat mcp` 启动 stdio 服务；Claude Desktop / Cursor 配置见 GUI「Agent 接入」页 |
| **OpenAI 兼容** | AGENT 侧把 `POST /chat` 作为工具调用，或在系统提示注入检索结果 |

全局参数须放在子命令前。CLI、直接 MCP 和首次桌面启动在未显式配置时统一使用 `mock` + `none`；
桌面继续读取用户已保存的配置。不会因本机存在供应商密钥而自动选择模型，也不会默认探测或拉起 GPU 服务。
`YOUR_CHAT_MODEL` 需替换为查询结果中的模型 ID；密钥变量需在启动进程前设置。

状态目录：`LMEM_DATA_DIR` 可统一指定可写数据根；源码运行默认仓库 `runs/`，
wheel 安装默认用户应用数据目录。`LMEM_STORE` 单独覆盖数据库，`LMEM_LISTEN_DIR`
单独覆盖监听目录。`LMEM_ASSET_ROOT` 指向存有 `.tools/`、`.models/` 的资产根，
模型资产和运行日志可放在不同磁盘。

## 架构（共享平台 + 可替换策略）

```
src/lmem/                    # 平台层（各版本共享）
├── runtime.py               # CLI / MCP / GUI 共享配置与内核工厂
├── memory/input_pipeline.py # 原文保留、结构边界、预算窗口和重叠上下文
├── memory/sources.py        # 原文版本、抽取尝试、来源引用与待解析输入
├── memory/schema.py         # 记忆卡：双时间轴 valid_from/to + observed_at，失效不删除
├── memory/store.py          # SQLite + 进程内 BM25（Okapi，中英混合分词+轻词干化）
├── llm/client.py            # OpenAI 兼容后端（DeepSeek/GLM/本地 llama-server）+ Mock
├── evals/                   # Oracle 适配器（按干草堆分组建库）、分层抽样
systems/
├── v1_lexical.py            # 规则写入 / BM25 检索 / 计数协议 prompt
├── v2_dense.py              # fastembed bge-small + RRF 混合
├── v3_layered.py            # LLM 原子抽取 / 双层写入 / 冲突失效 / 容量遗忘
├── v4_route.py              # 题型→模型路由 / 假拒答 two-pass 恢复
├── v5_fusion.py             # V3 写入 × V4 读取
└── judge_official.py        # 官方 5 模板 grader prompt（vendored，注明出处）
scripts/ + run.py            # 评测驱动与统一入口
runs/                        # 各版本 JSONL / records / 判分结果
```

工程自检：`python -m pytest tests -q`，`python -m build --wheel`，
`python scripts/check_wheel_install.py --wheel-dir dist`。最后一步会建立干净虚拟环境、
真正安装 wheel，并在源码目录之外检查 CLI、MCP、共享内核和桌面静态资源；
需要安装包下载网络，不调用模型 API。CI 在 Windows/Linux 的 Python 3.10、3.12 上运行。
这些检查不替代 Oracle 全量官方裁判评分。

## 与 LongMemEval 的关系（诚信声明）

- 数据与判分协议来自官方 [xiaowu0162/LongMemEval](https://github.com/xiaowu0162/LongMemEval)：
  `evaluate_qa.py` 的 5 类 grader prompt 逐字引用（`systems/judge_official.py` 顶部注明）；
- 记忆系统本体（写入/存储/检索/更新/遗忘/读取协议）为**独立设计**，未复用任何开源记忆框架代码；
  参考过的思路（RAG 混合检索、生成式智能体记忆流、TimeAware 查询剪枝）在 ITERATIONS.md 中标注了取舍；
- 无任何针对题目的硬编码/特判；检索与读写策略对所有题目统一生效（records 含逐题检索证据，可审计）。

## 文档索引

| 文档 | 内容 |
|---|---|
| [docs/架构设计文档.md](docs/架构设计文档.md) | **架构图、记忆数据模型、写入/更新/检索/遗忘流程、选型理由与已知局限**（交付物 #2） |
| [docs/接口文档.md](docs/接口文档.md) | 当前接口、共享内核、来源数据、REST/MCP 与评测协议 |
| [docs/使用说明书.md](docs/使用说明书.md) | **详尽使用说明书**：安装/三种入口/桌面版与Web GUI/Agent接入/记忆管理/模型切换/评测复现/FAQ |
| [docs/可用性与降级.md](docs/可用性与降级.md) | 通用模型模板、按钮查询、独立嵌入配置、备用服务和故障行为矩阵 |
| [ITERATIONS.md](ITERATIONS.md) | **每次迭代的技术栈选择理由、被否方案、得分与失败模式** |
| [research/](research/) | 立项调研（基准/开源仓库/论文/幻觉抑制/harness 设计） |
| [reports/](reports/) | 评估报告（配置、Overall、分题型、成本、失败模式） |
| runs/ | 评测产物：`hyp_*.jsonl`（交付格式）、逐题 records、判分明细 |

## 交付物对照（手册 1.5）

1. **可运行代码**：本仓库，`run.py` 一键评测 + `lmem` CLI/UI 交互入口
2. **架构设计文档**：ITERATIONS.md（选型理由/取舍）+ 本 README 架构节
3. **Oracle JSONL**：`deliverables/`（500 题 `question_id` + `hypothesis`）
4. **评估报告**：`reports/evaluation_report.md`
5. **答辩材料**：`答辩材料/`（答辩文档.md / 答辩文档.docx / 答辩PPT.pptx，生成脚本在 `答辩材料/build/`）
