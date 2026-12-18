# 统一 JSON 配置

适用版本：LMem 0.2.0。更新：2026-11-10。

CLI、桌面、MCP、由 CLI 启动的 Gradio / REST 使用同一份版本化 JSON。桌面「连接」「监听」表单和「配置」页都修改这份文件。完整模板见 [lmem.example.json](../configs/lmem.example.json)，机器可读约束见 [config.schema.json](../src/lmem/schemas/config.schema.json)。

## 文件位置与优先级

选择文件的优先级为 `--config PATH` → `LMEM_CONFIG` → 数据目录中的 `lmem.json`。数据目录由 `LMEM_DATA_DIR` 指定；未设置时，源码模式使用仓库 `runs/`，安装模式使用用户应用数据目录。

```text
lmem --config ./my-settings/lmem.json config init
lmem --config ./my-settings/lmem.json chat
lmem-desktop --config ./my-settings/lmem.json
lmem-mcp --config ./my-settings/lmem.json
```

同一份有效 JSON 存在后，旧 `LMEM_LLM*`、`LMEM_EMBED*`、`LMEM_FALLBACK*`、`LMEM_STORE` 等变量不会覆盖文件中的设置。CLI 的显式模型、嵌入和 `--store` 参数可临时覆盖本次运行，不改原文件。`ENV:NAME` 密钥引用仍在进程启动环境中解析。

`storage.path` 的相对路径以 **JSON 文件所在目录** 为基准，不随启动工作目录变化。显式 `--store` 的相对路径以调用时工作目录为基准。`:memory:` 表示临时数据库，进程结束后不会保留。

首次没有共享 JSON 时，读取同目录的旧 `api_profiles.json`、合法 v2 监听策略以及显式 `LMEM_*` 设置进行迁移；旧桌面连接优先于旧模型环境变量。迁移不删除旧文件。`config init` 或桌面首次启动会保存共享文件；此后以共享文件为准。不会根据其他软件的配置、供应商 Key 或 GPU 资产自动选择模型。

## 文档结构

所有字段均有默认值，可从 `{ "version": 1 }` 开始；加载后补齐。未知字段、错误类型、不支持的版本、不合法 URL、重复连接名称和非法活动连接引用会被拒绝。JSON 不支持注释、尾逗号、重复键或非有限数值。

| 节 | 用途与默认值 |
|---|---|
| `version` | 文档版本，当前固定为 `1` |
| `profiles` | 连接数组；默认只有离线规则，协议 `mock` |
| `active_profile` | 活动连接名称；`null` 表示离线，允许没有连接 |
| `embedding` | 独立嵌入连接；`tier="none"` 默认使用 BM25 |
| `fallback` | 显式备用模型；默认 `enabled=false` |
| `resilience` | 模型与嵌入超时、故障冷却、索引等待和重试间隔 |
| `memory` | 证据预算、容量、冲突替换、读取触达和衰减策略 |
| `storage` | 基础数据库路径，默认 `interactive.sqlite3`；`space` 默认 `default` |
| `listener` | 总开关、来源开关、入库轮数、轮询和容量限制；默认全部关闭 |

连接项包含 `name`、`protocol`、`base_url`、`model`、`api_key`、`note`、`preset`。协议为 `mock`、`openai` 或 `anthropic`。`embedding` 使用 `tier` 代替协议；新配置使用 `none` 或 `openai`，旧嵌入档位保留兼容。`fallback` 支持 `openai`、`anthropic`，必须显式启用并设置地址和模型后才会调用。

模板不会列出固定模型名。桌面「查询模型」和「查询嵌入模型」仅需要服务地址及其要求的密钥；查询成功后选择模型，也可以手动输入。配置文件允许保留未完成的连接草稿，运行时按现有降级链处理未配置的服务。

### 降级参数

| 字段 | 默认秒数 | 行为 |
|---|---:|---|
| `resilience.llm_timeout_s` | 15 | 单次模型请求预算，含限流等待；主服务与备用分别使用 |
| `resilience.operation_timeout_s` | 30 | 整次操作共享的 LLM 预算，覆盖分段抽取、主备切换、生成和核验 |
| `resilience.llm_cooldown_s` | 300 | 模型失败后冷却，主服务与备用分别计时 |
| `resilience.embedding_timeout_s` | 15 | 通用嵌入请求超时 |
| `resilience.embedding_cooldown_s` | 30 | 查询嵌入失败后暂用 BM25 |
| `resilience.index_wait_s` | 2 | 查询等待索引准备的上限 |
| `resilience.index_retry_min_s` | 5 | 后台索引重建失败后的初始等待 |
| `resilience.index_retry_max_s` | 60 | 后台索引重建失败后的最大等待 |

单次模型请求使用单次预算和整次操作剩余预算中的较小值。数据库锁等待、本地索引和已在进行的 I/O 也会影响操作总耗时。各项范围见 Schema，最大重试间隔不能小于最小间隔。

主模型失败时尝试显式备用；备用也不可用时保存原文并使用规则记忆，回答返回检索证据。嵌入失败、索引未就绪时使用 BM25。故障恢复在冷却结束后的实际请求中判断，不宣称自动验证全部服务已恢复。

收到明确的否定核验时，问答返回检索记录。持久化空间中的失败抽取从当前来源修订进入恢复队列，内核运行时按窗口补抽取。

### 记忆策略

默认将完整消息和待确认引文暂存在主库旁边的 `<主库文件名>.archive.sqlite3`。配置只需指向主库。升级旧空间前应退出旧版并备份，升级后两库须成对恢复。

| 目标 | memory 下的配置 | 效果 |
|---|---|---|
| 短时保留 | `source_retention_minutes: 30` | 默认值。成功抽取后按分钟计时，可设 1 到 10080。重放不会延长到期时间。 |
| 只为抽取暂存 | `source_retention_minutes: 0` | 提取完成即清除正文，禁用自动回查和主动摘录。 |
| 完全不写原文库 | `derived_only: true` | 只适用于独立的纯派生空间，须关闭原文摘录。抽取失败时需调用方重新提交。 |
| 关闭自动回查 | `source_recall: false` | 保留策略不变，禁用主模型因缺少细节而回查。 |
| 兼容长期归档 | `source_retention_minutes: null` | 对新记录不设到期时间，允许使用旧归档。 |

在临时保留模式下，后台抽取或重试中的原文从写入时起最多保留 24 小时，超过期限后无法自动恢复。成功后的清理保留事实、去重摘要和引用位置。清理在运行中定期执行，也在打开记忆库和访问时执行。调整时长仅影响新写入的内容，已有期限继续有效，旧版无期限归档不自动删除。监听器会在成功入库并提交消费进度后清除收件箱中已处理的正文，保留行号。未处理的输入、失败重试和未写完的尾行仍可能暂存。清理不涉及旧版监听归档、宿主聊天记录及备份，也不保证存储介质物理擦除。

`source_recall` 默认为 true。普通问答由主模型先读事实。仅当它明确拒答、问题需要具体细节、存在匹配且仍可用的关联事实并且本轮还有输出预算时，才会用最多一个完整句子补答。可用原句将送至当前配置的主模型，启用核验时还会送该模型核验一次。无关联、失效、被遗忘或过期时不扩展检索，不发给备用模型或嵌入服务。临时模式不自动回查升级前无期限的归档。自动回查与写入期间的消歧及历史更新处理相互独立。

桌面和网页版仅展示精炼事实。归档空间的程序接口可另行设置 `memory.source_excerpts=true`，将按问题检索的短原文与事实卡一起纳入证据预算。默认值为 `false`。详见[存储与评测接口](接口文档.md#评测契约)。

`memory.excerpt_ranking` 默认为 `passage`。可设置为 `dialogue`，让排序兼顾说话人、同一会话相邻轮次及多个相关会话。这两种策略的 `memory.excerpt_limit` 默认为 6，可设为 1 到 14。超过 6 时，搜索与问答均启用完整会话保护。每个摘录最多 480 字符，最终提示仍受 `memory.evidence_tokens` 约束。

`memory.repair_replies` 控制写入时的助手列表补充抽取，默认关闭。开启后，如果主抽取完全漏掉一条有明确分项的助手答复，每段会话最多额外调用一次抽取模型，输出上限为 1,152 token。只检查本次写入时尚在暂存区的发言。失败时保留主抽取结果。它不会开启原文回查或延长保留时间。需要严格控制调用量时保持关闭。关闭后保存，配置文件会省略这个字段。

记忆库默认显示分型标签。`memory.typed_memory` 控制问答和搜索的分型重排，默认关闭。也可在桌面「系统配置 → 记忆检索与问答预算」中开启。内核按主题、发言者和问题意图调整前八条候选。要让“刚才”等追问优先匹配同一对话的近期事实，请在读写时传入一致的 `conversation_id`。单项追问命中工作记忆时，作答只用这些证据。搜索以及比较、汇总问题保留更广的候选。此功能无需开启原文摘录。详见[记忆类型与检索实验](记忆类型实验.md)。

`memory.adaptive_retrieval` 控制实验性的本地证据筛选。默认关闭，可独立于分型重排使用。明确的个人字段问题优先选取匹配的个人事实。普通查找若有明确主题且候选较多，会保留前六条和相关证据，尝试减少其余内容。比较、汇总、历史查询和含摘录的证据包保留原预算。该功能不会提高 `evidence_tokens` 或 `answer_max_tokens`。关闭后保存，磁盘配置会省略这个字段，以便旧版读取。详见[实测及回退步骤](记忆质量与回退.md)。

`dialogue_fused` 先选择最多 12 个不同来源轮，再从这些轮次中选择最多 4 个补充摘录，适合包含长列表或数量的回答。每轮最多 3 段，各段之间保留至少一个完整词或非拉丁文字字符。补充摘录不会把该会话的引用字符比例推过 90%。每个摘录单独保留角色、日期与原文偏移，事实卡及摘录共用总证据预算。

安装 wheel 的 `embeddings` 可选依赖后，可使用随包的 BGE16 预设。它选择本地 BGE-small 英文嵌入、16 个摘录位置及 3200 个估算证据 tokens。模型运行需要可用的 FastEmbed 模型缓存，缓存路径可通过 `FASTEMBED_CACHE_PATH` 指定。预设可与现有共享配置合并，保留其中的生成模型与存储位置。

```python
import json
from importlib.resources import files
from pathlib import Path
from lmem.runtime import RuntimeConfig

path = Path("lmem.json").resolve()
settings = json.loads(path.read_text(encoding="utf-8"))
preset = json.loads(files("lmem").joinpath("presets", "bge16.json").read_text(encoding="utf-8"))
for section in ("embedding", "memory"):
    settings.setdefault(section, {}).update(preset[section])

with RuntimeConfig.from_document(settings, config_path=path).create_memory() as memory:
    result = memory.answer("What figures did we record for the workshop?")
    for item in result["evidence"]:
        print(item["content"], item.get("source_refs", []))
```

若只运行来源检索对照，可通过 `memory.capture_source_session(session)` 导入经授权的会话原文。一般写入入口 `memory.ingest_session(session)` 还会派生事实卡。`meta.source_excerpt_retrieval.mode` 返回实际走到的路径，`hybrid` 表示向量与词法检索均成功，`bm25_fallback` 表示本次采用词法回退。

`memory.verify=null` 使用内核默认值：真实模型开启证据核验，离线规则关闭。`evidence_tokens=6000` 是启发式证据预算；`capacity=400` 是记忆卡容量，设为 `null` 可关闭容量淘汰。`supersede_on_conflict=true` 允许冲突信息按既有规则替换；`touch_on_answer=true` 记录回答中的使用触达。

#### 思考模式与单轮回答

检索输入和回答输出分别计量。默认的 `memory.evidence_tokens=6000` 只控制送进提示词的记忆证据。提高它会增加输入量，无法为思考留出更多输出空间。[OpenAI 推理指南](https://developers.openai.com/api/docs/guides/reasoning)和 [Anthropic 扩展思考指南](https://platform.claude.com/docs/en/build-with-claude/extended-thinking)说明了思考如何占用输出额度。模型可能在写出第一句正文之前就耗尽额度。

| 字段 | 默认值 | 用途 |
|---|---|---|
| `memory.answer_max_tokens` | `8192` | 单轮生成额度，允许 64 至 65536 的整数。主模型、备用模型、截断补试、拒答复查和修订共用，包含模型计入输出的思考 token。 |
| `memory.answer_timeout_s` | `null` | 单轮问答的时间上限。可填大于 0 且不超过 600 的秒数，单独覆盖生成请求和整轮操作的超时，不影响写入。外部调用方设置的更早截止时间仍然有效。 |

普通回答默认先申请 1024 个输出 token。连接已通过 `extra_body` 明确开启思考时，首答可以直接使用剩余额度。若单次可用额度不超过 2048，也直接使用该额度。连接中更低的单次输出上限仍然有效。对 Anthropic 的手动思考模式，系统会在额度内给正文预留空间。当单次上限不超过 1024 时，无法同时满足最小思考额度和正文空间，系统会省略手动思考参数。

如果模型报告长度截断，或只返回思考且没有正文，系统在剩余额度能提高单次上限、时间也充足时最多补试一次。默认首轮用完 1024 后，补试最多可用 7168。仍未完成时显示检索证据，不采用残缺的 JSON，也不会因此让后续请求进入服务冷却。

默认沿用 `resilience` 的 15 秒单请求和 30 秒整轮时限。明确开启思考或截断补试时，默认单请求可使用整轮剩余时间。手动缩短的超时仍然有效。若经常超时，可单独执行 `lmem config set memory.answer_timeout_s 90`。若经常达到输出上限，可先降低供应商支持的思考强度，或按需执行 `lmem config set memory.answer_max_tokens 12288`。配置变更后重新启动记忆系统。

回答结果的 `meta.answer_attempts` 和 `meta.answer_retried` 分别记录生成尝试数、是否因输出不足补试。`meta.usage` 累加生成请求返回的输入和输出用量。服务未提供可用的输出计数时，系统按该次申请上限扣减剩余额度，并标记 `meta.answer_usage_incomplete`。补试会再次发送提示词，输入、独立核验和抽取均可能另外计费。网络中断时无法确认服务端实际用量，账单以供应商为准。

#### 证据核验

`memory.verification_strategy` 选择核验方式。两种设置共用首答提示和证据预算。`memory.verify=false` 会跳过模型核验。

| 设置 | 开启模型核验时的行为 |
|---|---|
| `legacy`（默认） | 普通问答将草稿和本次证据一起核验，明确否决时展示检索记录。兼容入口 `MemoryHarness` 沿用已配置的覆盖率和置信度门限。 |
| `claims` | 按结论核对标注的来源，检查未归属的正文。明确发现问题时可用同一批证据修订一次。普通问答和 `MemoryHarness` 均支持。 |

Python 可用 `memory.answer(question, verification_strategy="claims")` 仅切换本次查询。旧 Harness YAML 在顶层设置 `verification_strategy`。普通问答的 `meta.reader_verification` 和 Harness 的 `reader_verification` 返回所用策略及核验、修订结果。

`memory.decay` 包含 `enabled=false`、`temperature_days=180`、`retention_floor=0.05`、`utility_alpha=0.2`。衰减改变检索排序，不直接删除记忆。共享文件存在后，这些设置不再被旧 `LMEM_DECAY_*` 覆盖。

### 监听策略

`listener.version=2` 是监听策略版本，与文档外层版本独立。只有 `enabled=true` 且对应 `sources` 为 `true` 才允许捕获。来源包括 `zcode`、`claude-code`、`claude-desktop`、`cursor`、`codex`、`opencode`、`trae`、`custom`。

默认每 5 轮入库、120 分钟闲置归档、3 秒轮询、30 秒回填间隔，单会话 5 MiB、收件箱 200 MiB；默认要求消费者存活。`max_turn_chars` 仅保留旧字段兼容，原文不按该字段截断，实际容量由字节配额控制。

监听目录继续保存 spool、状态、锁和心跳；`config-source.json` 只记录共享文档路径，不是第二套策略。绑定后，旧 `listener/config.json` 不再作为运行策略来源。共享文档或引用损坏、删除时捕获关闭，不回退到可能已经过期的开启状态。

配置旁的 `lmem.json.bound.json` 只记录已初始化这一事实，不包含任何配置值或密钥。它防止共享文件意外删除后重新迁移旧授权。此时 `config init` 会拒绝自动初始化，需显式执行 `lmem --config <路径> config repair --force` 恢复离线文档，再重新配置。

## CLI 管理

```text
lmem config init
lmem config show
lmem config validate
lmem config schema --output lmem.schema.json
lmem config set resilience.llm_timeout_s 10
lmem config set listener.enabled false
lmem config set memory.capacity null
lmem config export lmem.redacted.json
lmem config import lmem.edited.json
lmem config repair --force
```

`show`、`export` 默认脱敏；只有显式 `--show-secrets` 才输出明文密钥。`set` 的值是 JSON，布尔值为 `true/false`，字符串需要 JSON 双引号。`profiles.0.model` 可修改数组中第一项。

`import` 校验完整文档并检查读写期间的版本冲突。`repair --force` 用离线恢复配置修复无效文件，先保留原文件备份；可解析的合法数据库路径保留，并关闭容量淘汰。不要用它代替编辑仍可恢复的设置；修复后应检查 `storage.path`。

## 桌面结构化接口

桌面「配置」页可直接编辑、校验、导入、导出 JSON 和下载 Schema。编辑器不会因状态轮询覆盖未保存修改。磁盘文件被 CLI 或另一桌面实例更新后，保存旧版本返回冲突，须重新读取后合并。

| HTTP 接口 | 请求 / 返回 |
|---|---|
| `GET /api/config` | 返回 `document`、`path`、`revision`、`source`、`valid`、`diagnostics`、`restart_required` |
| `GET /api/config/schema` | 返回 JSON Schema |
| `POST /api/config/validate` | 请求 `{ "document": {...} }`；只校验，不保存，返回正规化的脱敏文档 |
| `POST /api/config` | 请求 `{ "document": {...}, "revision": "读取时的版本" }`；原子保存后返回新快照 |

编辑器和文件导入也可使用 `document_text` 传递原始 JSON 文本，服务端会拒绝重复键，避免解析器提前吞掉重复字段。文档保存大小上限为 2 MiB，超过上限不会覆盖已有配置。

缺少 revision 或并发冲突返回 HTTP 409；字段、类型或文档错误返回 400。`replace_invalid=true` 仅用于明确修复已有无效文件，会先备份原始字节。默认读取、校验不会覆盖坏文件。接口只由本机桌面 HTTP 服务提供，沿用 Host / Origin 校验。

明文密钥显示为 `<redacted:keep-existing>`。占位符只在同名连接、同协议和同服务地址下恢复旧值；改名、换地址或导入到新机器时要重新填密钥或 `ENV:NAME`。空字符串明确表示清除。普通连接表单为方便编辑，仍使用「留空保留同端点密钥」和显式清除选项。

模型、嵌入、记忆和存储修改后，桌面需重新启动系统，CLI / MCP 在下次启动时读取；监听策略对后续捕获立即生效。更换数据库路径不会搬迁旧数据库。重启失败时保留原运行实例及数据，并报告失败。

## 接入其他 Agent

默认一键接入同时传递 `LMEM_CONFIG` 的绝对路径和固定的 `LMEM_SPACE`。修改共享文件中的模型等配置后，重启接入应用即可读取新值；修改 `storage.space` 不会改变已有连接的空间，需重新接入才能更新其绑定。存在显式 CLI 覆盖时，为该连接保存完整 JSON 快照至 `connections/`，再传递该文件路径与空间，避免把临时选项写回主配置。快照是独立连接设置，后续主文件修改不会自动改变快照。

## 边界与故障处理

配置采用严格验证、跨进程事务锁、临时文件原子替换及 revision 检测。保存失败不把未落盘值当作运行配置。损坏文档启动时关闭模型、嵌入和监听；可解析时保留独立验证合法的数据库路径和空间，并暂停容量淘汰。无法确认存储身份时使用临时内存库，不打开其他空间的持久数据库；此模式的数据不会持久化，需先修复存储路径与空间再恢复业务。

`storage.space` 使用 `default` 或用户指定的空间 ID。进程空间选择优先级为 `--space` → `LMEM_SPACE` → 此字段；这是明确的数据范围绑定，旧模型环境变量规则保持原样。命名空间的实际数据库位于基础路径旁的独立目录；已运行实例不会随配置选择变化而换库。空间查询、桌面操作和完整边界见 [记忆空间与隔离](记忆空间与隔离.md)。

数据库不可写、磁盘满、数据库损坏、进程无法运行等情况会如实报错；模型降级无法替代可靠存储。离线规则与 BM25 提供基础可用性，不保证达到模型语义理解能力。

`configs/default.yaml` 与 `HarnessConfig` 保留给历史 Python API / 评测实验，实验版本的路由与判分参数不属于产品 JSON 启动配置。CLI 产品命令、桌面和 MCP 的模型、降级、记忆及监听设置均走本文档约定。
