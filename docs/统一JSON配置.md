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

`memory.verify=null` 使用内核默认值：真实模型开启证据核验，离线规则关闭。`evidence_tokens=6000` 是启发式证据预算；`capacity=400` 是记忆卡容量，设为 `null` 可关闭容量淘汰。`supersede_on_conflict=true` 允许冲突信息按既有规则替换；`touch_on_answer=true` 记录回答中的使用触达。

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
