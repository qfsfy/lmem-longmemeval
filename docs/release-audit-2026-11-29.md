# 2026-11-29 发布前最终审查

本次按负责人确认的**私有仓库、团队内部使用**范围检查。起始提交为 `98a39eb`，修复版本为 **0.2.2**，避免与已有 0.2.1 交付包混淆并确保 pip 能识别升级。审查期间原有未提交文件已单独识别。三个 GPT-6.2-Sol 子代理分别检查安全与技术合规、架构与打包、核心正确性；主代理复核改动并执行整体验证。

## 本轮修复

| 优先级 | 原问题与影响 | 处理与验证 |
| --- | --- | --- |
| P1 | REST 可在未设置令牌时绑定非回环地址，客户端可自行构造 Host 头访问记忆 | 非回环启动强制 `LMEM_API_TOKEN`；恒定时间令牌比较；增加 Origin 检查及回归测试。 |
| P1 | Gradio 公网分享和非回环监听没有登录限制 | 强制配置 `LMEM_UI_USERNAME` / `LMEM_UI_PASSWORD`，传给 Gradio 鉴权；关闭向远端显示内部异常。 |
| P1 | 遗忘确认把空批准列表当成全部批准；修改和审计分开提交 | 空列表拒绝执行；计划、遗忘、审计按事务提交；验证失败回滚及重试。 |
| P1 | 重置后旧遗忘令牌仍可能有效，相同预览覆盖同一计划哈希 | 执行时核验数据库计划状态；哈希加入独立请求 ID；确认过程串行化。 |
| P1 | 卡片插入前先提交重新学习记录，插入失败留下错误审计 | 卡片写入、墓碑检查及重新学习记录合并为同一写事务。 |
| P2 | 并发引用同一搜索结果可重复强化，引用集合持续增长 | 以锁保护检查和写入；引用集合随有限容量的搜索条目一起淘汰。 |
| P2 | REST 错误字段类型产生 500，字符串布尔值可能改变执行语义 | 字符串、列表和布尔值显式校验；错误输入返回 422；验证不会调用内核。 |
| P2 | 多个 REST 服务通过全局端口环境变量互相影响 Host 校验 | Host 和端口归属服务实例，双端口回归通过。 |
| P2 | 嵌入服务探活接受非 HTTP 协议 | 使用 HTTPX，仅支持 HTTP(S)，保持超时并禁止自动重定向；旧缓存 MD5 明确为非安全用途。 |
| P2 | 安装环境存在已知漏洞依赖，旧依赖约束允许重新装入受影响版本 | 升级并提高依赖安全下限；升级 pip；加入 CI 审计。见下表。 |
| P2 | 启动脚本中英文混用，源码分发包遗漏 v2 素材和发布测试 | 统一英文入口；补齐资源、测试、安全说明和第三方材料；采用白名单构建。 |

核心代码位置：[REST](../src/lmem/agent_api.py)、[Gradio](../src/lmem/ui/app.py)、[遗忘](../src/lmem/memory/forget.py)、[存储](../src/lmem/memory/store.py)、[MCP 引用](../src/lmem/mcp_server.py)。

## 依赖与安全扫描

修复前的本机环境扫描记录为 6 个包、66 条漏洞记录，按“包名 + 公告 ID”去重为 63 条。扫描器记录数量不等于可利用路径数量。修复后重新扫描 101 个分发项，其中本项目 editable 安装跳过，100 个第三方包**未检出已知漏洞**。`pip check` 返回 `No broken requirements found`。

| 包 | 检查前版本 | 本轮采用的最低安全约束 |
| --- | --- | --- |
| Brotli | 1.2.0 | 1.2.1 |
| certifi | 2026.7.22 | 2026.10.19 |
| filelock | 4.1.1 | 4.2.1 |
| opentelemetry-api | 1.45.1 | 1.45.2 |
| Pillow | 12.3.0 | 13.0.0 |
| pip | 26.1.2 | 26.2，安装与验收时升级 |

为允许 Pillow 13，Gradio 最低为 6.32.0，FastEmbed 最低为 0.9.1。项目最低 Python 从 3.10 升到 **3.11**。另外提高 MCP、Starlette、python-multipart、PyJWT、setuptools 和 pytest 的已知安全版本下限；配置解析使用标准库 `tomllib`。上游依据：[Pillow 公告](https://github.com/python-pillow/Pillow/security/advisories/GHSA-4558-3h8r-v8xp)、[Certifi 公告](https://github.com/certifi/python-certifi/security/advisories/GHSA-6q48-6c7w-9gw2)、[Brotli 1.2.1](https://github.com/google/brotli/releases/tag/v1.2.1)、[Gradio 元数据](https://pypi.org/pypi/gradio/6.32.0/json)、[FastEmbed 元数据](https://pypi.org/pypi/fastembed/0.9.1/json)。

- 凭据扫描覆盖 5,235 份工作区及归档文本，以及 Git 全历史 53 个提交中的 637 个候选文本对象；模式检查及本地密钥值比对无确认命中。提交前又对暂存区 194 个文件与本机凭据值进行了核对，无命中。没有将密钥值写入报告。大型数据库和二进制不属于文本扫描范围。
- Bandit 修复后为 0 个高等级、14 个中等级、35 个低等级提示。14 个中等级提示来自通配监听地址判断和动态 SQL 结构；人工核对后，前者有启动鉴权限制，后者的表列结构来自代码常量、外部值使用绑定参数。35 个低等级提示涉及降级与清理、评测采样、无 shell 的本机子进程调用，交叉复核未发现可达安全问题。仍保留工具提示，不将静态检查写成“零风险”。
- SQLite、配置、备份和监听原文受本机文件权限保护；空间隔离是数据组织边界。产品是团队信任环境下的记忆工具，未实现公开多租户服务的账号隔离。详细运行边界见 [安全说明](../SECURITY.md)。

## 结构、命名与打包

代码已经按职责组织：`src/lmem` 管理入口、配置、领域模型、监听和界面；`systems` 承担共享运行内核、索引及评测实现。两个包均安装进 wheel，避免入口依赖仅存在于源码目录的模块。`scripts`、`tests`、`configs`、`docs` 分别存放运行与构建工具、回归测试、示例配置及说明材料。现有模块并非完全单向分层，`systems/interactive.py` 仍承担较多编排职责，这是维护上的后续工作，本轮不进行大规模搬迁。

| 原入口 | 新入口 |
| --- | --- |
| `LMem桌面版.bat` | `start_desktop.bat` |
| `启动记忆系统.bat` | `start_web.bat` |

其余 `run.py`、`run.bat`、`run.sh`、安装脚本、服务脚本与 Windows 便携入口均为英文名。快捷方式需要更新目标。中文文档名保留。

发行包按 Git 候选文件与打包白名单共同筛选。模型、原始评测数据、用户数据库、私密配置、实验输出、重复交付目录和 9 个未发布竞赛脚本保留本地并排除。后者依赖未发布的研究代码或数据，不混入可运行产品。源码 ZIP、sdist、wheel 包含字体许可和第三方说明，并生成 SHA-256 清单。

两份原始本地交付 ZIP 的自带清单分别通过 252/252、304/304。轻量交付的当前解压副本已有架构文档哈希变化，不能视为原 ZIP 的完整复刻。本次修复以仓库源码和新构建产物为准；旧交付副本未被覆盖。

头像按负责人确认的私有团队使用范围原样保留，不作为本次交付阻断项。Saira 的 OFL 全文继续随字体分发，其他材料说明见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。

## 验证结果

- 本机 Windows、Python 3.14.6：22 个发布测试文件，**219 passed**，包括鉴权、错误输入、遗忘回滚、重置失效和并发引用回归。
- 依赖升级后完整测试通过；`pip check` 无冲突；依赖漏洞复扫无已知命中。
- `git diff --check`、Windows 启动入口 `--help` / `--version`、Shell 语法检查通过。
- 193 个 Git 选定文件组成源码 ZIP；解压后 219 项测试通过。sdist 重建的 wheel 与直接构建 wheel 的成员名和逐文件字节一致。155 个本地文档链接目标全部存在且属于打包范围；可运行文件名均为英文。
- 仓库外新虚拟环境安装 wheel，通过 CLI 写入及配置、MCP stdio 工具、桌面 HTTP 静态资源和共享数据库验收。
- Windows 0.2.2 基础安装包编译通过；便携包 CRC、运行清单、许可文件和校验和通过。内置 Python 3.14.10，CLI 版本、离线配置及写入、MCP stdio 读取同库数据通过。安装器未实际安装，未配置 Authenticode 签名；可选 with-web 安装变体未构建。
- CI 已设置 Linux / Windows × Python 3.11 / 3.12，运行发布构建、回归、独立 wheel 安装，并审计服务与嵌入依赖。

新检出目录可复核：

```sh
python -m pip install --upgrade "pip>=26.2"
python -m pip install -e ".[dev,mcp,api,ui]"
python -m pytest -q tests
python scripts/build_release.py --output dist/release-build
python scripts/check_wheel_install.py --wheel-dir dist/release-build
```

此次未重新跑真实付费模型、完整 LongMemEval、长期监听负载或 macOS 原生窗口。现有实验成绩保持原口径，未因代码测试通过而上调。依赖漏洞结果仅适用于本次安装版本与当次公告数据；后续安装由 CI 继续审计。
