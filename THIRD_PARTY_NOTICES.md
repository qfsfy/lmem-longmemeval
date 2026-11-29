# 第三方材料与授权边界

本文件记录仓库内可核对的许可材料和分发范围。本次交付范围由项目负责人确认为私有仓库、团队内部使用。LMem 自有源代码适用根目录 [MIT 许可证](LICENSE)；依赖、字体、角色素材、模型和数据保留各自的来源与许可信息。

## 随源码提供的材料

| 材料 | 仓库内依据 | 发布说明 |
| --- | --- | --- |
| Saira 字体及宽度变体 | [OFL-Saira.txt](src/lmem/assets/fonts/OFL-Saira.txt)，署名 The Saira Project Authors | 随字体保留 SIL Open Font License 1.1 全文与署名；字体不适用项目的 MIT 许可。 |
| 艾拉头像及相关图标、界面截图 | `src/lmem/assets/isla-avatar*.png`、`lmem-isla*.ico`、`lmem.ico`、`docs/assets/lmem-first-note.png` | 项目记录为《可塑性记忆》角色的 AI 生成非官方二创。按负责人确认的团队内部使用范围保留，不作为本次交付阻断项。 |
| 架构图、界面代码与项目文档 | `docs/`、`src/lmem/webui/` | 随项目源码发布；其中引用或展示的第三方素材仍受各自权利约束。 |

## Python 依赖

以下是本次本机检查所装直接依赖的许可元数据摘要，版本不同可能包含不同的第三方材料。完整发行时应保留安装包中的 `.dist-info/licenses`、`LICENSE`、`COPYING` 和 `NOTICE` 文件。

| 依赖 | 本次检查版本 | 元数据中的许可 |
| --- | --- | --- |
| openai | 3.29.0 | Apache-2.0 |
| pydantic | 2.14.1 | MIT |
| PyYAML | 6.0.3 | MIT |
| numpy | 2.5.4 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| httpx | 0.28.1 | BSD-3-Clause |
| mcp | 1.30.0 | MIT |
| fastapi | 0.146.0 | MIT |
| uvicorn | 0.54.0 | BSD-3-Clause |
| gradio | 6.32.0 | Apache-2.0 |
| pywebview | 6.2.1 | BSD 3-Clause License |
| fastembed | 0.9.1 | Apache-2.0 |
| onnxruntime | 1.31.0 | MIT |

项目最低版本现为 Python 3.11，配置解析直接使用标准库 `tomllib`。`tokenizers` 的已安装元数据未提供许可字段，因此未将其列为已核验许可。该表记录直接依赖，完整运行环境还包含传递依赖和二进制组件。GitHub Actions 对当次安装的服务及嵌入依赖运行漏洞审计。

## 单独下载或本地保留的内容

- 默认源码和 wheel 不包含模型权重、LongMemEval 原始数据、用户记忆库或助手会话记录。选择下载模型或数据时，应按对应来源的许可和使用条件处理。
- Windows 便携包和安装包会包含 Python 运行时及所选依赖，构建时保留它们的许可材料。编译器、操作系统 WebView2 和可选 GPU 工具链有各自的分发要求。
- 两份本地结项交付目录、压缩包及未发布的竞赛研究脚本不在本次源码提交范围内。它们包含独立的数据、文档和二进制副本，本次源码修复不代表这些副本同步更新或获准再分发。

本次检查的结果与未覆盖范围见 [发布审查报告](docs/release-audit-2026-11-29.md)。
