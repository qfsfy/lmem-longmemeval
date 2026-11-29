# LMem 安全说明

- 桌面版、REST 和 Gradio 默认监听本机回环地址。MCP 默认在当前用户下通过 stdio 运行。
- REST 非回环监听要求设置 `LMEM_API_TOKEN`。受保护的操作需要 `Authorization: Bearer <token>`。健康检查和接口文档可公开访问，并且健康检查会返回空间名称和运行状态。远程连接请使用 HTTPS 反向代理或 SSH 隧道，以保护令牌和记忆内容。
- 使用第三方 ASGI 服务器承载 `create_app()` 时，由部署方将监听地址限制在本机回环或设置 `LMEM_API_TOKEN`。回环服务仍可被本机进程访问。LMem 依赖操作系统权限与部署边界保护本机数据，应用鉴权面向可信操作者，记忆空间不提供多租户安全隔离。
- Gradio 使用 `--share` 或非回环监听时，必须设置 `LMEM_UI_USERNAME` 和 `LMEM_UI_PASSWORD`。每个登录用户均能操作当前记忆空间和助手接入配置。仅向有权管理本机 LMem 的用户提供凭据，并通过加密连接访问。
- 本地记忆以 SQLite 文件保存，并可能包含原始会话、派生卡、模型响应和向量。请保护数据库、备份、配置文件和日志的操作系统访问权限。配置远端模型或嵌入服务时，处理请求可能将相关会话、记忆或查询提交给相应服务。
- 如果仓库已启用 [GitHub 私下报告](https://github.com/qfsfy/lmem-longmemeval/security/advisories/new)，请提交受影响版本和影响说明。否则请在 [GitHub Issues](https://github.com/qfsfy/lmem-longmemeval/issues) 请求维护者提供私下联系方式，公开内容中请省略可复现细节、密钥和记忆数据。
