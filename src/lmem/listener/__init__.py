# -*- coding: utf-8 -*-
"""主动监听（Active Listening）子包 v2 —— 用户可选的 Agent 对话自动监听。

分层（详见各模块 docstring）：
- paths.py          监听根目录的唯一纯 resolver（全入口共用）
- fileops.py        跨进程文件锁 + JSON 原子读写 + state 事务唯一入口
- config.py         用户设置 v2：总开关 + 来源开关 + 护栏（capture_allowed）
- migration.py      v1 → v2 迁移唯一入口（仅桌面/CLI 调用；生产者只读）
- spool.py          事件收件箱：policy.lock 内复查策略后追加；完整行消费
- hook_metrics.py   hook 丢弃计数持久化 + 限频日志
- transcripts.py    Agent 转写文件 best-effort 解析（补助手侧文本）
- service.py        ListenerService：轮次状态机 + 预约/副作用锁/条件提交
- hooks_install.py  hook 安装器（独立配置路径 + 健康诊断）
- hook_main.py      hook 入口（Agent 拉起的独立进程：预检→追加→exit 0）
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lmem.listener.config import ListenConfig
    from lmem.listener.service import ListenerService

__all__ = ["ListenConfig", "ListenerService"]


def __getattr__(name: str):
    if name == "ListenConfig":
        from lmem.listener.config import ListenConfig

        return ListenConfig
    if name == "ListenerService":
        from lmem.listener.service import ListenerService

        return ListenerService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
