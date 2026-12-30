# Changelog

本项目的所有重要改动都记录在这里。

格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循[语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### 新增

- 工具调用（W5）：`packages/agent/tools/` 5 个工具（`search_docs` / `get_ticket` / `create_ticket` / `check_order` / `escalate_to_human`），统一 Pydantic 参数校验、JSON 解析、超时、结果裁剪、可读错误 JSON 回传与按用户权限隔离
- 手写 Function Calling 循环 `run_agent`：多工具调用、未知工具/报错回传模型、最大步数保护
- 结构化输出 `complete_structured`：去代码围栏/前后散文、Pydantic 校验、校验错误回喂模型重试；新增路由判断 `RouteDecision` 与建单判断 `TicketDecision` 模型
- 非流式补全 `acomplete`：与流式共用并发信号量、超时与指数退避重试
- LangGraph 单 Agent 工单处理图（W6）：路由判断（是否检索）→ 知识库检索 → ReAct 工具循环（`Send` 并行工具分支）→ 建单判断 → 建单
- 循环治理：最大步数 `agent_max_steps`、重复调用检测 `agent_max_repeat_calls`、整轮超时 `agent_timeout_s`
- `POST /v1/agent/chat`：Agent 步骤事件 SSE（`route` / `model_tool_calls` / `tool_start` / `tool_result` / `ticket_decision` / `final`），带心跳、最近历史消息，成功后保存助手回复
- Streamlit 前端「Agent 模式」开关：实时显示 Agent 步骤面板
- 终端演示 `make agent-w6`（`scripts/w6_agent_demo.py`），逐条打印步骤事件
- 测试：工具层、手写循环、结构化输出、非流式补全、LangGraph 图、Agent 接口（全量 121 passed）
- 持久化（W7）：LangGraph Postgres Checkpointer（`langgraph-checkpoint-postgres`，按事件循环缓存连接池，自动建 checkpoint 表）；Agent 图支持 `thread_id` 存档
- 人工审批（HITL）：`refund_order` 退款工具标 `requires_approval=True`，执行前 `interrupt()` 暂停；新事件 `approval_required`，`POST /v1/agent/chat` 支持带 `thread_id + approval{approved, comment}` 恢复，拒绝时不执行工具并把失败结果回传模型；Streamlit 前端新增审批面板（批准 / 拒绝 + 备注）
- 自建 MCP server `mcp_servers/service_tools`：`search_knowledge_base` / `get_order_status` / `track_shipment` 三个只读工具，支持 stdio 与 Streamable HTTP（`python -m mcp_servers.service_tools.server [--http]`）
- MCP client `packages/agent/mcp_client.py`：长连接缓存、`McpTool` 适配器（远端 `inputSchema` 直接给模型）、`discover_mcp_tools` / `load_mcp_tools`，可接自建 server 与外部 `mcp-server-fetch`
- 终端演示 `make mcp-demo` / `make agent-mcp`（`scripts/w7_mcp_demo.py`）
- 测试：Checkpointer、人工审批、审批接口、MCP server（含 stdio 外部客户端调用）、MCP client（含真实图调用 MCP 工具、外部 fetch server 发现）（全量 143 passed）

### 变更

- 新增依赖 `langgraph>=1.0`（附带 `langchain-core` 等）、`langgraph-checkpoint-postgres>=3.3.0`、`mcp>=2.4.1`
- 默认工具从 5 个增加到 6 个：新增 `refund_order`（需人工审批）
- Agent 接口新问题由服务端生成 `thread_id`（`<conversation_id>:<hex>`）存档；工具名重复校验沿用 `ToolRegistry`，MCP 工具统一加 `{server}__` 前缀

## [0.1.0] - 2026-11-27

### 新增

- 邮箱密码注册 / 登录，JWT access + refresh 双 token
- 会话与消息 CRUD：分页、软删除、按用户隔离
- SSE 流式对话：心跳保活、上游超时重试、并发信号量
- 会话列表 Redis 缓存（cache-aside + 版本号失效 + TTL 抖动）
- 按用户 60 秒滑动窗口限流（Redis ZSET + Lua 原子脚本）
- Streamlit 最小聊天页：登录 / 会话列表 / 流式显示
- Docker 多阶段构建、非 root 用户、HEALTHCHECK、优雅停机
- docker-compose 全栈编排，容器启动自动迁移

### 修复

- `/readyz` 依赖地址改为从配置读取，容器内不再误报 503
- 前端流式请求在 `raise_for_status` 前未读取响应体，导致 429 提示失败
