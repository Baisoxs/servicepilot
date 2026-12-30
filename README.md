# ServicePilot

企业技术支持 Agent —— FastAPI + Postgres(pgvector) + Redis + S3 兼容存储 + Streamlit 前端。

当前版本 **v0.1**（已发布）：注册登录、多轮会话、流式回复、按用户限流、Docker 容器化。
v0.2 开发中：已加入工具调用（W5）、基于 LangGraph 的单 Agent 工单处理图（W6）和持久化 + 人工审批 + MCP（W7），步骤事件经 SSE 推送。

## 功能

- **认证**：邮箱密码注册 / 登录，JWT access + refresh 双 token
- **会话与消息**：CRUD、分页、软删除、按用户隔离
- **流式对话**：SSE，带心跳、上游超时重试、并发信号量
- **缓存**：会话列表 Redis cache-aside，按用户版本号整体失效
- **限流**：按用户 60 秒滑动窗口（Redis ZSET + Lua 原子脚本）
- **工具调用**：6 个工具（`search_docs` / `get_ticket` / `create_ticket` / `check_order` / `escalate_to_human` / `refund_order`），Pydantic 参数校验、超时、结果裁剪、按用户权限隔离
- **结构化输出**：Pydantic 校验 + 校验错误回喂模型重试（路由判断、建单判断）
- **Agent 编排（LangGraph）**：路由判断（是否检索）→ 知识库检索 → ReAct 工具循环（Send 并行分支）→ 建单判断；内置最大步数、重复调用检测、整轮超时
- **Agent 步骤可见**：`POST /v1/agent/chat` 以 SSE 推送 `route / tool_start / tool_result / ticket_decision / final` 事件
- **持久化（Checkpointer）**：每次 Agent 运行的图状态按 `thread_id` 存进 Postgres（LangGraph Postgres Checkpointer）
- **人工审批（HITL）**：危险工具（`refund_order`）执行前 `interrupt()` 暂停，SSE 推 `approval_required`；前端批准 / 拒绝后带 `thread_id + approval` 恢复继续跑
- **MCP**：自建 MCP server `mcp_servers/service_tools`（知识库 / 订单 / 物流 3 个只读工具，stdio 或 Streamable HTTP）；MCP client 把任意 MCP server 的工具包装成 `Tool` 给 Agent 用（已对接外部 `mcp-server-fetch`）
- **前端**：Streamlit 聊天页（登录 / 会话列表 / 流式显示 / Agent 模式步骤面板 / 人工审批面板）
- **部署**：Docker 多阶段构建、非 root、健康检查、优雅停机

## 技术栈

| 层 | 选型 |
| :--- | :--- |
| Web | FastAPI、Uvicorn |
| 数据 | SQLAlchemy 2.x (async)、Postgres 16 + pgvector、Alembic |
| 缓存 / 限流 | Redis 7 |
| 对象存储 | MinIO 兼容（本地用 SILO） |
| 认证 | PyJWT、pwdlib（Argon2） |
| LLM / Agent | OpenAI 兼容接口（默认 DeepSeek）、LangGraph、langchain-core |
| 前端 | Streamlit + httpx |

## 架构

```
浏览器 ──▶ Streamlit (:8501) ── HTTP/SSE ──▶ FastAPI (:8000)
                                        │
                ┌──────────────────────┼───────────────────┐
                ▼                      ▼                   ▼
        Postgres 16            Redis 7              MinIO / SILO
        (+ pgvector)          缓存 / 限流             S3 兼容
```

## 快速开始

前置：Python 3.11+、Docker Desktop、`make`、`uv`。

### 1. 配置

```bash
cp .env.example .env
```

编辑 `.env`，至少填 `LLM_API_KEY`（DeepSeek / Qwen / GLM / Kimi 等 OpenAI 兼容服务均可用）。

### 2. 起后端（容器）

```bash
make up
```

- API 文档：http://127.0.0.1:8000/docs
- MinIO 控制台：http://127.0.0.1:9001

容器启动时会自动执行 `alembic upgrade head`。

### 3. 起前端

```bash
make install   # 首次：安装依赖（含 dev 与 web）
make web       # http://localhost:8501
```

### 本机开发

```bash
make up    # 只起依赖服务
make dev   # 本机跑 API，改代码自动重载
make web   # 另开终端跑前端
```

## 常用命令

| 命令 | 作用 |
| :--- | :--- |
| `make up` / `make down` | 起 / 停 compose 全栈 |
| `make restart` / `make logs` / `make ps` | 重启 / 跟日志 / 看状态 |
| `make dev` | 本机跑 API（热重载，8000） |
| `make web` | 跑 Streamlit（8501） |
| `make agent` / `make agent-w6` | 终端演示：W5 手写工具循环 / W6 LangGraph 图（打印步骤事件） |
| `make mcp-demo` | 列出 MCP server（自建 service_tools + 外部 fetch）暴露的工具 |
| `make agent-mcp` | 终端演示：带 MCP 工具的 Agent |
| `make test` | pytest |
| `make lint` / `make fmt` | 检查 / 自动修格式 |
| `make check` | lint + test（CI 用） |

## 目录结构

```
apps/
api/          FastAPI 应用（routers / services / repositories / schemas）
web/          Streamlit 前端
packages/
core/         配置、LLM 客户端、SSE、Redis、限流、安全
agent/        工具层、结构化输出、W5 手写循环、W6 LangGraph 图与状态、W7 Checkpointer / 审批 / MCP client
db/           SQLAlchemy 模型与 session
mcp_servers/
service_tools/ 自建 MCP server（知识库 / 订单 / 物流只读工具）
alembic/        数据库迁移
infra/          docker-compose.yml
scripts/        终端演示脚本（w5_agent_demo / w6_agent_demo / w7_mcp_demo）
tests/          pytest
```

## 验收（v0.1）

1. 注册 → 登录
2. 多轮流式对话
3. 重启服务后历史仍在
4. 超过限流阈值返回 429

## 验收（W5 / W6）

1. 工具参数被正确校验，错误能被模型看到并修正
2. 能根据问题选择工具（检索 / 查订单 / 查工单 / 转人工 / 建单）
3. 不会死循环：最大步数、重复调用检测、整轮超时
4. 步骤可见：`/v1/agent/chat` 的 SSE 事件与前端 Agent 模式面板

终端快速体验（需要 `.env` 配好 `LLM_API_KEY`）：

```bash
make agent-w6 "帮我查订单 ORD-2026-1001"
```

## 验收（W7）

1. 工具可用：本地 6 个工具 + MCP 工具
2. 危险操作需审批：退款在 `approval_required` 处暂停，批准后才执行，拒绝则不执行
3. 中断可恢复：审批后带 `thread_id` 恢复，从暂停处继续并落库最终回答
4. MCP server 可被外部调用：`make mcp-demo` 或任意 MCP 客户端（stdio / Streamable HTTP）

## 路线图

- v0.2（进行中）：工具调用（W5 ✅）、LangGraph 单 Agent 编排与 SSE 步骤（W6 ✅）、
  Checkpointer + 人工审批 + MCP（W7 ✅）、RAG 知识库与文档上传（MinIO + pgvector）、token 刷新与登出
- v0.3：工单流转、可观测性、评测集
- 之后：CI/CD
