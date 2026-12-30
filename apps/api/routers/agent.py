"""Agent 聊天路由：把 W6 LangGraph 的步骤事件接到 SSE，前端能看到每一步。

流程：
1. 校验登录 + 限流 + 会话归属（失败直接 401/404/429，此时还没开始流）
2. 读取最近 N 条历史消息（agent_history_limit），把本次用户消息落库
3. 把 stream_ticket_agent 吐出的事件逐个转成 SSE data 帧，空闲时发心跳注释
4. 流正常结束（收到 final 且没有 error）后，把最终回答存成 assistant 消息

W7 人工审批（HITL）：
- 每次新问题由服务端生成一个 thread_id（格式 "<conversation_id>:<随机hex>"），
  图的 checkpoint 存在这个槽位里；危险工具暂停时 approval_required 事件会带上它
- 前端点「批准/拒绝」后，再 POST 同一个接口：带 thread_id + approval，不带 message，
  后端用 Command(resume=...) 从暂停处接着跑，走完同样把最终回答落库
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.deps import enforce_chat_rate_limit, get_current_user
from apps.api.errors import NotFoundError
from apps.api.services.messages import MessageService
from packages.agent.graph import stream_ticket_agent
from packages.agent.tools import ToolContext
from packages.core.config import get_settings
from packages.core.sse import with_heartbeat
from packages.db.models import MessageRole, User
from packages.db.session import get_session

logger = logging.getLogger(__name__)

router = APIRouter(tags=["agent"])


class AgentApproval(BaseModel):
    """人工审批决定：批准（True）或拒绝（False），可附一句备注。"""

    model_config = ConfigDict(
        json_schema_extra={"examples": [{"approved": True, "comment": "核实过订单，可以退款"}]}
    )

    approved: bool
    comment: str = Field(default="", max_length=500)


class AgentChatRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "conversation_id": "0b6f7c1e-2d3a-4b5c-9d8e-1f2a3b4c5d6e",
                    "message": "我的密码重置链接失效了，怎么办？",
                },
                {
                    "conversation_id": "0b6f7c1e-2d3a-4b5c-9d8e-1f2a3b4c5d6e",
                    "thread_id": "0b6f7c1e-2d3a-4b5c-9d8e-1f2a3b4c5d6e:9f2c8a1b",
                    "approval": {"approved": True, "comment": "核实无误"},
                },
            ]
        }
    )

    conversation_id: UUID
    message: str = Field(
        default="",
        max_length=4000,
        examples=["我的密码重置链接失效了，怎么办？"],
        description="新问题；恢复审批时不用传",
    )
    thread_id: str | None = Field(
        default=None,
        max_length=200,
        description="恢复审批时必填，取自 approval_required 事件的 thread_id",
    )
    approval: AgentApproval | None = Field(
        default=None,
        description="恢复审批时的决定；普通新问题不传",
    )

    @model_validator(mode="after")
    def _check_message_or_approval(self) -> "AgentChatRequest":
        if self.approval is not None:
            if not self.thread_id:
                raise ValueError("提交审批决定时必须同时带上 thread_id")
            return self
        if not self.message.strip():
            raise ValueError("message 不能为空")
        return self


def _new_thread_id(conversation_id: UUID) -> str:
    """每次新问题一个新存档槽位；前缀绑定会话，恢复审批时用它校验归属。"""
    return f"{conversation_id}:{uuid4().hex}"


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


async def _stream_agent(
    session: AsyncSession,
    user: User,
    conversation_id: UUID,
    message: str | None,
    history: list[dict[str, str]],
    *,
    thread_id: str,
    resume: dict | None = None,
) -> AsyncIterator[str]:
    """把 Agent 事件流转成 SSE：带心跳，正常结束后保存助手回复。

    message 为 None 且 resume 有值：这是审批恢复请求，图从 checkpoint 接着跑。
    """
    interval = get_settings().sse_heartbeat_s
    tool_context = ToolContext(
        user_id=user.id,
        user_email=user.email,
        session=session,
        conversation_id=conversation_id,
    )
    final_content = ""
    had_error = False

    async def source() -> AsyncIterator[str]:
        nonlocal final_content, had_error
        async for event in stream_ticket_agent(
            message,
            tool_context,
            history=history,
            thread_id=thread_id,
            resume=resume,
        ):
            event_type = event.get("type")
            if event_type == "final":
                final_content = str(event.get("content") or "")
            elif event_type == "error":
                had_error = True
            elif event_type == "approval_required":
                # 暂停请求里补上存档槽位 thread_id，前端要靠它把审批决定送回来
                event = {**event, "thread_id": thread_id}
            yield _sse(event)

    try:
        async for piece in with_heartbeat(source(), interval):
            if piece is None:
                # SSE 注释行：EventSource 会忽略，只用来防止代理把空闲连接掐掉
                yield ": ping\n\n"
                continue
            yield piece
    except asyncio.CancelledError:
        logger.info("客户端断开，停止推送 conversation_id=%s", conversation_id)
        raise
    except Exception as exc:
        # 出错了也要把错误推给客户端，但半截的回答不落库
        logger.exception("Agent 流式执行异常 conversation_id=%s", conversation_id)
        yield _sse({"type": "error", "message": f"Agent 执行失败：{exc}"})
    else:
        if not had_error and final_content:
            await MessageService(session).add_reply(conversation_id, final_content)
    yield "data: [DONE]\n\n"


@router.post(
    "/v1/agent/chat",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": (
                "SSE 事件流：每个 data 帧是一个 JSON 事件（type 区分种类），最后以 [DONE] 结束"
            ),
            "content": {
                "text/event-stream": {
                    "schema": {"type": "string"},
                    "example": (
                        'data: {"type": "route", "needs_retrieval": true, '
                        '"search_query": "密码重置", "reason": "需要查知识库"}\n\n'
                        'data: {"type": "tool_start", "step": 0, "name": "search_docs", '
                        '"arguments": "{\\"query\\": \\"密码重置\\"}"}\n\n'
                        'data: {"type": "final", "content": "请在登录页重新申请重置链接。", '
                        '"stopped_reason": null, "needs_ticket": false, "llm_calls": 1}\n\n'
                        "data: [DONE]\n\n"
                    ),
                }
            },
        }
    },
)
async def agent_chat_endpoint(
    req: AgentChatRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    _: None = Depends(enforce_chat_rate_limit),
) -> StreamingResponse:
    service = MessageService(session)
    history_limit = get_settings().agent_history_limit

    # 先确认会话存在且属于当前用户（list 内部会校验归属，否则 404），顺便拿到总条数
    _, total = await service.list(current_user.id, req.conversation_id, limit=1, offset=0)

    if req.approval is not None:
        # 审批恢复：只认属于当前会话的 thread_id（前缀就是 conversation_id），
        # 防止有人拿猜到的 thread_id 去恢复别人暂停中的图
        thread_id = req.thread_id or ""
        if not thread_id.startswith(f"{req.conversation_id}:"):
            raise NotFoundError("审批请求不存在或不属于当前会话")
        message: str | None = None
        resume: dict | None = {
            "approved": req.approval.approved,
            "comment": req.approval.comment,
        }
        history: list[dict[str, str]] = []
    else:
        thread_id = _new_thread_id(req.conversation_id)
        resume = None
        message = req.message
        offset = max(0, total - history_limit)
        rows, _ = await service.list(
            current_user.id,
            req.conversation_id,
            limit=history_limit,
            offset=offset,
        )
        history = [
            {"role": row.role.value, "content": row.content}
            for row in rows
            if row.role in (MessageRole.user, MessageRole.assistant)
        ]
        # 用户消息先落库（这一步同时再次校验归属）
        # 审批恢复时不重复落库：这条用户消息上一轮已经存过了
        await service.create(
            current_user.id,
            req.conversation_id,
            role=MessageRole.user,
            content=req.message,
        )

    return StreamingResponse(
        _stream_agent(
            session,
            current_user,
            req.conversation_id,
            message,
            history,
            thread_id=thread_id,
            resume=resume,
        ),
        media_type="text/event-stream",
        headers={
            # 让浏览器/代理不要缓存、不要缓冲整段响应
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
