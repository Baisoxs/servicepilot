"""escalate_to_human 工具：转人工。

没有单独的转人工表，W5 先复用 tickets 表：建一条以「【转人工】」开头、带紧急程度的工单。
之后 get_ticket 也能按工单号查到它，人工客服有地方接着处理。
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from packages.agent.tools.base import Tool, ToolContext
from packages.agent.tools.tickets import _require_session, _ticket_to_dict
from packages.db.models import Ticket, TicketStatus


class EscalateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(
        min_length=5,
        max_length=500,
        description="转人工的原因：用户诉求 + 已经尝试过的处理 + 为什么需要人工",
        examples=["用户密码重置链接多次失效，知识库方案无效，用户明确要求人工协助。"],
    )
    urgency: Literal["normal", "urgent"] = Field(
        default="normal",
        description="紧急程度：normal=一般，urgent=紧急（如账号被盗、业务完全中断）",
        examples=["normal"],
    )


async def _escalate(ctx: ToolContext, args: EscalateArgs) -> dict[str, Any]:
    session = _require_session(ctx)
    title = f"【转人工】[{args.urgency}] {args.reason[:80]}"

    # 幂等：同一会话里已经转过人工（同样标题且未关闭），直接返回已有工单
    stmt = select(Ticket).where(
        Ticket.user_id == ctx.user_id,
        Ticket.title == title,
        Ticket.status.in_([TicketStatus.open, TicketStatus.in_progress]),
        Ticket.deleted_at.is_(None),
    )
    if ctx.conversation_id is None:
        stmt = stmt.where(Ticket.conversation_id.is_(None))
    else:
        stmt = stmt.where(Ticket.conversation_id == ctx.conversation_id)

    existing = await session.scalar(stmt)
    if existing is not None:
        ticket = existing
        deduplicated = True
    else:
        description = f"转人工原因：{args.reason}\n紧急程度：{args.urgency}"
        if ctx.conversation_id is not None:
            description += f"\n会话：{ctx.conversation_id}"
        ticket = Ticket(
            user_id=ctx.user_id,
            title=title,
            description=description,
            conversation_id=ctx.conversation_id,
        )
        session.add(ticket)
        await session.flush()
        await session.commit()
        await session.refresh(ticket)
        deduplicated = False

    ticket_info = _ticket_to_dict(ticket)
    return {
        "handoff_id": ticket_info["ticket_id"],
        "status": "queued",
        "urgency": args.urgency,
        "message": (
            f"已登记转人工请求（工单号 {ticket_info['ticket_id']}）。"
            "请告诉用户客服会在工作时间内尽快联系，并简要说明已转人工。"
        ),
        "deduplicated": deduplicated,
    }


escalate_to_human_tool = Tool[EscalateArgs](
    name="escalate_to_human",
    description=(
        "当问题无法通过知识库或工具解决、用户明确要求人工、或涉及账号安全/投诉/紧急故障时，"
        "转接人工并登记工单。调用前先用一句话向用户说明为什么需要转人工；"
        "同一会话重复调用会复用已有转人工工单。"
    ),
    args_model=EscalateArgs,
    handler=_escalate,
)
