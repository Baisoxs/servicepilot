"""工单相关工具：get_ticket / create_ticket。

两个工具都通过 ToolContext 拿到当前用户，SQL 查询里强制带 user_id，
模型就算想查/建别人的工单也没有入口（模型不能传 user_id，extra="forbid" 会拒绝）。
"""

from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from packages.agent.tools.base import Tool, ToolContext, ToolError
from packages.db.models import Ticket, TicketStatus


class GetTicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: UUID = Field(
        description="工单号（UUID 格式）。从用户提供的工单信息中获取；不确定时先向用户询问",
        examples=["0b6f7c1e-2d3a-4b5c-9d8e-1f2a3b4c5d6e"],
    )


class CreateTicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(
        min_length=2,
        max_length=120,
        description="工单标题，一句话概括问题，例如「密码重置链接无法打开」",
        examples=["密码重置链接无法打开"],
    )
    description: str = Field(
        min_length=5,
        max_length=2000,
        description="问题详情：现象、已经尝试过的步骤、影响范围。只写必要信息，不要包含密码等敏感信息",
        examples=["用户点击密码重置链接提示已失效，重新申请两次仍然失败。"],
    )


def _require_session(ctx: ToolContext) -> AsyncSession:
    if ctx.session is None:
        raise ToolError(
            "数据库暂不可用，无法访问工单。",
            hint="请告知用户暂时无法查询/创建工单，必要时稍后重试或转人工。",
        )
    return ctx.session


def _ticket_to_dict(ticket: Ticket) -> dict[str, Any]:
    return {
        "ticket_id": str(ticket.id),
        "title": ticket.title,
        "status": ticket.status.value,
        "description": ticket.description,
        "conversation_id": str(ticket.conversation_id) if ticket.conversation_id else None,
        "created_at": ticket.created_at.isoformat() if ticket.created_at else None,
    }


async def _get_ticket(ctx: ToolContext, args: GetTicketArgs) -> dict[str, Any]:
    session = _require_session(ctx)
    stmt = select(Ticket).where(
        Ticket.id == args.ticket_id,
        Ticket.user_id == ctx.user_id,
        Ticket.deleted_at.is_(None),
    )
    ticket = await session.scalar(stmt)
    if ticket is None:
        raise ToolError(
            "工单不存在，或不属于当前用户。",
            hint=(
                "请让用户核对工单号；如果用户没有工单号，不要猜测，"
                "可以询问用户，或调用 create_ticket 新建工单。"
            ),
        )
    return _ticket_to_dict(ticket)


async def _create_ticket(ctx: ToolContext, args: CreateTicketArgs) -> dict[str, Any]:
    session = _require_session(ctx)

    # 幂等：同一用户 + 同一会话 + 相同标题 + 未关闭的工单已存在时，
    # 直接返回已有工单，避免模型重试时重复建单。
    # （高并发下仍可能同时插入两条；生产上应再加唯一索引/幂等键，W6 再补。）
    stmt = select(Ticket).where(
        Ticket.user_id == ctx.user_id,
        Ticket.title == args.title,
        Ticket.status.in_([TicketStatus.open, TicketStatus.in_progress]),
        Ticket.deleted_at.is_(None),
    )
    if ctx.conversation_id is None:
        stmt = stmt.where(Ticket.conversation_id.is_(None))
    else:
        stmt = stmt.where(Ticket.conversation_id == ctx.conversation_id)

    existing = await session.scalar(stmt)
    if existing is not None:
        result = _ticket_to_dict(existing)
        result["deduplicated"] = True
        return result

    ticket = Ticket(
        user_id=ctx.user_id,
        title=args.title,
        description=args.description,
        conversation_id=ctx.conversation_id,
    )
    session.add(ticket)
    await session.flush()
    await session.commit()
    await session.refresh(ticket)
    result = _ticket_to_dict(ticket)
    result["deduplicated"] = False
    return result


get_ticket_tool = Tool[GetTicketArgs](
    name="get_ticket",
    description=(
        "按工单号查询当前用户的工单详情和状态。只能查当前登录用户自己的工单；"
        "用户没有提供工单号时不要猜测，先向用户询问。"
    ),
    args_model=GetTicketArgs,
    handler=_get_ticket,
)

create_ticket_tool = Tool[CreateTicketArgs](
    name="create_ticket",
    description=(
        "为当前用户创建一个新工单，用于记录需要后续跟进的问题。"
        "创建前确保标题和描述清晰具体；同一会话内相同标题会复用已有未关闭工单（幂等）。"
        "不要用它代替回答简单问题。"
    ),
    args_model=CreateTicketArgs,
    handler=_create_ticket,
)
