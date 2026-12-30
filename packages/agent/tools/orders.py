"""check_order / refund_order 工具：查询、退款 mock 订单库。

真实项目里订单会存在外部订单系统或数据库里；W5 先用进程内字典模拟，
重点演示：参数格式校验、权限隔离（只能查自己的订单）、返回字段裁剪。
W7 新增 refund_order（会改订单状态、涉及资金）：标了 requires_approval=True，
执行前必须由人审批（interrupt），审批通过后这里的 handler 才会真正被调用。
"""

import enum
from dataclasses import dataclass, replace
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from packages.agent.tools.base import Tool, ToolContext, ToolError


class OrderStatus(enum.StrEnum):
    paid = "paid"
    shipped = "shipped"
    delivered = "delivered"
    cancelled = "cancelled"
    refunded = "refunded"


@dataclass(frozen=True)
class MockOrder:
    order_id: str
    owner_email: str
    status: OrderStatus
    items: tuple[str, ...]
    total_amount: float
    tracking_no: str | None = None
    created_at: str = "2026-11-01"


# mock 订单库：进程内字典。测试和演示可以用 register_order 写入。
_ORDERS: dict[str, MockOrder] = {}


def register_order(order: MockOrder) -> None:
    _ORDERS[order.order_id] = order


def unregister_order(order_id: str) -> None:
    _ORDERS.pop(order_id, None)


def _seed_defaults() -> None:
    register_order(
        MockOrder(
            order_id="ORD-2026-1001",
            owner_email="demo@example.com",
            status=OrderStatus.shipped,
            items=("企业版年度订阅 x1", "上线培训服务 x1"),
            total_amount=1299.00,
            tracking_no="SF1234567890",
            created_at="2026-11-20",
        )
    )
    register_order(
        MockOrder(
            order_id="ORD-2026-1002",
            owner_email="demo@example.com",
            status=OrderStatus.delivered,
            items=("标准版月度订阅 x1",),
            total_amount=199.00,
            tracking_no="SF9876543210",
            created_at="2026-11-10",
        )
    )


_seed_defaults()

_MAX_ITEMS = 5


class CheckOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        pattern=r"^ORD-\d{4}-\d{4}$",
        description="订单号，格式为 ORD-年份-四位编号，例如 ORD-2026-1001",
        examples=["ORD-2026-1001"],
    )


async def _check_order(ctx: ToolContext, args: CheckOrderArgs) -> dict[str, Any]:
    order = _ORDERS.get(args.order_id)
    if order is None or order.owner_email.lower() != ctx.user_email.lower():
        # 「不存在」和「是别人的」统一成同一个提示，避免泄露订单是否存在
        raise ToolError(
            "订单不存在，或不属于当前用户。",
            hint=(
                "只能查询当前登录用户自己的订单。请让用户核对订单号（格式 ORD-YYYY-NNNN）；"
                "不要猜测或尝试其他订单号。"
            ),
        )

    return {
        "order_id": order.order_id,
        "status": order.status.value,
        "items": list(order.items[:_MAX_ITEMS]),
        "items_truncated": len(order.items) > _MAX_ITEMS,
        "total_amount": order.total_amount,
        "tracking_no": order.tracking_no,
        "created_at": order.created_at,
    }


check_order_tool = Tool[CheckOrderArgs](
    name="check_order",
    description=(
        "按订单号查询当前用户的订单状态、商品明细和物流单号。"
        "只在用户提供订单号（格式 ORD-YYYY-NNNN）时调用；"
        "不能查询其他用户的订单。订单号不确定时先向用户询问，不要编造。"
    ),
    args_model=CheckOrderArgs,
    handler=_check_order,
)


# ---------------------------------------------------------------------------
# refund_order：危险操作（改订单状态、涉及资金），需要人工审批
# ---------------------------------------------------------------------------


class RefundOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        pattern=r"^ORD-\d{4}-\d{4}$",
        description="要退款的订单号，格式为 ORD-年份-四位编号，例如 ORD-2026-1001",
        examples=["ORD-2026-1001"],
    )
    reason: str = Field(
        min_length=2,
        max_length=200,
        description="用户申请退款的原因，例如「重复下单」「服务未开通」",
        examples=["重复下单"],
    )


async def _refund_order(ctx: ToolContext, args: RefundOrderArgs) -> dict[str, Any]:
    order = _ORDERS.get(args.order_id)
    if order is None or order.owner_email.lower() != ctx.user_email.lower():
        # 和 check_order 一样：「不存在」和「别人的」统一提示，不泄露订单是否存在
        raise ToolError(
            "订单不存在，或不属于当前用户。",
            hint=(
                "只能为当前登录用户自己的订单退款。请让用户核对订单号（格式 ORD-YYYY-NNNN）；"
                "不要猜测或尝试其他订单号。"
            ),
        )

    if order.status == OrderStatus.refunded:
        raise ToolError(
            "该订单已经退款，不能重复退款。",
            hint=(
                "请先调用 check_order 查看订单状态，如实告知用户已退款，不要再次调用 refund_order。"
            ),
        )
    if order.status == OrderStatus.cancelled:
        raise ToolError(
            "该订单已取消，不能退款。",
            hint="已取消的订单未完成支付，请如实告知用户，不要再次调用 refund_order。",
        )

    # MockOrder 是 frozen 的，改状态用 dataclasses.replace 生成新对象再写回字典
    _ORDERS[args.order_id] = replace(order, status=OrderStatus.refunded)
    return {
        "order_id": order.order_id,
        "status": OrderStatus.refunded.value,
        "refund_amount": order.total_amount,
        "reason": args.reason,
        "message": "退款已受理，款项将原路退回。",
    }


refund_order_tool = Tool[RefundOrderArgs](
    name="refund_order",
    description=(
        "为当前用户的订单办理全额退款（会修改订单状态并涉及资金，执行前需要人工审批）。"
        "只在用户明确要求退款并提供订单号（格式 ORD-YYYY-NNNN）时调用；"
        "不能退其他用户的订单；已取消、已退款的订单不能退。"
    ),
    args_model=RefundOrderArgs,
    handler=_refund_order,
    requires_approval=True,
)
