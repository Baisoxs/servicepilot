"""check_order 工具：查询 mock 订单库。

真实项目里订单会存在外部订单系统或数据库里；W5 先用进程内字典模拟，
重点演示：参数格式校验、权限隔离（只能查自己的订单）、返回字段裁剪。
"""

import enum
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from packages.agent.tools.base import Tool, ToolContext, ToolError


class OrderStatus(enum.StrEnum):
    paid = "paid"
    shipped = "shipped"
    delivered = "delivered"
    cancelled = "cancelled"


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
