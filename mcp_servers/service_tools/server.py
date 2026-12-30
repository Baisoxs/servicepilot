"""ServicePilot 自建 MCP server（service_tools）：对任何 MCP 客户端暴露 3 个只读工具。

- search_knowledge_base  检索企业知识库（和内置 search_docs 工具共用同一份 FAQ）
- get_order_status       查询 mock 订单状态、商品、金额（不返回下单人邮箱）
- track_shipment         按物流单号查 mock 物流轨迹

为什么单独做成 MCP server：
- 进程内工具（packages/agent/tools）只有我们自己的 Agent 能调；
  MCP server 是「标准插座」：Claude Desktop、Cursor、别家 Agent、我们自己的 MCP client 都能接
- 协议是 JSON-RPC 2.0，本文件只写业务函数，协议细节由 mcp SDK 的 MCPServer 处理
- 只放只读查询；改数据的工具（建单、退款）留在内部并走人工审批，不对外暴露

启动方式：
    python -m mcp_servers.service_tools.server            # 默认 stdio（客户端把进程当子进程拉起）
    python -m mcp_servers.service_tools.server --http     # Streamable HTTP，默认 127.0.0.1:8765/mcp
"""

from __future__ import annotations

import argparse
import re
from typing import Any

from mcp.server.mcpserver import MCPServer

from packages.agent.tools.orders import _ORDERS
from packages.agent.tools.search_docs import search_knowledge

SERVER_NAME = "servicepilot-service-tools"
DEFAULT_HTTP_PORT = 8765

_ORDER_ID_RE = re.compile(r"^ORD-\d{4}-\d{4}$")
_TRACKING_NO_RE = re.compile(r"^[A-Z]{2}\d{10}$")

# mock 物流轨迹：真实项目里会调快递公司的查询接口
_SHIPMENTS: dict[str, list[dict[str, str]]] = {
    "SF1234567890": [
        {"time": "2026-11-21 09:30", "location": "深圳", "status": "已揽收"},
        {"time": "2026-11-21 18:05", "location": "深圳转运中心", "status": "运输中"},
        {"time": "2026-11-22 08:40", "location": "杭州转运中心", "status": "运输中"},
        {"time": "2026-11-22 15:20", "location": "杭州西湖营业点", "status": "派送中"},
    ],
    "SF9876543210": [
        {"time": "2026-11-11 10:15", "location": "上海", "status": "已揽收"},
        {"time": "2026-11-12 07:50", "location": "上海浦东营业点", "status": "派送中"},
        {"time": "2026-11-12 14:30", "location": "上海浦东营业点", "status": "已签收"},
    ],
}


def build_server() -> MCPServer:
    """创建 MCPServer 并注册工具。

    函数名就是工具名，docstring 就是给模型看的工具说明，
    参数类型注解会自动生成 JSON Schema（MCP 的 inputSchema）。
    """
    server = MCPServer(
        name=SERVER_NAME,
        instructions=(
            "ServicePilot 客服服务的只读工具集：检索知识库、查询订单状态、查询物流轨迹。"
            "这些工具都不会修改数据。"
        ),
        version="0.1.0",
    )

    @server.tool()
    async def search_knowledge_base(query: str, top_k: int = 3) -> dict[str, Any]:
        """检索企业技术支持知识库，获取产品用法、故障排查步骤和政策规则。

        query 是要检索的关键词或问题，尽量带上具体名词或错误现象；
        top_k 是最多返回几条结果（1-5），默认 3。
        """
        clamped = max(1, min(int(top_k), 5))
        return search_knowledge(query, clamped)

    @server.tool()
    async def get_order_status(order_id: str) -> dict[str, Any]:
        """查询订单当前状态、商品清单、金额和物流单号。

        order_id 是订单号，格式为 ORD-年份-四位编号，例如 ORD-2026-1001。
        只返回订单本身的字段，不返回下单人邮箱等隐私信息。
        """
        if not _ORDER_ID_RE.match(order_id):
            return {"found": False, "message": "订单号格式不对，应类似 ORD-2026-1001"}
        order = _ORDERS.get(order_id)
        if order is None:
            return {"found": False, "message": f"没有找到订单 {order_id}"}
        return {
            "found": True,
            "order_id": order.order_id,
            "status": order.status.value,
            "items": list(order.items),
            "total_amount": order.total_amount,
            "tracking_no": order.tracking_no,
            "created_at": order.created_at,
        }

    @server.tool()
    async def track_shipment(tracking_no: str) -> dict[str, Any]:
        """按物流单号查询包裹的运输轨迹（按时间先后排列的事件列表）。

        tracking_no 是运单号，例如 SF1234567890；不知道时先用 get_order_status 查订单。
        """
        if not _TRACKING_NO_RE.match(tracking_no):
            return {"found": False, "message": "运单号格式不对，应类似 SF1234567890"}
        events = _SHIPMENTS.get(tracking_no)
        if events is None:
            return {"found": False, "message": f"没有找到运单 {tracking_no} 的物流轨迹"}
        return {"found": True, "tracking_no": tracking_no, "events": events}

    return server


server = build_server()


def main() -> None:
    parser = argparse.ArgumentParser(description="ServicePilot MCP server (service_tools)")
    parser.add_argument(
        "--http",
        action="store_true",
        help="用 Streamable HTTP 启动（默认 stdio）",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_HTTP_PORT)
    args = parser.parse_args()

    if args.http:
        server.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        # stdio 模式下 stdout 是 JSON-RPC 通道，不能往 stdout 打印任何东西
        server.run()


if __name__ == "__main__":
    main()
