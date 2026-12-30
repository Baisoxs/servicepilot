"""W7 MCP server（mcp_servers/service_tools）测试。

两类：
- 进程内直接调 server.list_tools / server.call_tool：验证工具清单和业务逻辑
- 用标准 MCP client 以 stdio 拉起子进程调用：验证「外部客户端能按协议调用」（验收项）
"""

import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from mcp_servers.service_tools.server import SERVER_NAME, server

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _payload(result: Any) -> dict[str, Any]:
    """CallToolResult 的 content[0] 是 TextContent，text 里是 JSON 字符串。"""
    return json.loads(result.content[0].text)


async def test_lists_three_readonly_tools() -> None:
    tools = await server.list_tools()
    assert [tool.name for tool in tools] == [
        "search_knowledge_base",
        "get_order_status",
        "track_shipment",
    ]
    schemas = {tool.name: tool.input_schema or {} for tool in tools}
    assert "query" in schemas["search_knowledge_base"]["properties"]
    assert "order_id" in schemas["get_order_status"]["properties"]
    assert "tracking_no" in schemas["track_shipment"]["properties"]
    # 工具说明来自函数 docstring，模型靠它决定什么时候调
    assert all(tool.description and tool.description.strip() for tool in tools)


async def test_search_knowledge_base_reuses_faq() -> None:
    result = await server.call_tool(
        "search_knowledge_base", {"query": "密码重置链接失效", "top_k": 1}
    )
    payload = _payload(result)
    assert [item["doc_id"] for item in payload["results"]] == ["KB-001"]
    assert "30 分钟" in payload["results"][0]["snippet"]


async def test_get_order_status_hides_owner_email() -> None:
    result = await server.call_tool("get_order_status", {"order_id": "ORD-2026-1001"})
    payload = _payload(result)
    assert payload["found"] is True
    assert payload["status"] == "shipped"
    assert payload["tracking_no"] == "SF1234567890"
    # 对外只给订单字段，不泄露下单人邮箱
    assert "owner_email" not in payload
    assert "demo@example.com" not in result.content[0].text


async def test_track_shipment_returns_events_in_order() -> None:
    result = await server.call_tool("track_shipment", {"tracking_no": "SF9876543210"})
    payload = _payload(result)
    assert payload["found"] is True
    assert [event["status"] for event in payload["events"]] == ["已揽收", "派送中", "已签收"]


async def test_bad_or_unknown_inputs_return_not_found() -> None:
    bad_order = _payload(await server.call_tool("get_order_status", {"order_id": "12345"}))
    assert bad_order["found"] is False
    assert "格式" in bad_order["message"]

    missing_order = _payload(
        await server.call_tool("get_order_status", {"order_id": "ORD-2026-9999"})
    )
    assert missing_order["found"] is False

    bad_shipment = _payload(await server.call_tool("track_shipment", {"tracking_no": "xx"}))
    assert bad_shipment["found"] is False

    missing_shipment = _payload(
        await server.call_tool("track_shipment", {"tracking_no": "SF0000000000"})
    )
    assert missing_shipment["found"] is False


async def test_external_client_can_call_server_over_stdio() -> None:
    """模拟外部 MCP 客户端：把 server 当子进程拉起，走 JSON-RPC 握手后调用工具。"""
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_servers.service_tools.server"],
        cwd=str(PROJECT_ROOT),
        env=env,
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        init = await session.initialize()
        assert init.server_info.name == SERVER_NAME

        tools = await session.list_tools()
        assert [tool.name for tool in tools.tools] == [
            "search_knowledge_base",
            "get_order_status",
            "track_shipment",
        ]

        result = await session.call_tool("get_order_status", {"order_id": "ORD-2026-1002"})
        assert result.is_error is False
        payload = _payload(result)
        assert payload["found"] is True
        assert payload["status"] == "delivered"
