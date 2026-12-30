"""W7 MCP client 测试：把 MCP server 的工具包装成 Tool、接进 ToolRegistry 和 Agent 图。

- service_tools 用当前虚拟环境的 Python 以 stdio 拉起子进程（每次建连约 5 秒，同一用例内复用连接）
- fetch 是外部 server（uvx 启动），机器上没有 uvx 时跳过
"""

import json
import shutil
import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest

import packages.agent.graph as graph_module
from packages.agent.mcp_client import (
    MCPServerSpec,
    close_mcp_connections,
    discover_mcp_tools,
    fetch_spec,
    load_mcp_tools,
    service_tools_spec,
)
from packages.agent.schemas import RouteDecision, TicketDecision
from packages.agent.tools import ToolContext, ToolRegistry, default_tools
from packages.core.llm import LLMResponse, ToolCall


@pytest.fixture(autouse=True)
async def _close_mcp_connections() -> AsyncIterator[None]:
    """每个用例结束后关掉缓存的 MCP 连接（子进程），避免泄漏。"""
    yield
    await close_mcp_connections()


def make_ctx() -> ToolContext:
    return ToolContext(user_id=uuid.uuid4(), user_email="mcp@example.com")


async def test_discover_wraps_mcp_tools_and_registers_with_local_tools() -> None:
    tools = await discover_mcp_tools(service_tools_spec())

    assert [tool.name for tool in tools] == [
        "service_tools__search_knowledge_base",
        "service_tools__get_order_status",
        "service_tools__track_shipment",
    ]
    # 参数 Schema 原样来自远端 inputSchema（含必填字段）
    schema = tools[1].parameters_schema()
    assert schema.get("required") == ["order_id"]

    # 和本地工具一起注册不冲突
    registry = ToolRegistry([*default_tools(), *tools])
    assert len(registry) == 9
    adapter = registry.get("service_tools__get_order_status")
    assert adapter is not None
    openai_tool = adapter.to_openai_tool()
    assert openai_tool["type"] == "function"
    assert openai_tool["function"]["name"] == "service_tools__get_order_status"


async def test_mcp_tool_execute_success_and_error_handling() -> None:
    tools = await discover_mcp_tools(service_tools_spec())
    tool = next(t for t in tools if t.name == "service_tools__get_order_status")
    ctx = make_ctx()

    ok = await tool.execute(ctx, json.dumps({"order_id": "ORD-2026-1001"}))
    assert ok.ok is True
    assert json.loads(ok.content)["data"]["status"] == "shipped"

    # 业务层「查不到」不算协议错误：远端返回 found=false，工具结果仍是 ok=true
    not_found = await tool.execute(ctx, json.dumps({"order_id": "ORD-2026-9999"}))
    assert not_found.ok is True
    assert json.loads(not_found.content)["data"]["found"] is False

    # 缺必填参数：远端校验失败（isError）→ 翻译成 ToolResult.failure 回传给模型
    missing = await tool.execute(ctx, "{}")
    assert missing.ok is False
    assert "执行失败" in missing.content
    assert "order_id" in missing.content

    # 本地 JSON 解析错误走 Tool 统一流程
    bad_json = await tool.execute(ctx, "not json")
    assert bad_json.ok is False
    assert "参数不是合法的 JSON" in bad_json.content


async def test_load_mcp_tools_skips_unreachable_server() -> None:
    broken = MCPServerSpec(
        name="broken",
        command="__definitely_not_a_real_mcp_command__",
        args=("--nope",),
    )
    tools = await load_mcp_tools([broken, service_tools_spec()])

    assert all(not tool.name.startswith("broken__") for tool in tools)
    assert [tool.name for tool in tools] == [
        "service_tools__search_knowledge_base",
        "service_tools__get_order_status",
        "service_tools__track_shipment",
    ]


async def test_agent_graph_can_call_mcp_tool(monkeypatch) -> None:
    """真实 LangGraph 图 + 真实 MCP 连接，只把模型换成剧本：模型调用 MCP 工具拿到订单状态。"""
    tools = await discover_mcp_tools(service_tools_spec())
    replies = [
        LLMResponse(
            content="",
            tool_calls=(
                ToolCall(
                    id="mcp-call-1",
                    name="service_tools__get_order_status",
                    arguments=json.dumps({"order_id": "ORD-2026-1001"}),
                ),
            ),
        ),
        LLMResponse(content="订单 ORD-2026-1001 已发货，运单号 SF1234567890。"),
    ]
    calls: list[dict[str, Any]] = []

    async def fake_structured(prompt, schema, **kwargs):
        return (
            RouteDecision(needs_retrieval=False, reason="直接调工具")
            if schema is RouteDecision
            else TicketDecision(needs_ticket=False, reason="已解答清楚")
        )

    async def fake_complete(messages, *, tools=None, **kwargs):
        calls.append({"messages": messages, "tools": tools or []})
        return replies.pop(0)

    monkeypatch.setattr(graph_module, "complete_structured", fake_structured)
    monkeypatch.setattr(graph_module, "acomplete", fake_complete)

    result = await graph_module.run_ticket_agent(
        "帮我查订单 ORD-2026-1001",
        make_ctx(),
        tools=[*default_tools(), *tools],
    )

    assert [record.name for record in result.tool_calls] == ["service_tools__get_order_status"]
    assert result.tool_calls[0].ok is True
    assert "shipped" in result.tool_calls[0].output
    assert result.answer == "订单 ORD-2026-1001 已发货，运单号 SF1234567890。"

    # 调用模型时，MCP 工具已经出现在给模型的 tools 清单里
    sent_tool_names = [tool["function"]["name"] for tool in calls[0]["tools"]]
    assert "service_tools__get_order_status" in sent_tool_names


@pytest.mark.skipif(shutil.which("uvx") is None, reason="机器上没有 uvx，跳过外部 fetch server")
async def test_external_fetch_server_tools_are_discovered() -> None:
    tools = await discover_mcp_tools(fetch_spec(), connect_timeout_s=60)

    assert [tool.name for tool in tools] == ["fetch__fetch"]
    schema = tools[0].parameters_schema()
    assert "url" in schema.get("properties", {})
