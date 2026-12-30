"""W7 MCP 终端演示：MCP client 连上 server -> 工具包装成 Tool -> 交给 Agent 调用。

用法（在 servicepilot 根目录）：
    make mcp-demo                                       # 列出 service_tools + fetch 的工具
    .venv\\Scripts\\python.exe scripts\\w7_mcp_demo.py --list
    .venv\\Scripts\\python.exe scripts\\w7_mcp_demo.py --list --fetch
    .venv\\Scripts\\python.exe scripts\\w7_mcp_demo.py --fetch "查订单 ORD-2026-1001 物流"
    .venv\\Scripts\\python.exe scripts\\w7_mcp_demo.py "帮我查订单 ORD-2026-1001 的状态"

说明：
- service_tools 是自建 MCP server（stdio 子进程）；--fetch 额外连外部 mcp-server-fetch（uvx 拉起）
- 第一次连接要把 server 子进程拉起来，约 2~5 秒；连上后每次工具调用只需 0.1 秒左右
- 提问模式需要 .env 里配置好 LLM_API_KEY
- 不连数据库：工单/转人工类工具会返回「数据库不可用」，知识库/订单/物流/MCP 工具照常可用
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from uuid import uuid4

from packages.agent.graph import stream_ticket_agent
from packages.agent.mcp_client import (
    MCPServerSpec,
    close_mcp_connections,
    fetch_spec,
    load_mcp_tools,
    service_tools_spec,
)
from packages.agent.tools import Tool, ToolContext, default_tools


def _short(text: str, limit: int = 240) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _print_event(event: dict) -> None:
    kind = event.get("type")
    if kind == "route":
        if event.get("needs_retrieval"):
            print(f"  🧭 路由：需要检索知识库（检索词：{event.get('search_query', '')}）")
        else:
            print(f"  🧭 路由：不需要检索知识库—— {event.get('reason', '')}")
    elif kind == "model_tool_calls":
        names = "、".join(str(call.get("name", "")) for call in event.get("calls", []))
        print(f"  🤔 第 {event.get('step')} 轮：模型决定调用工具 {names}")
    elif kind == "tool_start":
        print(f"  🔧 调用工具 {event.get('name')} 参数={event.get('arguments', '')}")
    elif kind == "tool_result":
        status = "成功" if event.get("ok") else "失败"
        mark = "✅" if event.get("ok") else "❌"
        print(f"  {mark} 工具 {event.get('name')} {status}：{_short(str(event.get('output', '')))}")
    elif kind == "ticket_decision":
        if event.get("needs_ticket"):
            print(f"  🎫 建单判断：需要建单「{event.get('title', '')}」")
        else:
            print(f"  🎫 建单判断：不需要建单—— {event.get('reason', '')}")
    elif kind == "error":
        print(f"  ⚠️ 出错：{event.get('message', '')}")
    elif kind == "final":
        print(f"助手> {event.get('content', '')}")


def _specs(with_fetch: bool) -> list[MCPServerSpec]:
    specs = [service_tools_spec()]
    if with_fetch:
        specs.append(fetch_spec())
    return specs


async def _connect(with_fetch: bool, *, connect_timeout_s: float | None = None) -> list[Tool]:
    specs = _specs(with_fetch)
    print("正在连接 MCP server：" + "、".join(spec.name for spec in specs) + " …")
    # 外部 fetch 用 uvx 拉起，第一次可能要下载包，给更长的建连时间
    tools = await load_mcp_tools(specs, connect_timeout_s=connect_timeout_s or 30.0)
    print(f"拿到 {len(tools)} 个 MCP 工具\n")
    return tools


def _print_tools(tools: Sequence[Tool]) -> None:
    for tool in tools:
        schema = tool.parameters_schema()
        params = ", ".join(schema.get("properties", {}).keys()) or "无参数"
        first_line = tool.description.splitlines()[0] if tool.description else ""
        print(f"- {tool.name}（参数：{params}）\n    {first_line}")
        print(f"    inputSchema: {tool.parameters_schema()}")


async def main(question: str, *, list_only: bool, with_fetch: bool, email: str) -> None:
    try:
        mcp_tools = await _connect(with_fetch)
        if list_only:
            _print_tools(mcp_tools)
            return

        ctx = ToolContext(user_id=uuid4(), user_email=email)
        tools = [*default_tools(), *mcp_tools]
        print(f"可用工具：{', '.join(tool.name for tool in tools)}\n")
        print(f"你> {question}")
        async for event in stream_ticket_agent(question, ctx, tools=tools):
            _print_event(event)
    finally:
        await close_mcp_connections()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="ServicePilot W7 MCP client 演示")
    parser.add_argument("question", nargs="*", help="要问的问题（配合 --list 时忽略）")
    parser.add_argument("--list", action="store_true", help="只列出 MCP 工具，不调用模型")
    parser.add_argument("--fetch", action="store_true", help="额外连接外部 mcp-server-fetch")
    parser.add_argument("--email", default="demo@example.com", help="当前用户邮箱")
    args = parser.parse_args()

    if not args.list and not args.question:
        parser.error("请给出问题，或加 --list 只列工具")

    asyncio.run(
        main(
            " ".join(args.question).strip(),
            list_only=args.list,
            with_fetch=args.fetch,
            email=args.email,
        ),
        loop_factory=asyncio.SelectorEventLoop,
    )
