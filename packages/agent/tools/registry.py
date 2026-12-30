"""工具注册表：集中管理「有哪些工具」，供模型循环按名字查找。

工具太多时模型容易选错。常见治理方式：
- 描述写清边界（什么时候用/不用）
- 按场景只给模型看一部分工具（本注册表支持传入子集）
- 后续可做检索式工具选择 / 工具分组（W7 MCP 再扩展）
"""

from collections.abc import Iterable, Iterator
from typing import Any

from packages.agent.tools.base import Tool
from packages.agent.tools.escalate import escalate_to_human_tool
from packages.agent.tools.orders import check_order_tool, refund_order_tool
from packages.agent.tools.search_docs import search_docs_tool
from packages.agent.tools.tickets import create_ticket_tool, get_ticket_tool


def default_tools() -> list[Tool[Any]]:
    """W5 的 5 个工具 + W7 的退款工具（requires_approval=True，执行前要人工审批）。"""
    return [
        search_docs_tool,
        get_ticket_tool,
        create_ticket_tool,
        check_order_tool,
        escalate_to_human_tool,
        refund_order_tool,
    ]


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool[Any]]) -> None:
        self._tools: dict[str, Tool[Any]] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"工具名重复：{tool.name}")
            self._tools[tool.name] = tool

    def get(self, name: str) -> Tool[Any] | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.to_openai_tool() for tool in self._tools.values()]

    def __iter__(self) -> Iterator[Tool[Any]]:
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)
