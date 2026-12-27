"""ServicePilot Agent 能力。

W5：手搓工具调用循环 + 结构化输出；W6 再接入 LangGraph / SSE。
"""

from packages.agent.loop import AgentResult, ToolCallRecord, run_agent
from packages.agent.structured import (
    StructuredOutputError,
    complete_structured,
    parse_structured,
)

__all__ = [
    "AgentResult",
    "StructuredOutputError",
    "ToolCallRecord",
    "complete_structured",
    "parse_structured",
    "run_agent",
]
