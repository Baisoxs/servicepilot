"""ServicePilot Agent 能力。

W5：手搓工具调用循环 + 结构化输出（loop.py / structured.py / tools/）
W6：LangGraph 编排的单 Agent 工单处理图（graph.py / state.py / schemas.py）
"""

from packages.agent.graph import (
    AgentRunResult,
    build_agent_graph,
    get_agent_graph,
    run_ticket_agent,
    stream_ticket_agent,
)
from packages.agent.loop import AgentResult, ToolCallRecord, run_agent
from packages.agent.structured import (
    StructuredOutputError,
    complete_structured,
    parse_structured,
)

__all__ = [
    "AgentResult",
    "AgentRunResult",
    "StructuredOutputError",
    "ToolCallRecord",
    "build_agent_graph",
    "complete_structured",
    "get_agent_graph",
    "parse_structured",
    "run_agent",
    "run_ticket_agent",
    "stream_ticket_agent",
]
