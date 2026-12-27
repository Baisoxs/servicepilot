"""W6 LangGraph Agent 的共享状态（State）与运行时上下文（Context）。

两个概念的区别：
- State：图上所有节点共享的一份「数据」，随每一步更新。节点不直接改它，
  而是返回「要合并进去的那一小块」，由 reducer 决定怎么合并。
- Context：一次运行期间固定不变的「外部资源」（数据库会话、工具注册表、步数上限），
  通过 graph.ainvoke(..., context=...) 传给节点，不放进 State。
  因为 W7 会把 State 交给 checkpointer 持久化，而数据库会话这类对象不能序列化。
"""

import operator
from dataclasses import dataclass
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from packages.agent.loop import ToolCallRecord
from packages.agent.tools import ToolContext, ToolRegistry


class AgentState(TypedDict, total=False):
    """图上流动的状态。total=False 表示每个字段都可以暂时不存在，节点里用 state.get()。

    带 Annotated[..., reducer] 的字段是「可追加」的：
    - messages + add_messages：节点返回新消息时追加到列表末尾（按消息 id 去重），不是覆盖
    - tool_records + operator.add：多个并行工具分支各自返回记录，合并时把列表拼起来
    - call_signatures + operator.add：同上，记录每一轮模型请求的工具调用「指纹」
    不带 reducer 的字段是「后写覆盖先写」，比如 steps、needs_retrieval。
    """

    # ---- 对话消息：System / Human / AI / Tool 消息都在这里 ----
    messages: Annotated[list[AnyMessage], add_messages]

    # ---- 工具调用记录：给 SSE 步骤展示和最终结果用（复用 W5 的 ToolCallRecord）----
    tool_records: Annotated[list[ToolCallRecord], operator.add]

    # ---- 循环检测：每次模型请求工具调用时记下 "工具名|参数" 指纹 ----
    call_signatures: Annotated[list[str], operator.add]

    # ---- 计数与终止原因 ----
    steps: int  # agent 节点已经调用过模型的次数
    stopped_reason: str | None  # None=正常结束；max_steps / loop_detected / timeout

    # ---- 路由节点写入、条件边读取 ----
    needs_retrieval: bool
    search_query: str

    # ---- 建单判断节点写入、条件边读取 ----
    needs_ticket: bool
    ticket_title: str
    ticket_description: str

    # ---- 最终回答（流结束时 SSE 落库和前端展示用）----
    final_answer: str


@dataclass(slots=True)
class AgentContext:
    """一次图运行固定不变的依赖，对应 StateGraph(..., context_schema=AgentContext)。"""

    tool_context: ToolContext
    registry: ToolRegistry
    max_steps: int | None = None
