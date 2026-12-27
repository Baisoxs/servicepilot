"""W6：用 LangGraph StateGraph 编排单 Agent 工单处理流程。

图的结构（节点 = 工位，边 = 传送带）：

    START -> classify ──(需要检索)──> retrieve ──> agent
               └──────(不需要检索)──────────────> agent
    agent ──(模型要调工具，Send 并行分发)──> run_tool ──> agent   （ReAct 循环）
      ├──(给出最终回答)──> decide_ticket ──(需要建单)──> create_ticket ──> END
      │                        └──────(不需要)──────────────────────────> END
      └──(步数用尽 / 检测到循环)────────────────────────────────────────> END

和 W5 手写 for 循环的区别：
- 每个工位是一个独立函数，只读 state、只返回「要合并的那一小块」；
- 分支用条件边表达（classify 后、agent 后、decide_ticket 后）；
- 同一轮多个工具调用用 Send 并行分支执行，靠 operator.add reducer 汇总记录；
- 每个节点用 get_stream_writer() 推步骤事件，SSE 直接把事件转给前端。

流式事件（dict，type 字段区分）：
- route            {needs_retrieval, search_query, reason}
- model_tool_calls {step, calls: [{id, name}]}
- tool_start       {step, tool_call_id, name, arguments}
- tool_result      {step, tool_call_id, name, ok, output}
- ticket_decision  {needs_ticket, title, description, reason}
- final            {content, stopped_reason, needs_ticket, llm_calls}
- error            {message}（只在整轮超时时由 stream_ticket_agent 发出）
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any
from uuid import uuid4

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send

from packages.agent.loop import AGENT_SYSTEM_PROMPT, ToolCallRecord
from packages.agent.schemas import RouteDecision, TicketDecision
from packages.agent.state import AgentContext, AgentState
from packages.agent.structured import StructuredOutputError, complete_structured
from packages.agent.tools import Tool, ToolContext, ToolRegistry, ToolResult, default_tools
from packages.core.config import get_settings
from packages.core.llm import ToolCall, acomplete

logger = logging.getLogger(__name__)

_MAX_STEPS_ANSWER = (
    "抱歉，这个问题需要的处理步骤太多，我已经停止继续尝试。"
    "请补充更多信息，或者告诉我是否需要转人工处理。"
)
_LOOP_DETECTED_ANSWER = (
    "我发现自己一直在重复同样的操作，已经停止以免浪费您的时间。"
    "请补充更具体的信息（比如正确的订单号或工单号），或者告诉我是否需要转人工处理。"
)

# 只要本轮已经通过这两个工具建过单，decide_ticket 就不再重复建单
_TICKET_TOOLS = frozenset({"create_ticket", "escalate_to_human"})

# 模型生成的参数如果不是合法 JSON 对象，就用这个 key 原样包起来传递，
# 这样 Tool.execute 仍能看到原始字符串并返回「参数不是合法的 JSON」的提示
_RAW_ARGS_KEY = "__raw_arguments__"

_ROUTE_SYSTEM = "你是企业技术支持工单的入口分类器，只判断回答用户问题前是否需要先检索企业知识库。"
_ROUTE_PROMPT = (
    "用户问题：{question}\n\n"
    "判断规则：\n"
    "- 询问产品用法、故障原因、政策规则（如密码重置、登录锁定、退款、物流、发票）"
    "需要查资料才能回答 → needs_retrieval=true，并给出简洁的检索词\n"
    "- 寒暄、查订单/工单状态等可以直接调用业务工具解决、不需要查资料 → needs_retrieval=false"
)
_TICKET_SYSTEM = (
    "你是企业技术支持工单的质检员，根据用户问题和助手回答，判断是否需要建一张工单留给后续跟进。"
)
_TICKET_PROMPT = (
    "用户问题：{question}\n\n助手回答：{answer}\n\n"
    "判断规则：\n"
    "- 问题还没解决、需要人工或其他团队继续跟进、用户明确要求跟进 → needs_ticket=true，"
    "并给出清晰的标题和描述\n"
    "- 已经解答清楚、用户自己按步骤操作即可、不需要后续处理 → needs_ticket=false，"
    "title 和 description 留空字符串"
)


# ---------------------------------------------------------------------------
# 消息格式转换：LangChain 消息对象 <-> OpenAI 兼容接口的 dict
# ---------------------------------------------------------------------------


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False, default=str)


def _parse_tool_arguments(raw: str) -> dict[str, Any]:
    """把模型给的参数 JSON 字符串解析成 dict；不合法时包成标记 dict 保留原文。"""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {_RAW_ARGS_KEY: raw}
    if isinstance(data, dict):
        return data
    return {_RAW_ARGS_KEY: raw}


def _raw_arguments(tool_call: Mapping[str, Any]) -> str:
    """从 AIMessage 的 tool_call 里还原出参数字符串（Send 给执行节点用）。"""
    args = tool_call.get("args") or {}
    if isinstance(args, dict) and set(args) == {_RAW_ARGS_KEY}:
        return str(args[_RAW_ARGS_KEY])
    return json.dumps(args, ensure_ascii=False)


def to_openai_messages(messages: Sequence[AnyMessage]) -> list[dict[str, Any]]:
    """把 LangChain 消息对象转回 OpenAI 兼容接口要求的 messages 格式。"""
    converted: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, SystemMessage):
            converted.append({"role": "system", "content": _text(message.content)})
        elif isinstance(message, HumanMessage):
            converted.append({"role": "user", "content": _text(message.content)})
        elif isinstance(message, AIMessage):
            item: dict[str, Any] = {"role": "assistant", "content": message.content or None}
            if message.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": _raw_arguments(call),
                        },
                    }
                    for call in message.tool_calls
                ]
            converted.append(item)
        elif isinstance(message, ToolMessage):
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": message.tool_call_id,
                    "content": _text(message.content),
                }
            )
    return converted


def _last_user_text(messages: Sequence[AnyMessage]) -> str:
    """取最近一条用户消息的文本（当前问题就是最后一条 HumanMessage）。"""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return _text(message.content)
    return ""


def _normalize_args(raw: str) -> str:
    """规范化参数 JSON（去空白、key 排序），避免因空格差异漏判重复调用。"""
    try:
        return json.dumps(json.loads(raw), ensure_ascii=False, sort_keys=True)
    except (json.JSONDecodeError, TypeError):
        return raw.strip()


def _call_signature(tool_calls: Sequence[ToolCall]) -> str:
    """一轮里所有工具调用的指纹：同一轮里多个调用的顺序不影响指纹。"""
    parts = sorted(f"{call.name}|{_normalize_args(call.arguments)}" for call in tool_calls)
    return " ; ".join(parts)


def _record_event(record: ToolCallRecord) -> dict[str, Any]:
    return {
        "type": "tool_result",
        "step": record.step,
        "tool_call_id": record.tool_call_id,
        "name": record.name,
        "ok": record.ok,
        "output": record.output,
    }


def _stop_update(answer: str, reason: str, steps: int) -> dict[str, Any]:
    return {
        "messages": [AIMessage(content=answer)],
        "steps": steps,
        "final_answer": answer,
        "stopped_reason": reason,
    }


# ---------------------------------------------------------------------------
# 节点
# ---------------------------------------------------------------------------


async def classify_node(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    """判断是否需要先检索知识库（结构化输出）。失败时保守地默认检索。"""
    question = _last_user_text(state["messages"])
    writer = get_stream_writer()
    try:
        decision = await complete_structured(
            _ROUTE_PROMPT.format(question=question),
            RouteDecision,
            system=_ROUTE_SYSTEM,
        )
        needs_retrieval = decision.needs_retrieval
        search_query = decision.search_query.strip() if needs_retrieval else ""
        reason = decision.reason
    except StructuredOutputError:
        logger.warning("路由判断失败，默认先检索知识库", exc_info=True)
        needs_retrieval = True
        search_query = question.strip()[:200]
        reason = "路由判断失败，保守起见先检索知识库"

    writer(
        {
            "type": "route",
            "needs_retrieval": needs_retrieval,
            "search_query": search_query,
            "reason": reason,
        }
    )
    return {"needs_retrieval": needs_retrieval, "search_query": search_query}


async def retrieve_node(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    """按路由结果调用 search_docs，把检索结果作为参考消息追加进对话。"""
    ctx = runtime.context
    tool = ctx.registry.get("search_docs")
    if tool is None:
        return {}

    query = (state.get("search_query") or _last_user_text(state["messages"])).strip()[:200]
    raw_args = json.dumps({"query": query, "top_k": 3}, ensure_ascii=False)
    tool_call_id = f"retrieve_{uuid4().hex[:8]}"
    step = state.get("steps", 0)
    writer = get_stream_writer()
    writer(
        {
            "type": "tool_start",
            "step": step,
            "tool_call_id": tool_call_id,
            "name": "search_docs",
            "arguments": raw_args,
        }
    )
    result = await tool.execute(ctx.tool_context, raw_args)
    record = ToolCallRecord(
        step=step,
        tool_call_id=tool_call_id,
        name="search_docs",
        arguments=raw_args,
        ok=result.ok,
        output=result.content,
    )
    writer(_record_event(record))
    knowledge = SystemMessage(content=f"【知识库检索结果（search_docs）】\n{result.content}")
    return {"messages": [knowledge], "tool_records": [record]}


async def agent_node(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    """ReAct 的 reason 环节：调模型，模型要么回答，要么请求调用工具。

    循环治理都在这里：
    - 最大步数：模型调用次数超过 agent_max_steps 就停止
    - 循环检测：同一组「工具名 + 参数」重复超过 agent_max_repeat_calls 次就停止
    """
    ctx = runtime.context
    settings = get_settings()
    limit = ctx.max_steps if ctx.max_steps is not None else settings.agent_max_steps
    steps = state.get("steps", 0)

    if steps >= limit:
        return _stop_update(_MAX_STEPS_ANSWER, "max_steps", steps)

    steps += 1
    writer = get_stream_writer()
    reply = await acomplete(
        messages=to_openai_messages(state["messages"]),
        tools=ctx.registry.schemas(),
        temperature=0.2,
    )

    if not reply.tool_calls:
        answer = reply.content.strip()
        return {
            "messages": [AIMessage(content=answer)],
            "steps": steps,
            "final_answer": answer,
            "stopped_reason": None,
        }

    # 循环检测：把这一轮请求的工具调用指纹和历史比较
    signature = _call_signature(reply.tool_calls)
    occurrences = list(state.get("call_signatures", [])).count(signature) + 1
    if occurrences > settings.agent_max_repeat_calls:
        logger.info("检测到重复的工具调用（第 %d 次），停止循环", occurrences)
        return _stop_update(_LOOP_DETECTED_ANSWER, "loop_detected", steps)

    if steps >= limit:
        return _stop_update(_MAX_STEPS_ANSWER, "max_steps", steps)

    ai_message = AIMessage(
        content=reply.content or "",
        tool_calls=[
            {
                "name": call.name,
                "args": _parse_tool_arguments(call.arguments),
                "id": call.id,
                "type": "tool_call",
            }
            for call in reply.tool_calls
        ],
    )
    writer(
        {
            "type": "model_tool_calls",
            "step": steps,
            "calls": [{"id": call.id, "name": call.name} for call in reply.tool_calls],
        }
    )
    return {"messages": [ai_message], "steps": steps, "call_signatures": [signature]}


async def run_tool_node(payload: dict[str, Any], runtime: Runtime[AgentContext]) -> dict[str, Any]:
    """ReAct 的 act/observe 环节：执行一个工具调用，结果作为 ToolMessage 回传。

    同一轮多个工具调用时，条件边会用 Send 为每个调用各派发一份 payload，
    LangGraph 会并行执行多个 run_tool 分支。
    """
    ctx = runtime.context
    call = payload["tool_call"]
    step = int(payload.get("step", 0))
    name = str(call.get("name") or "")
    tool_call_id = str(call.get("id") or f"call_{uuid4().hex[:8]}")
    raw_args = _raw_arguments(call)
    writer = get_stream_writer()
    writer(
        {
            "type": "tool_start",
            "step": step,
            "tool_call_id": tool_call_id,
            "name": name,
            "arguments": raw_args,
        }
    )

    tool = ctx.registry.get(name)
    if tool is None:
        result = ToolResult.failure(
            f"未知工具：{name}",
            hint=f"可用工具：{', '.join(ctx.registry.names())}。请只调用提供的工具。",
        )
    else:
        result = await tool.execute(ctx.tool_context, raw_args)

    record = ToolCallRecord(
        step=step,
        tool_call_id=tool_call_id,
        name=name,
        arguments=raw_args,
        ok=result.ok,
        output=result.content,
    )
    writer(_record_event(record))
    return {
        "messages": [
            ToolMessage(content=result.content, tool_call_id=tool_call_id, name=name),
        ],
        "tool_records": [record],
    }


async def decide_ticket_node(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    """回答完之后做结构化判断：这个问题要不要建工单留给后续跟进。"""
    writer = get_stream_writer()
    records = state.get("tool_records", [])
    if any(record.name in _TICKET_TOOLS for record in records):
        reason = "本轮已经建过工单或转过人工，不再重复建单"
        writer(
            {
                "type": "ticket_decision",
                "needs_ticket": False,
                "title": "",
                "description": "",
                "reason": reason,
            }
        )
        return {"needs_ticket": False, "ticket_title": "", "ticket_description": ""}

    question = _last_user_text(state["messages"])
    answer = state.get("final_answer", "")
    try:
        decision = await complete_structured(
            _TICKET_PROMPT.format(question=question, answer=answer),
            TicketDecision,
            system=_TICKET_SYSTEM,
        )
    except StructuredOutputError:
        logger.warning("建单判断失败，默认不自动建单", exc_info=True)
        writer(
            {
                "type": "ticket_decision",
                "needs_ticket": False,
                "title": "",
                "description": "",
                "reason": "建单判断失败，默认不自动建单",
            }
        )
        return {"needs_ticket": False, "ticket_title": "", "ticket_description": ""}

    title = decision.title.strip() if decision.needs_ticket else ""
    description = decision.description.strip() if decision.needs_ticket else ""
    writer(
        {
            "type": "ticket_decision",
            "needs_ticket": decision.needs_ticket,
            "title": title,
            "description": description,
            "reason": decision.reason,
        }
    )
    return {
        "needs_ticket": decision.needs_ticket,
        "ticket_title": title,
        "ticket_description": description,
    }


async def create_ticket_node(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    """条件边判定需要建单后，用 create_ticket 工具真正落库。"""
    ctx = runtime.context
    step = state.get("steps", 0)
    tool_call_id = f"ticket_{uuid4().hex[:8]}"
    raw_args = json.dumps(
        {
            "title": state.get("ticket_title", ""),
            "description": state.get("ticket_description", ""),
        },
        ensure_ascii=False,
    )
    writer = get_stream_writer()
    writer(
        {
            "type": "tool_start",
            "step": step,
            "tool_call_id": tool_call_id,
            "name": "create_ticket",
            "arguments": raw_args,
        }
    )

    tool = ctx.registry.get("create_ticket")
    if tool is None:
        result = ToolResult.failure(
            "未知工具：create_ticket",
            hint="当前工具集里没有 create_ticket，无法建单。",
        )
    else:
        result = await tool.execute(ctx.tool_context, raw_args)

    record = ToolCallRecord(
        step=step,
        tool_call_id=tool_call_id,
        name="create_ticket",
        arguments=raw_args,
        ok=result.ok,
        output=result.content,
    )
    writer(_record_event(record))
    return {"tool_records": [record]}


# ---------------------------------------------------------------------------
# 条件边：只读 state（或返回 Send 列表），决定下一步去哪
# ---------------------------------------------------------------------------


def route_after_classify(state: AgentState) -> str:
    return "retrieve" if state.get("needs_retrieval") else "agent"


def route_after_agent(state: AgentState) -> list[Send] | str:
    """模型要调工具 → 每个工具调用一个 Send 并行分支；否则进入建单判断。"""
    if state.get("stopped_reason"):
        return END
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None) or []
    if not calls:
        return "decide_ticket"
    step = state.get("steps", 0)
    return [Send("run_tool", {"tool_call": call, "step": step}) for call in calls]


def route_after_decide(state: AgentState) -> str:
    return "create_ticket" if state.get("needs_ticket") else END


# ---------------------------------------------------------------------------
# 组装图 + 对外入口
# ---------------------------------------------------------------------------


def build_agent_graph():
    """组装并编译图。节点与边的连接关系一目了然，复习时先看这个函数。"""
    builder = StateGraph(AgentState, context_schema=AgentContext)
    builder.add_node("classify", classify_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("agent", agent_node)
    builder.add_node("run_tool", run_tool_node)
    builder.add_node("decide_ticket", decide_ticket_node)
    builder.add_node("create_ticket", create_ticket_node)

    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", route_after_classify, ["retrieve", "agent"])
    builder.add_edge("retrieve", "agent")
    builder.add_conditional_edges("agent", route_after_agent, ["run_tool", "decide_ticket", END])
    builder.add_edge("run_tool", "agent")
    builder.add_conditional_edges("decide_ticket", route_after_decide, ["create_ticket", END])
    builder.add_edge("create_ticket", END)
    return builder.compile()


@lru_cache
def get_agent_graph():
    """编译一次反复用：图本身无状态，每次请求的差异都在 state 和 context 里。"""
    return build_agent_graph()


def build_initial_state(
    question: str,
    history: Sequence[Mapping[str, Any]] | None = None,
    *,
    system: str | None = None,
) -> AgentState:
    """把系统提示 + 历史消息 + 当前问题组装成图运行的初始 state。"""
    messages: list[AnyMessage] = [SystemMessage(content=system or AGENT_SYSTEM_PROMPT)]
    for item in history or ():
        role = item.get("role")
        content = _text(item.get("content", ""))
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    messages.append(HumanMessage(content=question))
    return {
        "messages": messages,
        "tool_records": [],
        "call_signatures": [],
        "steps": 0,
        "stopped_reason": None,
        "needs_retrieval": False,
        "search_query": "",
        "needs_ticket": False,
        "ticket_title": "",
        "ticket_description": "",
        "final_answer": "",
    }


def _build_context(
    tool_context: ToolContext,
    *,
    tools: Iterable[Tool[Any]] | None = None,
    max_steps: int | None = None,
) -> AgentContext:
    registry = ToolRegistry(tools if tools is not None else default_tools())
    return AgentContext(tool_context=tool_context, registry=registry, max_steps=max_steps)


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    answer: str
    tool_calls: list[ToolCallRecord]
    llm_calls: int
    stopped_reason: str | None = None
    needs_ticket: bool = False


async def run_ticket_agent(
    question: str,
    tool_context: ToolContext,
    *,
    history: Sequence[Mapping[str, Any]] | None = None,
    tools: Iterable[Tool[Any]] | None = None,
    max_steps: int | None = None,
    timeout_s: float | None = None,
    system: str | None = None,
) -> AgentRunResult:
    """非流式跑一次 Agent 图，返回最终回答和调用记录（终端演示/测试用）。"""
    settings = get_settings()
    timeout = timeout_s if timeout_s is not None else settings.agent_timeout_s
    ctx = _build_context(tool_context, tools=tools, max_steps=max_steps)
    initial = build_initial_state(question, history, system=system)
    async with asyncio.timeout(timeout):
        final = await get_agent_graph().ainvoke(initial, context=ctx)
    return AgentRunResult(
        answer=final.get("final_answer", ""),
        tool_calls=list(final.get("tool_records", [])),
        llm_calls=int(final.get("steps", 0)),
        stopped_reason=final.get("stopped_reason"),
        needs_ticket=bool(final.get("needs_ticket", False)),
    )


async def stream_ticket_agent(
    question: str,
    tool_context: ToolContext,
    *,
    history: Sequence[Mapping[str, Any]] | None = None,
    tools: Iterable[Tool[Any]] | None = None,
    max_steps: int | None = None,
    timeout_s: float | None = None,
    system: str | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """流式跑 Agent 图：原样转发节点推的 custom 事件，最后补一条 final 事件。

    整轮超时（agent_timeout_s）在这里兜底：超时发一条 error 事件后结束。
    """
    settings = get_settings()
    timeout = timeout_s if timeout_s is not None else settings.agent_timeout_s
    ctx = _build_context(tool_context, tools=tools, max_steps=max_steps)
    initial = build_initial_state(question, history, system=system)

    final_answer = ""
    stopped_reason: str | None = None
    needs_ticket = False
    llm_calls = 0

    try:
        async with asyncio.timeout(timeout):
            async for mode, chunk in get_agent_graph().astream(
                initial,
                context=ctx,
                stream_mode=["custom", "updates"],
            ):
                if mode == "custom":
                    yield chunk
                elif mode == "updates":
                    for update in chunk.values():
                        if not update:
                            continue
                        if "final_answer" in update:
                            final_answer = update["final_answer"]
                        if "stopped_reason" in update:
                            stopped_reason = update["stopped_reason"]
                        if "needs_ticket" in update:
                            needs_ticket = bool(update["needs_ticket"])
                        if "steps" in update:
                            llm_calls = int(update["steps"])
    except TimeoutError:
        logger.warning("Agent 运行超时（%s 秒），中止", timeout)
        yield {"type": "error", "message": f"Agent 运行超时（超过 {timeout:g} 秒），已中止。"}
        return

    yield {
        "type": "final",
        "content": final_answer,
        "stopped_reason": stopped_reason,
        "needs_ticket": needs_ticket,
        "llm_calls": llm_calls,
    }
