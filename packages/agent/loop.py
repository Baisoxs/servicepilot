"""手搓 Function Calling 循环：模型表达意图，服务端执行工具。

一轮流程（ReAct 的雏形）：
1. 把「历史消息 + 工具清单」发给模型
2. 模型要么直接回答文字，要么给出 tool_calls（工具名 + JSON 参数）
3. 我们解析/校验参数 -> 执行工具 -> 把结果（成功或失败）作为 tool 消息回传
4. 重复直到模型给出最终回答，或达到最大步数

W6 会用 LangGraph 重写这套编排；W5 先手写一遍，理解每一步到底发生了什么。
"""

import logging
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from packages.agent.tools import Tool, ToolContext, ToolRegistry, ToolResult, default_tools
from packages.core.config import get_settings
from packages.core.llm import LLMResponse, acomplete

logger = logging.getLogger(__name__)

CompleteFn = Callable[..., Awaitable[LLMResponse]]

AGENT_SYSTEM_PROMPT = """你是 ServicePilot 企业技术支持助手。
请遵守以下规则：
1. 先理解用户问题；需要查资料、查工单/订单或建单时，调用提供的工具，不要凭空编造。
2. 工具返回 ok=false 时，阅读 error 和 hint，修正参数后再试
   （同一个错误不要连续重试超过 2 次），或者换工具/向用户追问。
3. 工具查不到结果或问题超出能力范围时，如实告知用户；必要时调用 escalate_to_human 转人工。
4. 创建工单前确保标题和描述清晰；不要向用户索要 user_id、邮箱等已在服务端绑定的身份信息。
5. 用简洁、可执行的中文回答。"""

_MAX_STEPS_ANSWER = (
    "抱歉，这个问题需要的处理步骤太多，我已经停止继续尝试。"
    "请补充更多信息，或者告诉我是否需要转人工处理。"
)


@dataclass(frozen=True, slots=True)
class ToolCallRecord:
    """一次工具调用的记录，方便调试、测试，W6 也会把它变成前端可见的步骤。"""

    step: int
    tool_call_id: str
    name: str
    arguments: str
    ok: bool
    output: str


@dataclass(frozen=True, slots=True)
class AgentResult:
    answer: str
    tool_calls: list[ToolCallRecord]
    llm_calls: int
    stopped_reason: str | None = None  # None=正常结束，max_steps=步数用尽


async def run_agent(
    user_message: str,
    ctx: ToolContext,
    *,
    tools: Iterable[Tool[Any]] | None = None,
    history: Sequence[Mapping[str, Any]] | None = None,
    system: str | None = None,
    max_steps: int | None = None,
    temperature: float = 0.2,
    llm_complete: CompleteFn | None = None,
) -> AgentResult:
    """执行一个完整的工具调用循环，返回最终回答和调用记录。"""
    registry = ToolRegistry(tools if tools is not None else default_tools())
    complete = llm_complete or acomplete
    limit = max_steps if max_steps is not None else get_settings().agent_max_steps

    messages: list[dict[str, Any]] = [{"role": "system", "content": system or AGENT_SYSTEM_PROMPT}]
    if history:
        messages.extend(dict(item) for item in history)
    messages.append({"role": "user", "content": user_message})

    tool_schemas = registry.schemas()
    records: list[ToolCallRecord] = []

    for step in range(1, limit + 1):
        reply = await complete(
            messages=messages,
            tools=tool_schemas,
            temperature=temperature,
        )

        if not reply.tool_calls:
            return AgentResult(
                answer=reply.content.strip(),
                tool_calls=records,
                llm_calls=step,
            )

        # 先把模型这一轮的 assistant 消息（含 tool_calls）放回历史，
        # 否则下一轮的 tool 消息找不到对应的调用 id，OpenAI 兼容接口会报 400
        messages.append(
            {
                "role": "assistant",
                "content": reply.content or None,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments},
                    }
                    for call in reply.tool_calls
                ],
            }
        )

        for call in reply.tool_calls:
            tool = registry.get(call.name)
            if tool is None:
                result = ToolResult.failure(
                    f"未知工具：{call.name}",
                    hint=f"可用工具：{', '.join(registry.names())}。请只调用提供的工具。",
                )
            else:
                result = await tool.execute(ctx, call.arguments)

            records.append(
                ToolCallRecord(
                    step=step,
                    tool_call_id=call.id,
                    name=call.name,
                    arguments=call.arguments,
                    ok=result.ok,
                    output=result.content,
                )
            )

            # 工具结果必须带上 tool_call_id 回传，模型才知道这是哪一次调用的结果
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result.content,
                }
            )

    logger.info("Agent 达到最大步数 %d，停止循环", limit)
    return AgentResult(
        answer=_MAX_STEPS_ANSWER,
        tool_calls=records,
        llm_calls=limit,
        stopped_reason="max_steps",
    )
