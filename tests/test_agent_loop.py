"""W5 手搓 Function Calling 循环测试（不连真实 LLM）。"""

import json
import uuid
from typing import Any

from packages.agent.loop import run_agent
from packages.agent.tools import ToolContext
from packages.agent.tools.orders import (
    MockOrder,
    OrderStatus,
    register_order,
    unregister_order,
)
from packages.core.llm import LLMResponse, ToolCall


def make_ctx(*, email: str = "agent@example.com") -> ToolContext:
    return ToolContext(user_id=uuid.uuid4(), user_email=email)


class ScriptedLLM:
    """按剧本依次返回预设回复，并记录每次模型收到的 messages。"""

    def __init__(self, replies: list[LLMResponse]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, messages, *, tools=None, temperature=0.2, **kwargs):
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools})
        return self.replies.pop(0)


def new_order(status: OrderStatus = OrderStatus.shipped) -> str:
    order_id = f"ORD-2026-{3000 + uuid.uuid4().int % 7000:04d}"
    register_order(
        MockOrder(
            order_id=order_id,
            owner_email="agent@example.com",
            status=status,
            items=("企业版年度订阅 x1",),
            total_amount=1299.0,
            tracking_no="SF1234567890",
        )
    )
    return order_id


async def test_agent_loop_executes_tool_and_returns_answer() -> None:
    order_id = new_order()
    try:
        llm = ScriptedLLM(
            [
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="call_1",
                            name="check_order",
                            arguments=json.dumps({"order_id": order_id}),
                        ),
                    ),
                ),
                LLMResponse(content="您的订单已发货。"),
            ]
        )
        result = await run_agent("我的订单到哪了", make_ctx(), llm_complete=llm)

        assert result.answer == "您的订单已发货。"
        assert result.stopped_reason is None
        assert result.llm_calls == 2
        assert len(result.tool_calls) == 1
        record = result.tool_calls[0]
        assert record.name == "check_order"
        assert record.ok is True
        assert json.loads(record.output)["data"]["status"] == "shipped"

        # 第二次请求给模型的历史：assistant(tool_calls) + tool(结果)
        roles = [m["role"] for m in llm.calls[1]["messages"]]
        assert roles == ["system", "user", "assistant", "tool"]
        assert llm.calls[1]["messages"][-1]["tool_call_id"] == "call_1"
        assert "shipped" in llm.calls[1]["messages"][-1]["content"]

        tool_names = [t["function"]["name"] for t in llm.calls[0]["tools"]]
        assert tool_names == [
            "search_docs",
            "get_ticket",
            "create_ticket",
            "check_order",
            "escalate_to_human",
            "refund_order",
        ]
    finally:
        unregister_order(order_id)


async def test_validation_error_is_visible_to_model_and_fixed() -> None:
    order_id = new_order(status=OrderStatus.delivered)
    try:
        llm = ScriptedLLM(
            [
                # 第一次：订单号格式不对
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(id="call_1", name="check_order", arguments='{"order_id":"12345"}'),
                    ),
                ),
                # 第二次：模型看到错误后改成正确订单号
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="call_2",
                            name="check_order",
                            arguments=json.dumps({"order_id": order_id}),
                        ),
                    ),
                ),
                LLMResponse(content="查到了，订单已签收。"),
            ]
        )
        result = await run_agent("帮我查订单", make_ctx(), llm_complete=llm)

        assert result.llm_calls == 3
        assert [r.ok for r in result.tool_calls] == [False, True]
        assert result.answer == "查到了，订单已签收。"

        # 模型第二次被调用时，看到的是第一次的参数校验错误（含字段名和 hint）
        second_tool_message = llm.calls[1]["messages"][-1]
        assert second_tool_message["role"] == "tool"
        payload = json.loads(second_tool_message["content"])
        assert payload["ok"] is False
        assert "order_id" in payload["error"]
        assert "hint" in payload
    finally:
        unregister_order(order_id)


async def test_unknown_tool_does_not_crash() -> None:
    llm = ScriptedLLM(
        [
            LLMResponse(
                content="",
                tool_calls=(ToolCall(id="c1", name="delete_everything", arguments="{}"),),
            ),
            LLMResponse(content="抱歉，我无法这样做。"),
        ]
    )
    result = await run_agent("删库", make_ctx(), llm_complete=llm)

    assert result.tool_calls[0].ok is False
    payload = json.loads(llm.calls[1]["messages"][-1]["content"])
    assert "未知工具" in payload["error"]
    assert "check_order" in payload["hint"]
    assert result.answer == "抱歉，我无法这样做。"


async def test_tool_business_error_is_returned_to_model() -> None:
    llm = ScriptedLLM(
        [
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id="c1",
                        name="check_order",
                        arguments='{"order_id":"ORD-2026-9999"}',
                    ),
                ),
            ),
            LLMResponse(content="没有查到这笔订单，请核对订单号。"),
        ]
    )
    result = await run_agent("查订单 ORD-2026-9999", make_ctx(), llm_complete=llm)

    assert result.tool_calls[0].ok is False
    payload = json.loads(llm.calls[1]["messages"][-1]["content"])
    assert "不属于当前用户" in payload["error"]
    assert "hint" in payload
    assert result.answer == "没有查到这笔订单，请核对订单号。"


async def test_multiple_tool_calls_in_one_turn() -> None:
    llm = ScriptedLLM(
        [
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(id="c1", name="search_docs", arguments='{"query":"密码重置"}'),
                    ToolCall(id="c2", name="search_docs", arguments='{"query":"退款政策"}'),
                ),
            ),
            LLMResponse(content="两个问题都查到了。"),
        ]
    )
    result = await run_agent("同时查两个问题", make_ctx(), llm_complete=llm)

    assert len(result.tool_calls) == 2
    assert all(record.ok for record in result.tool_calls)
    tool_messages = [m for m in llm.calls[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["c1", "c2"]


async def test_max_steps_stops_loop() -> None:
    calls: list[int] = []

    async def always_tool(messages, *, tools=None, temperature=0.2, **kwargs):
        calls.append(1)
        return LLMResponse(
            content="",
            tool_calls=(
                ToolCall(
                    id=f"c{len(calls)}",
                    name="search_docs",
                    arguments='{"query":"密码"}',
                ),
            ),
        )

    result = await run_agent("一直查", make_ctx(), max_steps=2, llm_complete=always_tool)

    assert len(calls) == 2
    assert result.llm_calls == 2
    assert result.stopped_reason == "max_steps"
    assert len(result.tool_calls) == 2
    assert "停止" in result.answer


async def test_history_is_passed_to_model() -> None:
    llm = ScriptedLLM([LLMResponse(content="好的")])
    await run_agent(
        "继续",
        make_ctx(),
        history=[
            {"role": "user", "content": "上一句"},
            {"role": "assistant", "content": "上一答"},
        ],
        llm_complete=llm,
    )
    roles = [m["role"] for m in llm.calls[0]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
