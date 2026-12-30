"""W6 LangGraph Agent 图测试（不连真实 LLM；建单落库那条需要 Postgres）。"""

import asyncio
import json
import uuid
from typing import Any
from uuid import UUID

import pytest
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool

import packages.agent.graph as graph_module
from packages.agent.graph import (
    build_initial_state,
    get_agent_graph,
    run_ticket_agent,
    stream_ticket_agent,
)
from packages.agent.schemas import RouteDecision, TicketDecision
from packages.agent.structured import StructuredOutputError
from packages.agent.tools import Tool, ToolContext, default_tools
from packages.agent.tools.orders import (
    MockOrder,
    OrderStatus,
    register_order,
    unregister_order,
)
from packages.core.config import get_settings
from packages.core.llm import LLMResponse, ToolCall

NO_RETRIEVAL = RouteDecision(needs_retrieval=False, reason="直接调工具或直接回答即可")
NO_TICKET = TicketDecision(needs_ticket=False, reason="已经解答清楚")


def make_ctx(*, email: str = "agent@example.com") -> ToolContext:
    return ToolContext(user_id=uuid.uuid4(), user_email=email)


class ScriptedLLM:
    """按剧本依次返回预设回复，并记录每次模型收到的 messages / tools。"""

    def __init__(self, replies: list[LLMResponse]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, messages, *, tools=None, temperature=0.2, **kwargs):
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools})
        assert self.replies, "脚本里的模型回复已经用完了"
        return self.replies.pop(0)


class ScriptedStructured:
    """按剧本依次返回结构化判断（RouteDecision / TicketDecision）。"""

    def __init__(self, decisions: list[Any]) -> None:
        self.decisions = list(decisions)
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, prompt, schema, **kwargs):
        self.calls.append({"prompt": prompt, "schema": schema})
        assert self.decisions, "脚本里的结构化判断已经用完了"
        return self.decisions.pop(0)


def patch_models(
    monkeypatch,
    *,
    decisions: list[Any],
    replies: list[LLMResponse],
) -> tuple[ScriptedLLM, ScriptedStructured]:
    llm = ScriptedLLM(replies)
    structured = ScriptedStructured(decisions)
    monkeypatch.setattr(graph_module, "acomplete", llm)
    monkeypatch.setattr(graph_module, "complete_structured", structured)
    return llm, structured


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


def test_graph_has_expected_nodes() -> None:
    nodes = set(get_agent_graph().get_graph().nodes)
    expected = {"classify", "retrieve", "agent", "run_tool", "decide_ticket", "create_ticket"}
    assert expected <= nodes


async def test_classify_skips_retrieval_and_agent_answers_directly(monkeypatch) -> None:
    llm, structured = patch_models(
        monkeypatch,
        decisions=[NO_RETRIEVAL, NO_TICKET],
        replies=[LLMResponse(content="您好，有什么可以帮您？")],
    )
    result = await run_ticket_agent("你好", make_ctx())

    assert result.answer == "您好，有什么可以帮您？"
    assert result.llm_calls == 1
    assert result.stopped_reason is None
    assert result.tool_calls == []
    assert result.needs_ticket is False
    # 依次调用了两次结构化判断：路由判断 + 建单判断
    assert [call["schema"] for call in structured.calls] == [RouteDecision, TicketDecision]
    # 没有检索，所以模型看到的只有 system + user
    roles = [m["role"] for m in llm.calls[0]["messages"]]
    assert roles == ["system", "user"]
    tool_names = [t["function"]["name"] for t in llm.calls[0]["tools"]]
    assert tool_names == [
        "search_docs",
        "get_ticket",
        "create_ticket",
        "check_order",
        "escalate_to_human",
        "refund_order",
    ]


async def test_classify_needs_retrieval_calls_search_docs_first(monkeypatch) -> None:
    llm, _ = patch_models(
        monkeypatch,
        decisions=[
            RouteDecision(needs_retrieval=True, search_query="密码重置", reason="需要查知识库"),
            NO_TICKET,
        ],
        replies=[LLMResponse(content="请在登录页重新申请重置链接。")],
    )
    result = await run_ticket_agent("密码重置链接失效了怎么办", make_ctx())

    assert result.answer == "请在登录页重新申请重置链接。"
    assert len(result.tool_calls) == 1
    first = result.tool_calls[0]
    assert first.name == "search_docs"
    assert first.step == 0
    assert first.ok is True
    assert "KB-001" in first.output

    # 模型收到的消息里多了一条知识库检索结果（SystemMessage）
    contents = [m["content"] for m in llm.calls[0]["messages"]]
    assert any("知识库检索结果" in c and "KB-001" in c for c in contents)


async def test_agent_tool_call_roundtrip_in_openai_message_format(monkeypatch) -> None:
    order_id = new_order()
    try:
        llm, _ = patch_models(
            monkeypatch,
            decisions=[NO_RETRIEVAL, NO_TICKET],
            replies=[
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
            ],
        )
        result = await run_ticket_agent("我的订单到哪了", make_ctx())

        assert result.answer == "您的订单已发货。"
        assert result.llm_calls == 2
        assert len(result.tool_calls) == 1
        record = result.tool_calls[0]
        assert record.name == "check_order"
        assert record.step == 1
        assert record.ok is True
        assert json.loads(record.output)["data"]["status"] == "shipped"

        # 第二次请求给模型的历史：system -> user -> assistant(tool_calls) -> tool(结果)
        second = llm.calls[1]["messages"]
        assert [m["role"] for m in second] == ["system", "user", "assistant", "tool"]
        assistant = second[2]
        assert assistant["tool_calls"][0]["id"] == "call_1"
        assert assistant["tool_calls"][0]["function"]["name"] == "check_order"
        assert order_id in assistant["tool_calls"][0]["function"]["arguments"]
        tool_message = second[3]
        assert tool_message["tool_call_id"] == "call_1"
        assert "shipped" in tool_message["content"]
    finally:
        unregister_order(order_id)


async def test_validation_error_is_visible_to_model_and_fixed(monkeypatch) -> None:
    order_id = new_order(status=OrderStatus.delivered)
    try:
        llm, _ = patch_models(
            monkeypatch,
            decisions=[NO_RETRIEVAL, NO_TICKET],
            replies=[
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
            ],
        )
        result = await run_ticket_agent("帮我查订单", make_ctx())

        assert result.llm_calls == 3
        assert [r.ok for r in result.tool_calls] == [False, True]
        assert result.answer == "查到了，订单已签收。"

        # 模型第二次被调用时，看到的是第一次的参数校验错误（含字段名和 hint）
        second_tool_message = llm.calls[1]["messages"][-1]
        assert second_tool_message["role"] == "tool"
        assert second_tool_message["tool_call_id"] == "call_1"
        payload = json.loads(second_tool_message["content"])
        assert payload["ok"] is False
        assert "order_id" in payload["error"]
        assert "hint" in payload
    finally:
        unregister_order(order_id)


async def test_unknown_tool_and_invalid_json_are_returned_to_model(monkeypatch) -> None:
    llm, _ = patch_models(
        monkeypatch,
        decisions=[NO_RETRIEVAL, NO_TICKET],
        replies=[
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(id="c1", name="delete_everything", arguments="{}"),
                    ToolCall(id="c2", name="search_docs", arguments="{not json"),
                ),
            ),
            LLMResponse(content="抱歉，我换个方式回答。"),
        ],
    )
    result = await run_ticket_agent("删库", make_ctx())

    assert result.answer == "抱歉，我换个方式回答。"
    assert [r.ok for r in result.tool_calls] == [False, False]

    tool_messages = {
        m["tool_call_id"]: json.loads(m["content"])
        for m in llm.calls[1]["messages"]
        if m["role"] == "tool"
    }
    assert "未知工具" in tool_messages["c1"]["error"]
    assert "check_order" in tool_messages["c1"]["hint"]
    assert "JSON" in tool_messages["c2"]["error"]
    assert "hint" in tool_messages["c2"]


class EchoArgs(BaseModel):
    text: str


async def test_parallel_tool_calls_run_in_parallel_branches(monkeypatch) -> None:
    active = 0
    max_active = 0

    async def handler(_ctx: ToolContext, args: EchoArgs) -> dict[str, str]:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.05)
        active -= 1
        return {"echo": args.text}

    echo_tool = Tool(name="echo", description="回显测试工具", args_model=EchoArgs, handler=handler)
    patch_models(
        monkeypatch,
        decisions=[NO_RETRIEVAL, NO_TICKET],
        replies=[
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(id="c1", name="echo", arguments='{"text":"a"}'),
                    ToolCall(id="c2", name="echo", arguments='{"text":"b"}'),
                ),
            ),
            LLMResponse(content="两个都完成了"),
        ],
    )
    result = await run_ticket_agent("并行测试", make_ctx(), tools=[echo_tool])

    # Send 把两个工具调用派成两个并行分支：两个 handler 同时处于执行中
    assert max_active == 2
    assert len(result.tool_calls) == 2
    assert {r.tool_call_id for r in result.tool_calls} == {"c1", "c2"}
    assert all(r.ok for r in result.tool_calls)


async def test_max_steps_stops_loop(monkeypatch) -> None:
    llm, structured = patch_models(
        monkeypatch,
        decisions=[NO_RETRIEVAL],
        replies=[
            LLMResponse(
                content="",
                tool_calls=(ToolCall(id="c1", name="search_docs", arguments='{"query":"密码"}'),),
            ),
            LLMResponse(
                content="",
                tool_calls=(ToolCall(id="c2", name="search_docs", arguments='{"query":"退款"}'),),
            ),
            LLMResponse(content="不应该走到这里"),
        ],
    )
    result = await run_ticket_agent("一直查", make_ctx(), max_steps=2)

    assert len(llm.calls) == 2
    assert result.llm_calls == 2
    assert result.stopped_reason == "max_steps"
    assert "停止" in result.answer
    # 第 1 轮的工具执行了；第 2 轮模型又要调工具时步数已用尽，不再执行
    assert len(result.tool_calls) == 1
    # 提前停止后不会再走建单判断
    assert len(structured.calls) == 1


async def test_loop_detection_stops_repeated_identical_calls(monkeypatch) -> None:
    llm, _ = patch_models(
        monkeypatch,
        decisions=[NO_RETRIEVAL],
        replies=[
            # 参数写法略有空格差异，规范化后指纹相同
            LLMResponse(
                content="",
                tool_calls=(ToolCall(id="c1", name="search_docs", arguments='{"query":"密码"}'),),
            ),
            LLMResponse(
                content="",
                tool_calls=(ToolCall(id="c2", name="search_docs", arguments='{"query": "密码"}'),),
            ),
            LLMResponse(
                content="",
                tool_calls=(ToolCall(id="c3", name="search_docs", arguments='{"query":"密码"}'),),
            ),
        ],
    )
    result = await run_ticket_agent("一直查同一个", make_ctx())

    assert len(llm.calls) == 3
    assert result.stopped_reason == "loop_detected"
    assert result.llm_calls == 3
    assert "重复" in result.answer
    # 第 3 次被判定为循环，这一轮的工具没有执行
    assert len(result.tool_calls) == 2


async def test_classify_falls_back_to_retrieval_on_structured_error(monkeypatch) -> None:
    async def fake_structured(prompt, schema, **kwargs):
        if schema is RouteDecision:
            raise StructuredOutputError("模型没按格式输出", attempts=3)
        return NO_TICKET

    async def fake_complete(messages, **kwargs):
        return LLMResponse(content="根据知识库，请重新申请链接。")

    monkeypatch.setattr(graph_module, "complete_structured", fake_structured)
    monkeypatch.setattr(graph_module, "acomplete", fake_complete)

    events = [e async for e in stream_ticket_agent("密码重置链接失效怎么办", make_ctx())]
    route = next(e for e in events if e["type"] == "route")
    assert route["needs_retrieval"] is True
    assert route["search_query"] == "密码重置链接失效怎么办"
    assert "路由判断失败" in route["reason"]

    tool_results = [e for e in events if e["type"] == "tool_result"]
    assert tool_results[0]["name"] == "search_docs"
    assert tool_results[0]["ok"] is True


async def test_decide_ticket_skipped_when_agent_already_escalated(monkeypatch) -> None:
    class EscalateArgs(BaseModel):
        reason: str

    async def escalate_handler(_ctx: ToolContext, args: EscalateArgs) -> dict[str, str]:
        return {"handoff_id": "ticket-1", "reason": args.reason}

    escalate_tool = Tool(
        name="escalate_to_human",
        description="转人工",
        args_model=EscalateArgs,
        handler=escalate_handler,
    )
    _llm, structured = patch_models(
        monkeypatch,
        # 只准备了路由判断；如果建单判断也调了模型，ScriptedStructured 会断言失败
        decisions=[NO_RETRIEVAL],
        replies=[
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(id="c1", name="escalate_to_human", arguments='{"reason":"需要人工"}'),
                ),
            ),
            LLMResponse(content="已为您转人工。"),
        ],
    )
    result = await run_ticket_agent("我要人工", make_ctx(), tools=[escalate_tool])

    assert result.answer == "已为您转人工。"
    assert [r.name for r in result.tool_calls] == ["escalate_to_human"]
    assert result.needs_ticket is False
    assert len(structured.calls) == 1


async def test_stream_events_order_and_final_event(monkeypatch) -> None:
    patch_models(
        monkeypatch,
        decisions=[NO_RETRIEVAL, NO_TICKET],
        replies=[
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(id="c1", name="check_order", arguments='{"order_id":"ORD-2026-1001"}'),
                ),
            ),
            LLMResponse(content="订单已发货。"),
        ],
    )
    ctx = make_ctx(email="demo@example.com")
    events = [e async for e in stream_ticket_agent("查订单 ORD-2026-1001", ctx)]

    assert [e["type"] for e in events] == [
        "route",
        "model_tool_calls",
        "tool_start",
        "tool_result",
        "ticket_decision",
        "final",
    ]
    assert events[0]["needs_retrieval"] is False
    assert events[1]["calls"] == [{"id": "c1", "name": "check_order"}]
    assert events[2]["name"] == "check_order"
    assert events[3]["ok"] is True
    final = events[-1]
    assert final["content"] == "订单已发货。"
    assert final["stopped_reason"] is None
    assert final["needs_ticket"] is False
    assert final["llm_calls"] == 2


async def test_overall_timeout_yields_error_event_and_raises_in_run(monkeypatch) -> None:
    async def fake_structured(prompt, schema, **kwargs):
        return NO_RETRIEVAL

    async def slow_complete(messages, **kwargs):
        await asyncio.sleep(5)
        return LLMResponse(content="太晚了")

    monkeypatch.setattr(graph_module, "complete_structured", fake_structured)
    monkeypatch.setattr(graph_module, "acomplete", slow_complete)

    events = [e async for e in stream_ticket_agent("你好", make_ctx(), timeout_s=0.05)]
    assert [e["type"] for e in events] == ["route", "error"]
    assert "超时" in events[-1]["message"]

    with pytest.raises(TimeoutError):
        await run_ticket_agent("你好", make_ctx(), timeout_s=0.05)


async def test_history_is_included_in_initial_state(monkeypatch) -> None:
    llm, _ = patch_models(
        monkeypatch,
        decisions=[NO_RETRIEVAL, NO_TICKET],
        replies=[LLMResponse(content="好的")],
    )
    await run_ticket_agent(
        "继续",
        make_ctx(),
        history=[
            {"role": "user", "content": "上一句"},
            {"role": "assistant", "content": "上一答"},
        ],
    )
    messages = llm.calls[0]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1]["content"] == "上一句"
    assert messages[2]["content"] == "上一答"
    assert messages[3]["content"] == "继续"

    state = build_initial_state("新问题")
    assert state["steps"] == 0
    assert state["tool_records"] == []
    assert state["stopped_reason"] is None


async def test_ticket_branch_creates_ticket_in_db_when_needed(
    client, make_auth, db_available, monkeypatch
) -> None:
    headers = make_auth()
    user = client.get("/v1/auth/me", headers=headers).json()
    title = f"密码重置链接持续失效-{uuid.uuid4().hex[:6]}"
    patch_models(
        monkeypatch,
        decisions=[
            NO_RETRIEVAL,
            TicketDecision(
                needs_ticket=True,
                title=title,
                description="用户多次申请重置链接仍提示失效，需要人工跟进核查。",
                reason="问题未解决",
            ),
        ],
        replies=[LLMResponse(content="已记录您的问题，我们会尽快跟进。")],
    )

    # 独立引擎 + NullPool，避免全局连接池绑定到别的测试事件循环
    engine = create_async_engine(get_settings().database_url, poolclass=NullPool)
    events: list[dict[str, Any]] = []
    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            ctx = ToolContext(
                user_id=UUID(user["id"]),
                user_email=user["email"],
                session=session,
            )
            events = [e async for e in stream_ticket_agent("重置链接一直失效", ctx)]

            result_event = next(e for e in events if e["type"] == "tool_result")
            ticket_id = json.loads(result_event["output"])["data"]["ticket_id"]
            get_ticket = {tool.name: tool for tool in default_tools()}["get_ticket"]
            check = await get_ticket.execute(ctx, {"ticket_id": ticket_id})
            assert json.loads(check.content)["data"]["title"] == title
    finally:
        await engine.dispose()

    assert [e["type"] for e in events] == [
        "route",
        "ticket_decision",
        "tool_start",
        "tool_result",
        "final",
    ]
    decision = next(e for e in events if e["type"] == "ticket_decision")
    assert decision["needs_ticket"] is True
    assert decision["title"] == title
    result_event = next(e for e in events if e["type"] == "tool_result")
    assert result_event["name"] == "create_ticket"
    assert result_event["ok"] is True
    assert json.loads(result_event["output"])["data"]["deduplicated"] is False
    assert events[-1]["needs_ticket"] is True
    assert events[-1]["content"] == "已记录您的问题，我们会尽快跟进。"
