"""W7 人工审批（interrupt + Command(resume)）测试。

需要 Postgres：interrupt 必须先有 checkpointer 存档才能暂停/恢复，Docker 没起时整组 skip。
"""

import json
import uuid
from collections.abc import Iterator
from typing import Any

import psycopg
import pytest

import packages.agent.graph as graph_module
from packages.agent.checkpoint import close_checkpointer
from packages.agent.graph import run_ticket_agent, stream_ticket_agent
from packages.agent.schemas import RouteDecision, TicketDecision
from packages.agent.tools import ToolContext
from packages.agent.tools.orders import (
    _ORDERS,
    MockOrder,
    OrderStatus,
    register_order,
    unregister_order,
)
from packages.core.config import get_settings
from packages.core.llm import LLMResponse, ToolCall

NO_RETRIEVAL = RouteDecision(needs_retrieval=False, reason="直接调工具即可")
NO_TICKET = TicketDecision(needs_ticket=False, reason="已经解答清楚")
OWNER = "agent@example.com"


class ScriptedLLM:
    def __init__(self, replies: list[LLMResponse]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, messages, *, tools=None, temperature=0.2, **kwargs):
        self.calls.append({"messages": [dict(m) for m in messages]})
        assert self.replies, "脚本里的模型回复已经用完了"
        return self.replies.pop(0)


class ScriptedStructured:
    def __init__(self, decisions: list[Any]) -> None:
        self.decisions = list(decisions)

    async def __call__(self, prompt, schema, **kwargs):
        assert self.decisions, "脚本里的结构化判断已经用完了"
        return self.decisions.pop(0)


def make_ctx() -> ToolContext:
    return ToolContext(user_id=uuid.uuid4(), user_email=OWNER)


def patch_models(
    monkeypatch,
    *,
    decisions: list[Any],
    replies: list[LLMResponse],
) -> ScriptedLLM:
    llm = ScriptedLLM(replies)
    structured = ScriptedStructured(decisions)
    monkeypatch.setattr(graph_module, "acomplete", llm)
    monkeypatch.setattr(graph_module, "complete_structured", structured)
    return llm


def new_order() -> str:
    order_id = f"ORD-2026-{3000 + uuid.uuid4().int % 7000:04d}"
    register_order(
        MockOrder(
            order_id=order_id,
            owner_email=OWNER,
            status=OrderStatus.delivered,
            items=("企业版年度订阅 x1",),
            total_amount=1299.0,
        )
    )
    return order_id


def refund_call(order_id: str, call_id: str = "c1") -> LLMResponse:
    return LLMResponse(
        content="",
        tool_calls=(
            ToolCall(
                id=call_id,
                name="refund_order",
                arguments=json.dumps({"order_id": order_id, "reason": "重复下单"}),
            ),
        ),
    )


@pytest.fixture
def thread_ids(db_available) -> Iterator[list[str]]:
    ids: list[str] = []
    yield ids
    if ids:
        url = get_settings().database_url.replace("postgresql+psycopg://", "postgresql://", 1)
        with psycopg.connect(url) as conn, conn.cursor() as cur:
            for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                cur.execute(f"DELETE FROM {table} WHERE thread_id = ANY(%s)", (ids,))
            conn.commit()


@pytest.fixture
def order_id() -> Iterator[str]:
    oid = new_order()
    yield oid
    unregister_order(oid)


async def test_stream_pauses_before_dangerous_tool_and_resumes_when_approved(
    monkeypatch, thread_ids: list[str], order_id: str
) -> None:
    patch_models(
        monkeypatch,
        decisions=[NO_RETRIEVAL, NO_TICKET],
        replies=[refund_call(order_id), LLMResponse(content="退款已受理，款项将原路退回。")],
    )
    thread_id = f"test-thread-{uuid.uuid4().hex}"
    thread_ids.append(thread_id)
    ctx = make_ctx()

    try:
        first = [e async for e in stream_ticket_agent("我要退款", ctx, thread_id=thread_id)]

        # 第 1 段：跑到退款工具前暂停，推 approval_required 后结束，没有 final
        assert [e["type"] for e in first] == ["route", "model_tool_calls", "approval_required"]
        request = first[-1]
        assert request["name"] == "refund_order"
        assert request["tool_call_id"] == "c1"
        assert json.loads(request["arguments"])["order_id"] == order_id
        assert request["interrupt_id"]
        # 还没执行：订单状态原封不动
        assert _ORDERS[order_id].status == OrderStatus.delivered

        # 第 2 段：人工批准后恢复，从暂停处接着跑
        second = [
            e
            async for e in stream_ticket_agent(
                None, ctx, thread_id=thread_id, resume={"approved": True, "comment": "核实无误"}
            )
        ]

        assert [e["type"] for e in second] == [
            "tool_start",
            "tool_result",
            "ticket_decision",
            "final",
        ]
        assert second[0]["name"] == "refund_order"
        assert second[1]["ok"] is True
        assert json.loads(second[1]["output"])["data"]["status"] == "refunded"
        assert second[-1]["content"] == "退款已受理，款项将原路退回。"
        assert second[-1]["llm_calls"] == 2
        assert _ORDERS[order_id].status == OrderStatus.refunded
    finally:
        await close_checkpointer()


async def test_stream_rejected_approval_skips_tool_and_tells_model(
    monkeypatch, thread_ids: list[str], order_id: str
) -> None:
    llm = patch_models(
        monkeypatch,
        decisions=[NO_RETRIEVAL, NO_TICKET],
        replies=[refund_call(order_id), LLMResponse(content="好的，退款没有办理。")],
    )
    thread_id = f"test-thread-{uuid.uuid4().hex}"
    thread_ids.append(thread_id)
    ctx = make_ctx()

    try:
        [e async for e in stream_ticket_agent("我要退款", ctx, thread_id=thread_id)]

        events = [
            e
            async for e in stream_ticket_agent(
                None, ctx, thread_id=thread_id, resume={"approved": False, "comment": "金额存疑"}
            )
        ]

        # 被拒绝：不发 tool_start（工具没执行），直接给模型一个失败的 tool 结果
        assert [e["type"] for e in events] == [
            "tool_result",
            "ticket_decision",
            "final",
        ]
        result = events[0]
        assert result["name"] == "refund_order"
        assert result["ok"] is False
        payload = json.loads(result["output"])
        assert "人工审批未通过" in payload["error"]
        assert "金额存疑" in payload["error"]
        assert payload["hint"]
        # 订单没被改
        assert _ORDERS[order_id].status == OrderStatus.delivered
        assert events[-1]["content"] == "好的，退款没有办理。"

        # 模型第二次被调用时看到的是「被拒绝」的 ToolMessage
        tool_message = llm.calls[1]["messages"][-1]
        assert tool_message["role"] == "tool"
        assert tool_message["tool_call_id"] == "c1"
        assert "人工审批未通过" in tool_message["content"]
    finally:
        await close_checkpointer()


async def test_run_returns_approval_request_and_malformed_resume_is_denied(
    monkeypatch, thread_ids: list[str], order_id: str
) -> None:
    patch_models(
        monkeypatch,
        decisions=[NO_RETRIEVAL, NO_TICKET],
        replies=[refund_call(order_id), LLMResponse(content="该操作未获批准。")],
    )
    thread_id = f"test-thread-{uuid.uuid4().hex}"
    thread_ids.append(thread_id)
    ctx = make_ctx()

    try:
        paused = await run_ticket_agent("我要退款", ctx, thread_id=thread_id)
        assert paused.interrupted is True
        assert paused.approval_request is not None
        assert paused.approval_request["type"] == "approval_required"
        assert paused.approval_request["name"] == "refund_order"
        assert paused.answer == ""
        assert _ORDERS[order_id].status == OrderStatus.delivered

        # approved 不是真正的 bool（字符串 "yes"）→ 安全默认：按拒绝处理
        resumed = await run_ticket_agent(None, ctx, thread_id=thread_id, resume={"approved": "yes"})
        assert resumed.interrupted is False
        assert resumed.approval_request is None
        assert resumed.answer == "该操作未获批准。"
        assert [r.name for r in resumed.tool_calls] == ["refund_order"]
        assert [r.ok for r in resumed.tool_calls] == [False]
        assert _ORDERS[order_id].status == OrderStatus.delivered
    finally:
        await close_checkpointer()


async def test_resume_without_thread_id_reports_error() -> None:
    events = [e async for e in stream_ticket_agent(None, make_ctx(), resume={"approved": True})]
    assert [e["type"] for e in events] == ["error"]
    assert "thread_id" in events[0]["message"]

    with pytest.raises(ValueError, match="thread_id"):
        await run_ticket_agent(None, make_ctx(), resume={"approved": True})
