"""W7 第 8 步：/v1/agent/chat 的人工审批（approval_required -> 批准/拒绝恢复）接口测试。

需要 Postgres（checkpoint 存在库里），Docker 没起时整组 skip。
"""

import json
import uuid
from collections.abc import Iterator
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient

import packages.agent.graph as graph_module
from packages.agent.schemas import RouteDecision, TicketDecision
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


class ScriptedLLM:
    def __init__(self, replies: list[LLMResponse]) -> None:
        self.replies = list(replies)

    async def __call__(self, messages, **kwargs):
        assert self.replies, "脚本里的模型回复已经用完了"
        return self.replies.pop(0)


def parse_sse(body: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in body.splitlines():
        if not line.startswith("data: "):
            continue
        data = line.removeprefix("data: ")
        if data == "[DONE]":
            continue
        events.append(json.loads(data))
    return events


def post_stream(
    client: TestClient, headers: dict[str, str], payload: dict[str, Any]
) -> list[dict[str, Any]]:
    with client.stream("POST", "/v1/agent/chat", json=payload, headers=headers) as resp:
        assert resp.status_code == 200, resp.read()
        body = "".join(resp.iter_text())
    assert "data: [DONE]" in body
    return parse_sse(body)


def create_conversation(client: TestClient, headers: dict[str, str]) -> str:
    resp = client.post("/v1/conversations", json={"title": "approval"}, headers=headers)
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


def patch_models(monkeypatch, replies: list[LLMResponse], owner_email: str) -> str:
    order_id = f"ORD-2026-{3000 + uuid.uuid4().int % 7000:04d}"
    register_order(
        MockOrder(
            order_id=order_id,
            owner_email=owner_email,
            status=OrderStatus.delivered,
            items=("企业版年度订阅 x1",),
            total_amount=1299.0,
        )
    )

    async def fake_structured(prompt, schema, **kwargs):
        return NO_RETRIEVAL if schema is RouteDecision else NO_TICKET

    monkeypatch.setattr(graph_module, "complete_structured", fake_structured)
    monkeypatch.setattr(
        graph_module,
        "acomplete",
        ScriptedLLM(
            [
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="c1",
                            name="refund_order",
                            arguments=json.dumps({"order_id": order_id, "reason": "重复下单"}),
                        ),
                    ),
                ),
                *replies,
            ]
        ),
    )
    return order_id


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


def test_approval_flow_approve_executes_refund_and_saves_reply(
    client: TestClient, make_auth, monkeypatch, thread_ids: list[str]
) -> None:
    headers = make_auth()
    email = client.get("/v1/auth/me", headers=headers).json()["email"]
    order_id = patch_models(
        monkeypatch, [LLMResponse(content="退款已受理，款项将原路退回。")], email
    )
    conv_id = create_conversation(client, headers)

    try:
        # 第 1 段：跑到 refund_order 前暂停，推 approval_required（带 thread_id），没有 final
        first = post_stream(
            client,
            headers,
            {"conversation_id": conv_id, "message": f"订单 {order_id} 重复下单了，我要退款"},
        )
        assert [e["type"] for e in first] == ["route", "model_tool_calls", "approval_required"]
        request = first[-1]
        thread_id = request["thread_id"]
        thread_ids.append(thread_id)
        assert thread_id.startswith(f"{conv_id}:")
        assert request["name"] == "refund_order"
        assert json.loads(request["arguments"])["order_id"] == order_id

        # 还没执行：订单没变；库里只有用户那条消息，没有助手回复
        assert _ORDERS[order_id].status == OrderStatus.delivered
        listed = client.get(f"/v1/conversations/{conv_id}/messages", headers=headers).json()
        assert [m["role"] for m in listed["items"]] == ["user"]

        # 第 2 段：带 thread_id + approval 恢复，从暂停处接着跑
        second = post_stream(
            client,
            headers,
            {
                "conversation_id": conv_id,
                "thread_id": thread_id,
                "approval": {"approved": True, "comment": "核实无误"},
            },
        )
        assert [e["type"] for e in second] == [
            "tool_start",
            "tool_result",
            "ticket_decision",
            "final",
        ]
        assert second[1]["ok"] is True
        assert json.loads(second[1]["output"])["data"]["status"] == "refunded"
        assert second[-1]["content"] == "退款已受理，款项将原路退回。"
        assert _ORDERS[order_id].status == OrderStatus.refunded

        # 用户消息没有重复落库，助手回复存进去了
        listed = client.get(f"/v1/conversations/{conv_id}/messages", headers=headers).json()
        assert [(m["role"], m["content"]) for m in listed["items"]] == [
            ("user", f"订单 {order_id} 重复下单了，我要退款"),
            ("assistant", "退款已受理，款项将原路退回。"),
        ]
    finally:
        unregister_order(order_id)


def test_approval_flow_reject_skips_refund_and_saves_reply(
    client: TestClient, make_auth, monkeypatch, thread_ids: list[str]
) -> None:
    headers = make_auth()
    email = client.get("/v1/auth/me", headers=headers).json()["email"]
    order_id = patch_models(monkeypatch, [LLMResponse(content="好的，退款没有办理。")], email)
    conv_id = create_conversation(client, headers)

    try:
        first = post_stream(
            client,
            headers,
            {"conversation_id": conv_id, "message": f"订单 {order_id} 我要退款"},
        )
        thread_id = first[-1]["thread_id"]
        thread_ids.append(thread_id)

        second = post_stream(
            client,
            headers,
            {
                "conversation_id": conv_id,
                "thread_id": thread_id,
                "approval": {"approved": False, "comment": "金额存疑"},
            },
        )
        # 拒绝：不发 tool_start，直接 tool_result(ok=False)
        assert [e["type"] for e in second] == ["tool_result", "ticket_decision", "final"]
        assert second[0]["ok"] is False
        assert "人工审批未通过" in second[0]["output"]
        assert "金额存疑" in second[0]["output"]
        assert second[-1]["content"] == "好的，退款没有办理。"
        assert _ORDERS[order_id].status == OrderStatus.delivered
    finally:
        unregister_order(order_id)


def test_approval_request_validation(
    client: TestClient, make_auth, monkeypatch, thread_ids: list[str]
) -> None:
    headers = make_auth()
    email = client.get("/v1/auth/me", headers=headers).json()["email"]
    order_id = patch_models(monkeypatch, [LLMResponse(content="不会用到")], email)
    conv_id = create_conversation(client, headers)
    try:
        # 带 approval 却没带 thread_id -> 422
        missing_thread = client.post(
            "/v1/agent/chat",
            json={"conversation_id": conv_id, "approval": {"approved": True}},
            headers=headers,
        )
        assert missing_thread.status_code == 422

        # 既没 message 也没 approval -> 422
        empty = client.post(
            "/v1/agent/chat",
            json={"conversation_id": conv_id, "message": "   "},
            headers=headers,
        )
        assert empty.status_code == 422
    finally:
        unregister_order(order_id)


def test_resume_with_foreign_thread_id_is_404(client: TestClient, make_auth) -> None:
    headers = make_auth()
    conv_id = create_conversation(client, headers)
    other_conv = create_conversation(client, headers)

    # thread_id 前缀不是当前会话 -> 404（防止拿别人的 thread_id 恢复别人的图）
    resp = client.post(
        "/v1/agent/chat",
        json={
            "conversation_id": conv_id,
            "thread_id": f"{other_conv}:{'a' * 32}",
            "approval": {"approved": True},
        },
        headers=headers,
    )
    assert resp.status_code == 404
