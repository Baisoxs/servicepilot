"""W6 Agent 接口 /v1/agent/chat 的 SSE 行为测试。"""

import asyncio
import json
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

import packages.agent.graph as graph_module
from apps.api.routers import agent as agent_router
from packages.agent.schemas import RouteDecision, TicketDecision
from packages.core.llm import LLMResponse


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


def create_conversation(client: TestClient, headers: dict[str, str], title: str = "agent") -> str:
    resp = client.post("/v1/conversations", json={"title": title}, headers=headers)
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


def test_agent_chat_requires_auth(client: TestClient) -> None:
    resp = client.post(
        "/v1/agent/chat",
        json={
            "conversation_id": "0b6f7c1e-2d3a-4b5c-9d8e-1f2a3b4c5d6e",
            "message": "你好",
        },
    )
    assert resp.status_code == 401


def test_agent_chat_404_for_missing_or_foreign_conversation(client: TestClient, make_auth) -> None:
    owner = make_auth()
    other = make_auth()
    conv_id = create_conversation(client, owner)

    missing = client.post(
        "/v1/agent/chat",
        json={"conversation_id": "0b6f7c1e-2d3a-4b5c-9d8e-1f2a3b4c5d6e", "message": "你好"},
        headers=owner,
    )
    assert missing.status_code == 404

    # 别人的会话和不存在一样，统一 404，不泄露会话是否存在
    foreign = client.post(
        "/v1/agent/chat",
        json={"conversation_id": conv_id, "message": "你好"},
        headers=other,
    )
    assert foreign.status_code == 404


def test_agent_chat_streams_events_and_saves_reply(
    client: TestClient, make_auth, monkeypatch
) -> None:
    captured: list[dict[str, Any]] = []

    async def fake_stream(question, tool_context, *, history=None, **kwargs):
        captured.append(
            {
                "question": question,
                "history": list(history or []),
                "user_email": tool_context.user_email,
                "conversation_id": tool_context.conversation_id,
                "has_session": tool_context.session is not None,
            }
        )
        yield {
            "type": "route",
            "needs_retrieval": False,
            "search_query": "",
            "reason": "直接回答",
        }
        yield {
            "type": "tool_start",
            "step": 1,
            "tool_call_id": "c1",
            "name": "search_docs",
            "arguments": '{"query": "密码重置"}',
        }
        yield {
            "type": "tool_result",
            "step": 1,
            "tool_call_id": "c1",
            "name": "search_docs",
            "ok": True,
            "output": '{"ok": true}',
        }
        yield {
            "type": "final",
            "content": "请在登录页重新申请重置链接。",
            "stopped_reason": None,
            "needs_ticket": False,
            "llm_calls": 2,
        }

    monkeypatch.setattr(agent_router, "stream_ticket_agent", fake_stream)
    headers = make_auth()
    me = client.get("/v1/auth/me", headers=headers).json()
    conv_id = create_conversation(client, headers)

    with client.stream(
        "POST",
        "/v1/agent/chat",
        json={"conversation_id": conv_id, "message": "密码重置链接失效了怎么办"},
        headers=headers,
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = "".join(resp.iter_text())

    assert "data: [DONE]" in body
    events = parse_sse(body)
    assert [e["type"] for e in events] == ["route", "tool_start", "tool_result", "final"]
    assert events[-1]["content"] == "请在登录页重新申请重置链接。"

    assert len(captured) == 1
    assert captured[0]["question"] == "密码重置链接失效了怎么办"
    assert captured[0]["history"] == []
    assert captured[0]["user_email"] == me["email"]
    assert str(captured[0]["conversation_id"]) == conv_id
    assert captured[0]["has_session"] is True

    # 用户消息 + 助手最终回答都落库了
    listed = client.get(f"/v1/conversations/{conv_id}/messages", headers=headers)
    assert listed.status_code == 200
    items = listed.json()["items"]
    assert [(m["role"], m["content"]) for m in items] == [
        ("user", "密码重置链接失效了怎么办"),
        ("assistant", "请在登录页重新申请重置链接。"),
    ]


def test_agent_chat_passes_recent_history_with_limit(
    client: TestClient, make_auth, monkeypatch
) -> None:
    captured: list[list[dict[str, str]]] = []

    async def fake_stream(question, tool_context, *, history=None, **kwargs):
        captured.append(list(history or []))
        yield {
            "type": "final",
            "content": f"回答：{question}",
            "stopped_reason": None,
            "needs_ticket": False,
            "llm_calls": 1,
        }

    monkeypatch.setattr(agent_router, "stream_ticket_agent", fake_stream)
    headers = make_auth()
    conv_id = create_conversation(client, headers)

    for question in ("第一问", "第二问"):
        resp = client.post(
            "/v1/agent/chat",
            json={"conversation_id": conv_id, "message": question},
            headers=headers,
        )
        assert resp.status_code == 200

    assert captured[0] == []
    assert captured[1] == [
        {"role": "user", "content": "第一问"},
        {"role": "assistant", "content": "回答：第一问"},
    ]

    # 把历史上限调成 2：本次只应带上最近 2 条（第二问 + 回答：第二问）
    monkeypatch.setattr(
        agent_router,
        "get_settings",
        lambda: SimpleNamespace(agent_history_limit=2, sse_heartbeat_s=10),
    )
    resp = client.post(
        "/v1/agent/chat",
        json={"conversation_id": conv_id, "message": "第三问"},
        headers=headers,
    )
    assert resp.status_code == 200
    assert captured[2] == [
        {"role": "user", "content": "第二问"},
        {"role": "assistant", "content": "回答：第二问"},
    ]


def test_agent_chat_emits_heartbeat(client: TestClient, make_auth, monkeypatch) -> None:
    async def slow_stream(question, tool_context, *, history=None, **kwargs):
        yield {"type": "route", "needs_retrieval": False, "search_query": "", "reason": "直接回答"}
        await asyncio.sleep(0.1)
        yield {
            "type": "final",
            "content": "慢回答",
            "stopped_reason": None,
            "needs_ticket": False,
            "llm_calls": 1,
        }

    monkeypatch.setattr(agent_router, "stream_ticket_agent", slow_stream)
    monkeypatch.setattr(
        agent_router,
        "get_settings",
        lambda: SimpleNamespace(agent_history_limit=10, sse_heartbeat_s=0.02),
    )
    headers = make_auth()
    conv_id = create_conversation(client, headers)

    with client.stream(
        "POST",
        "/v1/agent/chat",
        json={"conversation_id": conv_id, "message": "hi"},
        headers=headers,
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())

    assert ": ping" in body
    assert '"type": "route"' in body
    assert '"content": "慢回答"' in body
    assert "data: [DONE]" in body


def test_agent_chat_error_event_does_not_save_reply(
    client: TestClient, make_auth, monkeypatch
) -> None:
    async def timeout_stream(question, tool_context, *, history=None, **kwargs):
        yield {"type": "route", "needs_retrieval": False, "search_query": "", "reason": "直接回答"}
        yield {"type": "error", "message": "Agent 运行超时（超过 60 秒），已中止。"}

    monkeypatch.setattr(agent_router, "stream_ticket_agent", timeout_stream)
    headers = make_auth()
    conv_id = create_conversation(client, headers)

    with client.stream(
        "POST",
        "/v1/agent/chat",
        json={"conversation_id": conv_id, "message": "hi"},
        headers=headers,
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())

    events = parse_sse(body)
    assert [e["type"] for e in events] == ["route", "error"]
    assert "超时" in events[-1]["message"]
    assert "data: [DONE]" in body

    # 出错了不落助手回复，只保留用户那条消息
    listed = client.get(f"/v1/conversations/{conv_id}/messages", headers=headers)
    assert [m["role"] for m in listed.json()["items"]] == ["user"]


def test_agent_chat_unexpected_exception_becomes_error_event(
    client: TestClient, make_auth, monkeypatch
) -> None:
    async def broken_stream(question, tool_context, *, history=None, **kwargs):
        yield {"type": "route", "needs_retrieval": False, "search_query": "", "reason": "直接回答"}
        raise RuntimeError("模型炸了")

    monkeypatch.setattr(agent_router, "stream_ticket_agent", broken_stream)
    headers = make_auth()
    conv_id = create_conversation(client, headers)

    with client.stream(
        "POST",
        "/v1/agent/chat",
        json={"conversation_id": conv_id, "message": "hi"},
        headers=headers,
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())

    events = parse_sse(body)
    assert [e["type"] for e in events] == ["route", "error"]
    assert "模型炸了" in events[-1]["message"]
    assert "data: [DONE]" in body

    listed = client.get(f"/v1/conversations/{conv_id}/messages", headers=headers)
    assert [m["role"] for m in listed.json()["items"]] == ["user"]


def test_agent_chat_end_to_end_with_fake_models(
    client: TestClient, make_auth, db_available, monkeypatch
) -> None:
    """不 mock 路由，直接跑真实 LangGraph 图（只把模型调用换成剧本）。"""

    async def fake_structured(prompt, schema, **kwargs):
        if schema is RouteDecision:
            return RouteDecision(needs_retrieval=False, reason="知识库问题直接让模型回答")
        return TicketDecision(needs_ticket=False, reason="已解答清楚")

    async def fake_complete(messages, *, tools=None, **kwargs):
        return LLMResponse(content="密码重置链接 30 分钟内有效，请重新申请。")

    monkeypatch.setattr(graph_module, "complete_structured", fake_structured)
    monkeypatch.setattr(graph_module, "acomplete", fake_complete)
    headers = make_auth()
    conv_id = create_conversation(client, headers)

    with client.stream(
        "POST",
        "/v1/agent/chat",
        json={"conversation_id": conv_id, "message": "密码重置链接失效了怎么办"},
        headers=headers,
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())

    events = parse_sse(body)
    assert [e["type"] for e in events] == ["route", "ticket_decision", "final"]
    assert events[-1]["content"] == "密码重置链接 30 分钟内有效，请重新申请。"
    assert events[-1]["stopped_reason"] is None
    assert "data: [DONE]" in body

    listed = client.get(f"/v1/conversations/{conv_id}/messages", headers=headers)
    assert [(m["role"], m["content"]) for m in listed.json()["items"]] == [
        ("user", "密码重置链接失效了怎么办"),
        ("assistant", "密码重置链接 30 分钟内有效，请重新申请。"),
    ]
