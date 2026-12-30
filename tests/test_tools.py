"""W5 工具层测试：schema、参数校验、超时、结果裁剪、权限、幂等。"""

import asyncio
import json
import uuid
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool

from packages.agent.tools import Tool, ToolContext, ToolError, default_tools
from packages.agent.tools.orders import (
    MockOrder,
    OrderStatus,
    register_order,
    unregister_order,
)
from packages.core.config import get_settings


def make_ctx(
    *,
    email: str = "user@example.com",
    session: Any = None,
    conversation_id: UUID | None = None,
) -> ToolContext:
    return ToolContext(
        user_id=uuid.uuid4(),
        user_email=email,
        session=session,
        conversation_id=conversation_id,
    )


def tools_by_name() -> dict[str, Tool[Any]]:
    return {tool.name: tool for tool in default_tools()}


class EchoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)


def test_default_tool_schemas() -> None:
    tools = tools_by_name()
    assert list(tools) == [
        "search_docs",
        "get_ticket",
        "create_ticket",
        "check_order",
        "escalate_to_human",
        "refund_order",
    ]
    # 只有退款工具需要人工审批，其它只读/低风险工具保持免审批
    assert tools["refund_order"].requires_approval is True
    assert all(not tool.requires_approval for name, tool in tools.items() if name != "refund_order")

    create = tools["create_ticket"].to_openai_tool()["function"]
    assert create["description"]
    params = create["parameters"]
    assert params["additionalProperties"] is False
    assert params["required"] == ["title", "description"]
    assert params["properties"]["title"]["description"]
    assert params["properties"]["title"]["examples"] == ["密码重置链接无法打开"]

    escalate = tools["escalate_to_human"].parameters_schema()
    assert escalate["properties"]["urgency"]["enum"] == ["normal", "urgent"]

    order = tools["check_order"].parameters_schema()
    assert order["properties"]["order_id"]["pattern"] == r"^ORD-\d{4}-\d{4}$"


async def test_missing_invalid_and_extra_arguments_are_reported() -> None:
    create = tools_by_name()["create_ticket"]
    ctx = make_ctx()

    missing = await create.execute(ctx, {"title": "标题"})
    assert not missing.ok
    payload = json.loads(missing.content)
    assert payload["ok"] is False
    assert "description" in payload["error"]
    assert "hint" in payload

    wrong_type = await create.execute(ctx, {"title": 123, "description": "描述内容够长"})
    assert not wrong_type.ok
    assert "title" in json.loads(wrong_type.content)["error"]

    bad_json = await create.execute(ctx, "{not json")
    assert not bad_json.ok
    assert "JSON" in json.loads(bad_json.content)["error"]

    # 模型想偷偷塞一个 user_id 冒充别的用户，会被 extra="forbid" 拒绝
    extra = await create.execute(
        ctx,
        {"title": "标题123", "description": "描述内容够长", "user_id": str(ctx.user_id)},
    )
    assert not extra.ok
    assert "user_id" in json.loads(extra.content)["error"]


async def test_tool_timeout_returns_actionable_error() -> None:
    async def slow(_ctx: ToolContext, args: EchoArgs) -> str:
        await asyncio.sleep(1)
        return args.text

    tool = Tool(
        name="slow",
        description="测试超时",
        args_model=EchoArgs,
        handler=slow,
        timeout_s=0.02,
    )
    result = await tool.execute(make_ctx(), {"text": "hi"})
    assert not result.ok
    payload = json.loads(result.content)
    assert "超时" in payload["error"]
    assert "hint" in payload


async def test_tool_result_is_clipped() -> None:
    async def big(_ctx: ToolContext, _args: EchoArgs) -> str:
        return "x" * 1000

    tool = Tool(
        name="big",
        description="测试裁剪",
        args_model=EchoArgs,
        handler=big,
        max_result_chars=50,
    )
    result = await tool.execute(make_ctx(), {"text": "hi"})
    assert result.ok
    assert "已截断" in result.content
    assert len(result.content) < 120


async def test_tool_error_and_internal_error_are_returned_to_model() -> None:
    async def deny(_ctx: ToolContext, _args: EchoArgs) -> str:
        raise ToolError("无权访问", hint="换一种方式")

    deny_tool = Tool(name="deny", description="拒绝", args_model=EchoArgs, handler=deny)
    denied = await deny_tool.execute(make_ctx(), {"text": "hi"})
    assert not denied.ok
    assert json.loads(denied.content) == {
        "ok": False,
        "error": "无权访问",
        "hint": "换一种方式",
    }

    async def boom(_ctx: ToolContext, _args: EchoArgs) -> str:
        raise RuntimeError("内部机密细节")

    boom_tool = Tool(name="boom", description="异常", args_model=EchoArgs, handler=boom)
    crashed = await boom_tool.execute(make_ctx(), {"text": "hi"})
    assert not crashed.ok
    payload = json.loads(crashed.content)
    assert "内部错误" in payload["error"]
    assert "内部机密细节" not in crashed.content


async def test_search_docs_finds_relevant_faq() -> None:
    tool = tools_by_name()["search_docs"]
    result = await tool.execute(make_ctx(), {"query": "密码重置链接失效"})
    payload = json.loads(result.content)
    assert payload["ok"] is True
    results = payload["data"]["results"]
    assert results[0]["doc_id"] == "KB-001"
    assert results[0]["score"] > 0


async def test_search_docs_no_hit_returns_actionable_message() -> None:
    tool = tools_by_name()["search_docs"]
    result = await tool.execute(make_ctx(), {"query": "量子纠缠"})
    payload = json.loads(result.content)
    assert payload["data"]["results"] == []
    assert "escalate_to_human" in payload["data"]["message"]


async def test_search_docs_top_k_is_validated() -> None:
    tool = tools_by_name()["search_docs"]
    result = await tool.execute(make_ctx(), {"query": "密码", "top_k": 99})
    assert not result.ok
    assert "top_k" in json.loads(result.content)["error"]


async def test_check_order_success_permission_and_format() -> None:
    order_id = f"ORD-2026-{3000 + uuid.uuid4().int % 7000:04d}"
    register_order(
        MockOrder(
            order_id=order_id,
            owner_email="owner@example.com",
            status=OrderStatus.paid,
            items=("A", "B", "C", "D", "E", "F"),
            total_amount=10.5,
        )
    )
    tool = tools_by_name()["check_order"]
    try:
        ok = await tool.execute(make_ctx(email="owner@example.com"), {"order_id": order_id})
        payload = json.loads(ok.content)
        assert payload["ok"] is True
        assert payload["data"]["items_truncated"] is True
        assert len(payload["data"]["items"]) == 5

        denied = await tool.execute(make_ctx(email="other@example.com"), {"order_id": order_id})
        denied_payload = json.loads(denied.content)
        assert denied_payload["ok"] is False
        assert "不属于当前用户" in denied_payload["error"]
        assert "hint" in denied_payload

        bad_format = await tool.execute(make_ctx(), {"order_id": "12345"})
        assert not bad_format.ok
        assert "order_id" in json.loads(bad_format.content)["error"]
    finally:
        unregister_order(order_id)


async def test_ticket_and_escalate_tools_scope_and_idempotency(
    client, make_auth, db_available
) -> None:
    headers = make_auth()
    me = client.get("/v1/auth/me", headers=headers)
    assert me.status_code == 200
    user = me.json()
    tools = tools_by_name()

    # 用独立引擎 + NullPool，避免全局连接池绑定到别的测试事件循环
    engine = create_async_engine(get_settings().database_url, poolclass=NullPool)
    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            ctx = ToolContext(
                user_id=UUID(user["id"]),
                user_email=user["email"],
                session=session,
            )

            create = tools["create_ticket"]
            first = await create.execute(
                ctx, {"title": "登录问题", "description": "密码重置链接打不开"}
            )
            p1 = json.loads(first.content)
            assert p1["ok"] is True
            assert p1["data"]["deduplicated"] is False
            ticket_id = p1["data"]["ticket_id"]

            second = await create.execute(
                ctx, {"title": "登录问题", "description": "密码重置链接打不开"}
            )
            p2 = json.loads(second.content)
            assert p2["ok"] is True
            assert p2["data"]["deduplicated"] is True
            assert p2["data"]["ticket_id"] == ticket_id

            got = await tools["get_ticket"].execute(ctx, {"ticket_id": ticket_id})
            pg = json.loads(got.content)
            assert pg["ok"] is True
            assert pg["data"]["title"] == "登录问题"

            other = ToolContext(
                user_id=uuid.uuid4(),
                user_email="other@example.com",
                session=session,
            )
            denied = await tools["get_ticket"].execute(other, {"ticket_id": ticket_id})
            pd = json.loads(denied.content)
            assert pd["ok"] is False
            assert "不属于当前用户" in pd["error"]

            esc = tools["escalate_to_human"]
            esc_args = {"reason": "用户要求人工处理账号问题", "urgency": "urgent"}
            e1 = json.loads((await esc.execute(ctx, esc_args)).content)
            e2 = json.loads((await esc.execute(ctx, esc_args)).content)
            assert e1["ok"] is True and e2["ok"] is True
            assert e1["data"]["deduplicated"] is False
            assert e2["data"]["deduplicated"] is True
            assert e1["data"]["handoff_id"] == e2["data"]["handoff_id"]
            assert e1["data"]["urgency"] == "urgent"

            handoff = await tools["get_ticket"].execute(
                ctx, {"ticket_id": e1["data"]["handoff_id"]}
            )
            assert json.loads(handoff.content)["ok"] is True

            bad_urgency = await esc.execute(
                ctx,
                {"reason": "用户要求人工处理账号问题", "urgency": "asap"},
            )
            assert not bad_urgency.ok
            assert "urgency" in json.loads(bad_urgency.content)["error"]
    finally:
        await engine.dispose()
