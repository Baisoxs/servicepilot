"""W7：Agent 图接 Postgres checkpointer 的测试（需要 Postgres，没起 Docker 时整组 skip）。"""

import uuid
from collections.abc import Iterator

import psycopg
import pytest

import packages.agent.graph as graph_module
from packages.agent.checkpoint import close_checkpointer, get_checkpointer
from packages.agent.graph import get_agent_graph, run_ticket_agent, stream_ticket_agent
from packages.agent.schemas import RouteDecision, TicketDecision
from packages.agent.tools import ToolContext
from packages.core.config import get_settings
from packages.core.llm import LLMResponse

NO_RETRIEVAL = RouteDecision(needs_retrieval=False, reason="直接回答即可")
NO_TICKET = TicketDecision(needs_ticket=False, reason="已经解答清楚")


def make_ctx() -> ToolContext:
    return ToolContext(user_id=uuid.uuid4(), user_email="checkpoint@example.com")


def patch_models(monkeypatch, answer: str) -> None:
    """路由不检索、回答完不建单、模型直接给出一句回答。"""

    async def fake_structured(prompt, schema, **kwargs):
        return NO_RETRIEVAL if schema is RouteDecision else NO_TICKET

    async def fake_complete(messages, **kwargs):
        return LLMResponse(content=answer)

    monkeypatch.setattr(graph_module, "complete_structured", fake_structured)
    monkeypatch.setattr(graph_module, "acomplete", fake_complete)


@pytest.fixture
def thread_ids(db_available) -> Iterator[list[str]]:
    """记录测试用过的 thread_id，结束后把 checkpoint 表里对应的行删掉。"""
    ids: list[str] = []
    yield ids
    if ids:
        url = get_settings().database_url.replace("postgresql+psycopg://", "postgresql://", 1)
        with psycopg.connect(url) as conn, conn.cursor() as cur:
            for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                cur.execute(f"DELETE FROM {table} WHERE thread_id = ANY(%s)", (ids,))
            conn.commit()


def test_graph_without_checkpointer_stays_in_memory() -> None:
    assert get_agent_graph().checkpointer is None


async def test_stream_with_thread_id_persists_state_to_postgres(
    monkeypatch, thread_ids: list[str]
) -> None:
    patch_models(monkeypatch, "您好，有什么可以帮您？")
    thread_id = f"test-thread-{uuid.uuid4().hex}"
    thread_ids.append(thread_id)

    try:
        events = [e async for e in stream_ticket_agent("你好", make_ctx(), thread_id=thread_id)]

        assert events[-1]["type"] == "final"
        assert events[-1]["content"] == "您好，有什么可以帮您？"

        # 用同一个 checkpointer 的图按 thread_id 读回存档
        saver = await get_checkpointer()
        graph = get_agent_graph(saver)
        snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        assert snapshot.values["final_answer"] == "您好，有什么可以帮您？"
        roles = [type(message).__name__ for message in snapshot.values["messages"]]
        assert roles == ["SystemMessage", "HumanMessage", "AIMessage"]

        # 没跑过的 thread_id 是另一个空槽位，互不干扰
        other = await graph.aget_state(
            {"configurable": {"thread_id": f"test-thread-{uuid.uuid4().hex}"}}
        )
        assert other.values == {}
    finally:
        await close_checkpointer()


async def test_run_with_thread_id_persists_state(monkeypatch, thread_ids: list[str]) -> None:
    patch_models(monkeypatch, "订单已发货。")
    thread_id = f"test-thread-{uuid.uuid4().hex}"
    thread_ids.append(thread_id)

    try:
        result = await run_ticket_agent("查订单", make_ctx(), thread_id=thread_id)
        assert result.answer == "订单已发货。"
        assert result.llm_calls == 1

        saver = await get_checkpointer()
        snapshot = await get_agent_graph(saver).aget_state(
            {"configurable": {"thread_id": thread_id}}
        )
        assert snapshot.values["final_answer"] == "订单已发货。"
        assert snapshot.values["steps"] == 1
        assert snapshot.values["stopped_reason"] is None
    finally:
        await close_checkpointer()
