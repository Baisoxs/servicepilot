"""W5 LLM 非流式调用测试：tool_calls 整理、参数透传、重试、超时（不连真实 API）。"""

import asyncio
from types import SimpleNamespace

import pytest

from packages.core import llm


class FakeHTTPError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"status {status_code}")
        self.status_code = status_code


def fake_response(content: str | None = "", tool_calls=None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=tool_calls),
            )
        ]
    )


def fake_tool_call(call_id: str, name: str, arguments: str):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


async def test_acomplete_normalizes_tool_calls_and_passes_options(monkeypatch) -> None:
    captured: dict = {}

    async def fake_open(messages, *, tools=None, response_format=None, temperature=0.2):
        captured.update(
            messages=messages,
            tools=tools,
            response_format=response_format,
            temperature=temperature,
        )
        return fake_response(
            content=None,
            tool_calls=[fake_tool_call("c1", "check_order", '{"order_id": "ORD-2026-1001"}')],
        )

    monkeypatch.setattr(llm, "_open_completion", fake_open)
    resp = await llm.acomplete(
        [{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "x"}}],
        response_format={"type": "json_object"},
        timeout_s=1,
        max_retries=0,
        semaphore=asyncio.Semaphore(1),
    )

    assert resp.content == ""
    assert resp.tool_calls == (
        llm.ToolCall(id="c1", name="check_order", arguments='{"order_id": "ORD-2026-1001"}'),
    )
    assert captured["tools"] == [{"type": "function", "function": {"name": "x"}}]
    assert captured["response_format"] == {"type": "json_object"}


async def test_acomplete_retries_retryable_errors(monkeypatch) -> None:
    calls: list[int] = []

    async def fake_open(*args, **kwargs):
        calls.append(1)
        if len(calls) < 3:
            raise FakeHTTPError(429)
        return fake_response(content="ok")

    monkeypatch.setattr(llm, "_open_completion", fake_open)
    monkeypatch.setattr(llm, "_backoff_delay", lambda attempt: 0.0)

    resp = await llm.acomplete(
        [{"role": "user", "content": "hi"}],
        timeout_s=1,
        max_retries=2,
        semaphore=asyncio.Semaphore(1),
    )
    assert resp.content == "ok"
    assert len(calls) == 3


async def test_acomplete_does_not_retry_client_error(monkeypatch) -> None:
    calls: list[int] = []

    async def fake_open(*args, **kwargs):
        calls.append(1)
        raise FakeHTTPError(400)

    monkeypatch.setattr(llm, "_open_completion", fake_open)
    with pytest.raises(FakeHTTPError):
        await llm.acomplete(
            [{"role": "user", "content": "hi"}],
            timeout_s=1,
            max_retries=2,
            semaphore=asyncio.Semaphore(1),
        )
    assert len(calls) == 1


async def test_acomplete_timeout(monkeypatch) -> None:
    async def fake_open(*args, **kwargs):
        await asyncio.sleep(1)
        return fake_response(content="late")

    monkeypatch.setattr(llm, "_open_completion", fake_open)
    with pytest.raises(TimeoutError):
        await llm.acomplete(
            [{"role": "user", "content": "hi"}],
            timeout_s=0.05,
            max_retries=0,
            semaphore=asyncio.Semaphore(1),
        )
