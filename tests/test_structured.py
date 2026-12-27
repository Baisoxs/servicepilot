"""W5 结构化输出测试：JSON 提取、Pydantic 校验、失败回传错误并重试。"""

import json

import pytest
from pydantic import BaseModel, ConfigDict, Field

from packages.agent.schemas import TriageResult
from packages.agent.structured import (
    StructuredOutputError,
    complete_structured,
    extract_json_text,
    json_schema_response_format,
    parse_structured,
)
from packages.core.llm import LLMResponse


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    count: int = Field(ge=1)


def test_extract_json_handles_fence_and_prose() -> None:
    expected = {"name": "abc", "count": 2}
    fenced = '```json\n{"name": "abc", "count": 2}\n```'
    prose = '好的，结果是：\n{"name": "abc", "count": 2}\n希望有帮助'
    assert json.loads(extract_json_text(fenced)) == expected
    assert json.loads(extract_json_text(prose)) == expected


def test_extract_json_raises_on_garbage() -> None:
    with pytest.raises(ValueError, match="JSON"):
        extract_json_text("完全没有 JSON")


def test_parse_structured_validates() -> None:
    result = parse_structured('{"name": "abc", "count": 2}', Item)
    assert result.name == "abc"
    # count 必须 >= 1，Pydantic 校验会拦下来
    with pytest.raises(ValueError):
        parse_structured('{"name": "abc", "count": 0}', Item)


def test_parse_triage_example() -> None:
    text = (
        '{"category": "account", "priority": "high", '
        '"needs_human": true, "summary": "用户无法登录账号"}'
    )
    result = parse_structured(text, TriageResult)
    assert result.category == "account"
    assert result.priority == "high"
    assert result.needs_human is True


def test_json_schema_response_format() -> None:
    fmt = json_schema_response_format(Item)
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["name"] == "Item"
    assert fmt["json_schema"]["strict"] is True
    assert fmt["json_schema"]["schema"]["required"] == ["name", "count"]


async def test_structured_retries_with_error_feedback() -> None:
    calls: list[dict] = []
    outputs = [
        LLMResponse(content='```json\n{"name": "abc"}\n```'),  # 缺 count
        LLMResponse(content='{"name": "abc", "count": 2}'),
    ]

    async def fake_complete(messages, *, response_format=None, temperature=0.0):
        calls.append(
            {
                "messages": [dict(message) for message in messages],
                "response_format": response_format,
            }
        )
        return outputs[len(calls) - 1]

    result = await complete_structured(
        "抽一个物品",
        Item,
        max_attempts=3,
        llm_complete=fake_complete,
    )
    assert result == Item(name="abc", count=2)
    assert len(calls) == 2
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in calls[0]["messages"][1]["content"]

    repair_messages = calls[1]["messages"]
    assert repair_messages[-2]["role"] == "assistant"
    assert repair_messages[-2]["content"] == '```json\n{"name": "abc"}\n```'
    assert repair_messages[-1]["role"] == "user"
    assert "无法通过校验" in repair_messages[-1]["content"]
    assert "count" in repair_messages[-1]["content"]


async def test_structured_exhausts_attempts() -> None:
    calls = 0

    async def fake_complete(messages, **kwargs):
        nonlocal calls
        calls += 1
        return LLMResponse(content="不是 JSON")

    with pytest.raises(StructuredOutputError) as exc_info:
        await complete_structured("x", Item, max_attempts=2, llm_complete=fake_complete)

    assert calls == 2
    assert exc_info.value.attempts == 2
    assert exc_info.value.last_output == "不是 JSON"
    assert "已尝试 2 次" in str(exc_info.value)
