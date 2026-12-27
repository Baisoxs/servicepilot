"""结构化输出：让模型按 Pydantic 模型返回 JSON，失败时自动修复重试。

流程：
1. 把 Pydantic 模型的 JSON Schema 写进提示词（可选：同时用供应商的 json_schema 约束）
2. 模型返回文本
3. 提取 JSON -> Pydantic 校验
4. 失败时把「哪里不对」作为新消息回传给模型，让它修正后再试
"""

import json
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ValidationError

from packages.agent.validation import format_validation_error
from packages.core.config import get_settings
from packages.core.llm import LLMResponse, acomplete

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
CompleteFn = Callable[..., Awaitable[LLMResponse]]

_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)

_DEFAULT_SYSTEM = (
    "你是严格的结构化信息抽取器。只输出一个符合给定 JSON Schema 的 JSON 对象，"
    "不要输出 Markdown 代码块、解释或任何多余文字。"
)


class StructuredOutputError(RuntimeError):
    """重试次数用完仍然拿不到合法的结构化结果。"""

    def __init__(self, message: str, *, last_output: str = "", attempts: int = 0) -> None:
        super().__init__(message)
        self.last_output = last_output
        self.attempts = attempts


def json_schema_response_format(schema: type[BaseModel]) -> dict[str, Any]:
    """OpenAI 兼容接口的 json_schema 严格输出格式（支持它的供应商用）。"""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema.__name__,
            "schema": schema.model_json_schema(),
            "strict": True,
        },
    }


def extract_json_text(text: str) -> str:
    """从模型输出里抠出 JSON 字符串。

    兼容两种常见情况：包在 ```json 代码块里、或者 JSON 前后带了说明文字。
    """
    stripped = text.strip()
    match = _FENCE_RE.match(stripped)
    if match:
        stripped = match.group(1).strip()

    try:
        json.loads(stripped)
        return stripped
    except json.JSONDecodeError:
        pass

    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = stripped.find(open_ch)
        end = stripped.rfind(close_ch)
        if start != -1 and end > start:
            candidate = stripped[start : end + 1]
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                continue
    raise ValueError("模型输出中没有找到合法的 JSON")


def parse_structured(text: str, schema: type[T]) -> T:
    """提取 JSON 并用 Pydantic 校验。

    失败抛 ValueError；Pydantic 的 ValidationError 也是 ValueError 的子类。
    """
    raw = extract_json_text(text)
    return schema.model_validate_json(raw)


def _response_format(schema: type[BaseModel]) -> dict[str, Any]:
    if get_settings().structured_use_json_schema:
        return json_schema_response_format(schema)
    # json_object 是兼容性最好的模式：提示词里已经给出 JSON Schema，由 Pydantic 把关
    return {"type": "json_object"}


async def complete_structured(
    prompt: str,
    schema: type[T],
    *,
    system: str | None = None,
    max_attempts: int | None = None,
    temperature: float = 0.0,
    llm_complete: CompleteFn | None = None,
) -> T:
    """让模型返回符合 schema 的对象；解析/校验失败时把错误告诉模型并重试。"""
    settings = get_settings()
    attempts = max_attempts if max_attempts is not None else settings.structured_max_attempts
    attempts = max(1, attempts)
    complete = llm_complete or acomplete
    schema_text = json.dumps(schema.model_json_schema(), ensure_ascii=False, indent=2)

    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": system or _DEFAULT_SYSTEM},
        {
            "role": "user",
            "content": (
                f"{prompt}\n\n输出必须符合下面的 JSON Schema：\n{schema_text}\n\n只返回 JSON。"
            ),
        },
    ]
    response_format = _response_format(schema)
    last_output = ""
    last_error = ""

    for attempt in range(1, attempts + 1):
        reply = await complete(
            messages=messages,
            response_format=response_format,
            temperature=temperature,
        )
        last_output = reply.content or ""
        try:
            return parse_structured(last_output, schema)
        except ValueError as exc:
            last_error = (
                format_validation_error(exc) if isinstance(exc, ValidationError) else str(exc)
            )
            logger.warning("结构化输出第 %d/%d 次校验失败：%s", attempt, attempts, last_error)
            if attempt >= attempts:
                break
            # 把上一条不合法输出和具体错误一起喂回去，让模型「照着错题改」
            messages.append({"role": "assistant", "content": last_output or "(空回复)"})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"上一次输出无法通过校验：{last_error}\n"
                        "请修正后重新输出：只返回一个合法 JSON，字段、类型和取值范围"
                        "必须严格符合上面的 JSON Schema，不要包含解释或代码块标记。"
                    ),
                }
            )

    raise StructuredOutputError(
        f"结构化输出解析失败（已尝试 {attempts} 次）：{last_error}",
        last_output=last_output,
        attempts=attempts,
    )
