"""工具层公共底座：工具定义、参数校验、超时、结果裁剪。

Function Calling 的核心原则：
模型只负责「表达意图」（工具名 + JSON 参数），执行权始终在服务器代码里。
每个工具由三部分组成：
- args_model：Pydantic 参数模型，既自动生成 JSON Schema 给模型看，也用来校验模型给的参数
- handler：只接受校验通过后的参数对象
- ToolContext：服务端绑定的身份信息（user_id 等），模型不能伪造
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar
from uuid import UUID

from pydantic import BaseModel, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from packages.agent.validation import format_validation_error
from packages.core.config import get_settings

logger = logging.getLogger(__name__)

ArgsT = TypeVar("ArgsT", bound=BaseModel)


class ToolError(Exception):
    """工具业务错误。消息会原样回传给模型，所以要写成可读、可行动的话。"""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.hint = hint


@dataclass(slots=True)
class ToolContext:
    """服务端注入的调用上下文。

    模型只能传参数（args），不能改这里的用户身份，
    这样就能防止模型自己编一个 user_id 去读别人的数据。
    """

    user_id: UUID
    user_email: str
    session: AsyncSession | None = None
    conversation_id: UUID | None = None


@dataclass(frozen=True, slots=True)
class ToolResult:
    """一次工具执行的结果。无论成功还是失败，都会回传给模型看。"""

    ok: bool
    content: str

    @classmethod
    def success(cls, data: Any) -> ToolResult:
        payload = {"ok": True, "data": data}
        return cls(True, json.dumps(payload, ensure_ascii=False, default=str))

    @classmethod
    def failure(cls, error: str, *, hint: str | None = None) -> ToolResult:
        payload: dict[str, Any] = {"ok": False, "error": error}
        if hint:
            payload["hint"] = hint
        return cls(False, json.dumps(payload, ensure_ascii=False))

    # 有hint可以很好自我纠正

    def clipped(self, max_chars: int) -> ToolResult:
        """结果太长就截断，并把「已经截断」明确告诉模型。"""
        if len(self.content) <= max_chars:
            return self
        marker = f"…（结果过长已截断，原始长度 {len(self.content)} 字符）"
        return ToolResult(ok=self.ok, content=self.content[:max_chars] + marker)


Handler = Callable[[ToolContext, ArgsT], Awaitable[Any]]


class Tool(Generic[ArgsT]):
    """一个可被模型调用的工具。

    name / description / parameters 三样就是模型的「说明书」：
    描述写清楚「什么时候用、什么时候别用、参数是什么意思」，模型才少犯错。

    requires_approval 是「安全标记」：True 表示这个工具会修改数据/资金等，
    执行前必须先暂停图、由人审批（W7 的 interrupt 人工审批）。
    它是服务端策略，不放进发给模型的 tools 清单里——模型只知道自己想调，
    同不同意由人决定。
    """

    def __init__(
        self,
        *,
        name: str,
        description: str,
        args_model: type[ArgsT],
        handler: Handler[ArgsT],
        timeout_s: float | None = None,
        max_result_chars: int | None = None,
        requires_approval: bool = False,
    ) -> None:
        self.name = name
        self.description = description
        self.args_model = args_model
        self.handler = handler
        self.timeout_s = timeout_s
        self.max_result_chars = max_result_chars
        self.requires_approval = requires_approval

    def parameters_schema(self) -> dict[str, Any]:
        """从 Pydantic 模型生成 JSON Schema（字段、类型、枚举、必填、示例都在里面）。"""
        return self.args_model.model_json_schema()

    def to_openai_tool(self) -> dict[str, Any]:
        """转成 OpenAI 兼容接口要求的 tools 条目格式。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema(),
            },
        }

    async def execute(self, ctx: ToolContext, raw_arguments: str | dict[str, Any]) -> ToolResult:
        """执行工具：解析 JSON -> 校验参数 -> 调用 handler -> 裁剪结果。

        任何一步失败都返回 ToolResult(ok=False)，而不是抛异常把整个请求打断——
        错误结果要回传给模型，让模型有机会自己修正参数。
        """
        try:
            data = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
        except json.JSONDecodeError as exc:
            return ToolResult.failure(
                f"参数不是合法的 JSON：{exc.msg}（第 {exc.pos} 个字符附近）",
                hint="请检查引号、括号和逗号，按工具的参数说明重新生成 JSON 参数。",
            )

        if not isinstance(data, dict):
            return ToolResult.failure(
                '参数必须是一个 JSON 对象（形如 {"字段": 值}）',
                hint="请按工具的参数说明重新调用，不要传数组或纯文本。",
            )

        try:
            args = self.args_model.model_validate(data)
        except ValidationError as exc:
            return ToolResult.failure(
                f"参数校验失败：{format_validation_error(exc)}",
                hint="请按参数说明修正字段名/类型/取值范围后重新调用；不确定的值先向用户追问，不要编造。",
            )

        timeout_s = self.timeout_s
        if timeout_s is None:
            timeout_s = get_settings().tool_timeout_s

        try:
            async with asyncio.timeout(timeout_s):
                output = await self.handler(ctx, args)
        except TimeoutError:
            return ToolResult.failure(
                f"工具执行超时（超过 {timeout_s:g} 秒）",
                hint="可以稍后重试，或改用其他工具，必要时调用 escalate_to_human。",
            )
        except ToolError as exc:
            return ToolResult.failure(str(exc), hint=exc.hint)
        except Exception:
            # 内部异常细节只进日志，不直接暴露给模型/用户
            logger.exception("工具 %s 执行异常", self.name)
            return ToolResult.failure(
                f"工具 {self.name} 执行时发生内部错误。",
                hint=(
                    "不要立即重复调用同一个工具；可以如实告知用户暂时失败，"
                    "或调用 escalate_to_human。"
                ),
            )

        max_chars = self.max_result_chars
        if max_chars is None:
            max_chars = get_settings().tool_max_result_chars
        return ToolResult.success(output).clipped(max_chars)
