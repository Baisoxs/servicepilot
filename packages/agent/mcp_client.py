"""W7 MCP client：把任意 MCP server 的工具包装成本项目的 Tool，接进 Agent 的 ToolRegistry。

MCP 的角色分工：
- MCP server：把能力（工具/资源/提示词）按标准协议暴露出来，谁都能接
- MCP client：连上 server，问它「有哪些工具」（tools/list），需要时「执行某个工具」（tools/call）
- 本项目的 Agent：只认 packages.agent.tools.Tool 接口，不关心工具在本地还是远端

所以这里的核心是一个适配器 McpTool(Tool)：
- parameters_schema()  直接返回远端工具自带的 JSON Schema（inputSchema），不重新定义参数模型
- execute()            走 Tool.execute 的统一流程（JSON 解析/超时/裁剪/错误不抛异常），
                       参数校验交给远端 server（它才是参数的权威），结果转成 ToolResult

连接管理（为什么要长连接）：
- stdio 传输要先拉起子进程再握手，在 Windows 上实测一次要 4~5 秒，远超工具 5 秒超时，
  所以不能「每次调用连一次」；这里按 server 缓存长连接，只连一次反复用
- stdio 会话内部是 anyio 任务组，「进入/退出」必须在同一个任务里完成。
  所以每个连接有一个后台任务专门负责进入和退出上下文，其他任务只借用里面的 session 发请求
- 连接缓存和 redis.py / checkpoint.py 一样按事件循环隔离（测试每个用例一个新 loop）
- 连接断了（子进程崩了 / 对端关闭）下一次调用会自动重连

工具命名：`{server名}__{远端工具名}`，例如 service_tools__get_order_status。
加前缀是为了避免远端工具和本地工具（search_docs 等）重名，ToolRegistry 会拒绝重名。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import sys
from collections.abc import AsyncIterator, Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult
from pydantic import BaseModel, ConfigDict

from packages.agent.tools.base import Tool, ToolContext, ToolError
from packages.core.config import get_settings

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_EMPTY_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}


@dataclass(frozen=True, slots=True)
class MCPServerSpec:
    """怎么连上一个 MCP server。

    stdio 要：command + args（可选 env、cwd）
    streamable-http 要：url
    """

    name: str
    transport: Literal["stdio", "streamable-http"] = "stdio"
    command: str | None = None
    args: tuple[str, ...] = ()
    env: Mapping[str, str] | None = None
    cwd: str | None = None
    url: str | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("MCPServerSpec.name 不能为空")
        if self.transport == "stdio" and not self.command:
            raise ValueError("stdio 传输必须提供 command")
        if self.transport == "streamable-http" and not self.url:
            raise ValueError("streamable-http 传输必须提供 url")

    def cache_key(self) -> str:
        """同一种连接方式（同命令/同地址）只开一条连接。"""
        env = tuple(sorted((self.env or {}).items()))
        return "|".join(
            [
                self.name,
                self.transport,
                self.command or "",
                ",".join(self.args),
                repr(env),
                self.cwd or "",
                self.url or "",
            ]
        )


def service_tools_spec() -> MCPServerSpec:
    """自建的 service_tools server：用当前虚拟环境的 Python 作子进程，stdio 传输。"""
    return MCPServerSpec(
        name="service_tools",
        command=sys.executable,
        args=("-m", "mcp_servers.service_tools.server"),
        cwd=str(PROJECT_ROOT),
    )


def fetch_spec() -> MCPServerSpec:
    """外部 MCP server：mcp-server-fetch（用 uvx 启动；首次运行会先下载包）。"""
    return MCPServerSpec(name="fetch", command="uvx", args=("mcp-server-fetch",))


@asynccontextmanager
async def open_mcp_session(spec: MCPServerSpec) -> AsyncIterator[ClientSession]:
    """低层：建立一个 MCP 会话（连接 -> initialize 握手 -> 交出 session -> 退出时关闭）。

    initialize 是协议握手：双方交换名字、版本，并协商支持哪些能力（tools/resources/prompts）。
    注意：这个上下文必须由同一个任务进入和退出，一般用下面的 McpConnection 来持有它。
    """
    if spec.transport == "stdio":
        env = {**os.environ, **(spec.env or {})}
        params = StdioServerParameters(
            command=spec.command or "",
            args=list(spec.args),
            env=env,
            cwd=spec.cwd,
        )
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            yield session
        return

    async with streamable_http_client(spec.url or "") as streams:
        read, write = streams[0], streams[1]
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


class McpConnection:
    """一条持久的 MCP 连接。

    后台任务 `_run` 负责进入 open_mcp_session 并一直等退出信号；
    连接就绪后其他任务通过 `call_tool` / `list_tools` 借用同一个 session 发请求。
    """

    def __init__(self, spec: MCPServerSpec) -> None:
        self.spec = spec
        self._session: ClientSession | None = None
        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._error: BaseException | None = None

    @property
    def is_alive(self) -> bool:
        return self._task is not None and not self._task.done() and self._session is not None

    async def _run(self) -> None:
        try:
            async with open_mcp_session(self.spec) as session:
                self._session = session
                self._ready.set()
                await self._stop.wait()
        except BaseException as exc:  # 连接失败/退出时抛出的异常都记下来交给 start()
            self._error = exc
        finally:
            self._session = None
            self._ready.set()

    async def start(self, *, timeout_s: float) -> None:
        """启动后台任务并等连接就绪；超时或失败抛异常。"""
        self._task = asyncio.get_running_loop().create_task(self._run())
        try:
            async with asyncio.timeout(timeout_s):
                await self._ready.wait()
        except BaseException:
            await self.close()
            raise
        if self._error is not None or self._session is None:
            await self.close()
            raise ConnectionError(f"连接 MCP server {self.spec.name} 失败：{self._error!r}")

    async def close(self) -> None:
        self._stop.set()
        task = self._task
        if task is not None and not task.done():
            with contextlib.suppress(BaseException):
                await task

    async def list_tools(self):
        return await self._with_session(lambda session: session.list_tools())

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
        return await self._with_session(lambda session: session.call_tool(name, arguments))

    async def _with_session(self, operation):
        session = self._session
        if session is None or not self.is_alive:
            raise ConnectionError(f"MCP server {self.spec.name} 未连接")
        try:
            return await operation(session)
        except Exception:
            # 协议层错误（连接断开、对端崩溃等）：这条连接不可信了，关掉让下次重连
            await self.close()
            raise


_connections: dict[str, McpConnection] = {}
_connections_loop: asyncio.AbstractEventLoop | None = None


def _default_connect_timeout_s() -> float:
    return max(15.0, get_settings().tool_timeout_s)


async def _get_connection(
    spec: MCPServerSpec, *, connect_timeout_s: float | None = None
) -> McpConnection:
    global _connections, _connections_loop
    loop = asyncio.get_running_loop()
    if _connections_loop is not loop:
        # 事件循环换了（测试每个用例一个新 loop）：旧连接没法跨 loop 用，直接丢弃
        _connections = {}
        _connections_loop = loop

    key = spec.cache_key()
    conn = _connections.get(key)
    if conn is not None and conn.is_alive:
        return conn

    conn = McpConnection(spec)
    timeout = connect_timeout_s if connect_timeout_s is not None else _default_connect_timeout_s()
    await conn.start(timeout_s=timeout)
    _connections[key] = conn
    return conn


async def close_mcp_connections() -> None:
    """关闭所有已缓存的 MCP 连接（应用关闭 / 脚本结束时调用）。"""
    global _connections, _connections_loop
    conns = list(_connections.values())
    _connections = {}
    _connections_loop = None
    for conn in conns:
        await conn.close()


def _result_text(result: CallToolResult) -> str:
    """把 MCP 工具结果里的文本内容拼起来（没文本就退回 JSON 化的结构化结果）。"""
    parts: list[str] = []
    for item in result.content or ():
        text = getattr(item, "text", None)
        if isinstance(text, str):
            parts.append(text)
    joined = "\n".join(parts).strip()
    if joined:
        return joined
    if result.structured_content is not None:
        return json.dumps(result.structured_content, ensure_ascii=False, default=str)
    return ""


def _result_payload(result: CallToolResult) -> Any:
    """成功的工具结果：文本是 JSON 就解析成对象，否则原样放进 {"text": ...}。"""
    text = _result_text(result)
    if not text:
        return {}
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {"text": text}


class _McpArguments(BaseModel):
    """MCP 工具的本地参数占位模型。

    参数真正的 Schema 来自远端 server（见 McpTool.parameters_schema），
    本地不重复定义字段，只要求「是个 JSON 对象」；取值范围、必填项由远端校验，
    不合法时远端返回 isError，这里再翻译成 ToolResult.failure 回传给模型。
    """

    model_config = ConfigDict(extra="allow")


class McpTool(Tool[_McpArguments]):
    """把 MCP server 上的一个远端工具，包装成 Agent 能直接用的 Tool。"""

    def __init__(
        self,
        *,
        spec: MCPServerSpec,
        name: str,
        remote_name: str,
        description: str,
        input_schema: dict[str, Any],
        timeout_s: float | None = None,
    ) -> None:
        super().__init__(
            name=name,
            description=description,
            args_model=_McpArguments,
            handler=self._call_remote,
            timeout_s=timeout_s,
        )
        self.spec = spec
        self.remote_name = remote_name
        self.input_schema = input_schema

    def parameters_schema(self) -> dict[str, Any]:
        """给模型看的参数说明：原样使用远端工具的 inputSchema。"""
        return self.input_schema

    async def _call_remote(self, ctx: ToolContext, args: _McpArguments) -> Any:
        arguments = args.model_dump(exclude_none=True)
        conn = await _get_connection(self.spec)
        result = await conn.call_tool(self.remote_name, arguments)
        if result.is_error:
            detail = _result_text(result) or "远端没有返回错误详情"
            raise ToolError(
                f"MCP 工具 {self.remote_name} 执行失败：{detail}",
                hint="根据错误信息修正参数后重试；无法解决时如实告知用户该工具暂时不可用。",
            )
        return _result_payload(result)


async def discover_mcp_tools(
    spec: MCPServerSpec,
    *,
    connect_timeout_s: float | None = None,
    call_timeout_s: float | None = None,
) -> list[Tool[Any]]:
    """连上 MCP server（并缓存连接），用 tools/list 拿到工具清单，包装成 McpTool 列表。"""
    conn = await _get_connection(spec, connect_timeout_s=connect_timeout_s)
    listed = await conn.list_tools()

    tools: list[Tool[Any]] = []
    for remote in listed.tools:
        description = (remote.description or remote.title or remote.name).strip()
        tools.append(
            McpTool(
                spec=spec,
                name=f"{spec.name}__{remote.name}",
                remote_name=remote.name,
                description=description,
                input_schema=dict(remote.input_schema or _EMPTY_SCHEMA),
                timeout_s=call_timeout_s,
            )
        )
    return tools


async def load_mcp_tools(
    specs: Iterable[MCPServerSpec],
    *,
    connect_timeout_s: float | None = None,
    call_timeout_s: float | None = None,
) -> list[Tool[Any]]:
    """依次连接多个 MCP server 收集工具。

    单个 server 连不上只记日志、跳过它，不影响其他 server 和本地工具——
    外部服务挂了不应该让整个 Agent 不可用。
    """
    tools: list[Tool[Any]] = []
    for spec in specs:
        try:
            tools.extend(
                await discover_mcp_tools(
                    spec,
                    connect_timeout_s=connect_timeout_s,
                    call_timeout_s=call_timeout_s,
                )
            )
        except Exception:
            logger.warning("MCP server %s 连接失败，跳过它的工具", spec.name, exc_info=True)
    return tools
