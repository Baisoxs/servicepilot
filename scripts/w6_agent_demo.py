"""W6 终端演示入口：运行 LangGraph 版单 Agent 工单处理图，并打印每一步事件。

用法（在 servicepilot 根目录）：
    make agent-w6
    .venv\\Scripts\\python.exe scripts\\w6_agent_demo.py
    .venv\\Scripts\\python.exe scripts\\w6_agent_demo.py "帮我查订单 ORD-2026-1001"
    .venv\\Scripts\\python.exe scripts\\w6_agent_demo.py --email a@example.com "你好"

说明：
- 需要 .env 里配置好 LLM_API_KEY；每次提问会调用多次模型（路由判断、工具循环、建单判断）
- search_docs / check_order 不依赖数据库；demo@example.com 自带两笔示例订单
- 工单/转人工工具需要 Postgres 里有该邮箱的注册用户；
  数据库没起或邮箱未注册时，这些工具会把可读错误回传给模型，脚本不会崩溃
"""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from uuid import uuid4

import psycopg
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from packages.agent.graph import stream_ticket_agent
from packages.agent.tools import ToolContext
from packages.core.config import get_settings
from packages.db.models import User
from packages.db.session import SessionLocal


def _db_reachable() -> bool:
    """先用 2 秒超时探一下数据库，避免没起 Docker 时脚本卡住等连接。"""
    dsn = get_settings().database_url.replace("postgresql+psycopg://", "postgresql://")
    try:
        with psycopg.connect(dsn, connect_timeout=2):
            return True
    except Exception:
        return False


async def _load_user(email: str) -> tuple[AsyncSession | None, User | None]:
    """按邮箱找注册用户，顺便拿到数据库会话；连不上数据库就返回 (None, None)。"""
    if not _db_reachable():
        return None, None
    session = SessionLocal()
    try:
        async with asyncio.timeout(5):
            user = await session.scalar(select(User).where(User.email == email))
    except Exception:
        await session.close()
        return None, None
    if user is None:
        await session.close()
        return None, None
    return session, user


def _short(text: str, limit: int = 240) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _print_event(event: dict) -> None:
    """把一个 Agent 事件打印成一行可读的步骤说明。"""
    kind = event.get("type")
    if kind == "route":
        if event.get("needs_retrieval"):
            query = event.get("search_query", "")
            print(f"  🧭 路由：需要检索知识库（检索词：{query}）—— {event.get('reason', '')}")
        else:
            print(f"  🧭 路由：不需要检索知识库—— {event.get('reason', '')}")
    elif kind == "model_tool_calls":
        names = "、".join(str(call.get("name", "")) for call in event.get("calls", []))
        print(f"  🤔 第 {event.get('step')} 轮：模型决定调用工具 {names}")
    elif kind == "tool_start":
        print(f"  🔧 调用工具 {event.get('name')} 参数={event.get('arguments', '')}")
    elif kind == "tool_result":
        ok = bool(event.get("ok"))
        status = "成功" if ok else "失败"
        mark = "✅" if ok else "❌"
        output = _short(str(event.get("output", "")))
        print(f"  {mark} 工具 {event.get('name')} {status}：{output}")
    elif kind == "ticket_decision":
        if event.get("needs_ticket"):
            title = event.get("title", "")
            print(f"  🎫 建单判断：需要建单「{title}」—— {event.get('reason', '')}")
        else:
            print(f"  🎫 建单判断：不需要建单—— {event.get('reason', '')}")
    elif kind == "error":
        print(f"  ⚠️ 出错：{event.get('message', '')}")
    elif kind == "final":
        if event.get("stopped_reason"):
            reason = event.get("stopped_reason")
            calls = event.get("llm_calls", 0)
            print(f"  （停止原因：{reason}，共调用模型 {calls} 次）")
        print(f"助手> {event.get('content', '')}")


async def main(questions: Sequence[str], email: str, max_steps: int | None) -> None:
    session, user = await _load_user(email)
    if session is None:
        print(
            f"提示：数据库连不上或邮箱 {email} 未注册，"
            "工单/转人工工具会提示数据库不可用；搜索和订单查询仍可正常使用。"
        )

    ctx = ToolContext(
        user_id=user.id if user is not None else uuid4(),
        user_email=email,
        session=session,
    )
    history: list[dict[str, str]] = []

    async def ask(question: str) -> None:
        answer = ""
        got_final = False
        async for event in stream_ticket_agent(
            question,
            ctx,
            history=history,
            max_steps=max_steps,
        ):
            _print_event(event)
            if event.get("type") == "final":
                got_final = True
                answer = str(event.get("content") or "")
        if got_final:
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": answer})

    try:
        if questions:
            question = " ".join(questions).strip()
            print(f"你> {question}")
            await ask(question)
            return

        print("ServicePilot W6 Agent 演示（LangGraph 版；输入 exit / quit / 退出 结束）")
        while True:
            try:
                question = input("\n你> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if question.lower() in {"exit", "quit", "退出"}:
                break
            if not question:
                continue
            await ask(question)
    finally:
        if session is not None:
            await session.close()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="ServicePilot W6 LangGraph Agent 终端演示")
    parser.add_argument("question", nargs="*", help="要问的问题；不填则进入交互模式")
    parser.add_argument("--email", default="demo@example.com", help="当前用户邮箱")
    parser.add_argument("--max-steps", type=int, default=None, help="覆盖 agent_max_steps")
    args = parser.parse_args()

    # Windows 下 psycopg 异步驱动不能使用默认的 ProactorEventLoop
    asyncio.run(
        main(args.question, args.email, args.max_steps),
        loop_factory=asyncio.SelectorEventLoop,
    )
