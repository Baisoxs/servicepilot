"""W5 终端演示入口：直接和「带 5 个工具」的 Agent 对话。

用法（在 servicepilot 根目录）：
    make agent
    .venv\\Scripts\\python.exe scripts\\w5_agent_demo.py
    .venv\\Scripts\\python.exe scripts\\w5_agent_demo.py "帮我查订单 ORD-2026-1001"
    .venv\\Scripts\\python.exe scripts\\w5_agent_demo.py --email demo@example.com "查一下我的订单"

说明：
- 需要 .env 里配置好 LLM_API_KEY
- search_docs / check_order 不依赖数据库；demo@example.com 自带两笔示例订单
- get_ticket / create_ticket / escalate_to_human 需要 Postgres 里有该邮箱的注册用户；
  数据库没起或邮箱没注册时，这三个工具会把可读错误回传给模型，脚本不会崩溃
"""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from uuid import uuid4

import psycopg
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from packages.agent.loop import AgentResult, run_agent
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


def _print_result(result: AgentResult) -> None:
    for record in result.tool_calls:
        args_preview = record.arguments[:160] + ("…" if len(record.arguments) > 160 else "")
        status = "成功" if record.ok else "失败"
        print(f"  [工具] {record.name} 参数={args_preview} -> {status}")
        output_preview = record.output[:200] + ("…" if len(record.output) > 200 else "")
        print(f"         结果={output_preview}")
    if result.stopped_reason == "max_steps":
        print("  （达到最大步数，提前停止）")
    print(f"助手> {result.answer}")


async def main(questions: Sequence[str], email: str) -> None:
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
        result = await run_agent(question, ctx, history=history)
        _print_result(result)
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": result.answer})

    try:
        if questions:
            question = " ".join(questions).strip()
            print(f"你> {question}")
            await ask(question)
            return

        print("ServicePilot W5 Agent 演示（输入 exit / quit / 退出 结束）")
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

    parser = argparse.ArgumentParser(description="ServicePilot W5 Agent 终端演示")
    parser.add_argument("question", nargs="*", help="要问的问题；不填则进入交互模式")
    parser.add_argument("--email", default="demo@example.com", help="当前用户邮箱")
    args = parser.parse_args()

    # Windows 下 psycopg 异步驱动不能使用默认的 ProactorEventLoop
    asyncio.run(
        main(args.question, args.email),
        loop_factory=asyncio.SelectorEventLoop,
    )
