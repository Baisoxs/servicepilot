"""Postgres Checkpointer：把 LangGraph 图的状态快照持久化到 Postgres。

Checkpointer 是 W7 的地基：
- 编译图时传入 checkpointer，运行时给 config={"configurable": {"thread_id": ...}}
- 每走完一步，LangGraph 把 State 快照写进 Postgres 的
  checkpoints / checkpoint_blobs / checkpoint_writes 三张表
  （外加 checkpoint_migrations 记录表结构版本，由 setup() 自动维护）
- 之后用同一个 thread_id 就能从上次的 checkpoint 继续跑（会话恢复、时间旅行），
  也是 interrupt 暂停后能用 Command(resume=...) 接着跑的前提

和 redis.py 同样的坑：psycopg 连接池绑定在创建它的事件循环上
（pytest 每个用例一个 loop），复用过期的池会报 loop 已关闭 / 跨 loop 错误，
所以这里按事件循环缓存，换了 loop 就重建。
"""

from __future__ import annotations

import asyncio
import logging

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from packages.core.config import get_settings

logger = logging.getLogger(__name__)

_pool: AsyncConnectionPool | None = None
_saver: AsyncPostgresSaver | None = None
_saver_loop: asyncio.AbstractEventLoop | None = None

# 连接池上限：每次 checkpoint 读写都会借一个连接，给并发请求留点余量
_POOL_MAX_SIZE = 10
# 建立连接池的最长等待时间（秒）：Postgres 不可用时快速失败，不拖住启动
_CONNECT_TIMEOUT_S = 5.0


def _conninfo() -> str:
    """把 SQLAlchemy 的 URL（postgresql+psycopg://...）转成 psycopg 认识的连接串。"""
    url = get_settings().database_url
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


async def get_checkpointer() -> AsyncPostgresSaver:
    """返回当前事件循环专属的 Postgres Checkpointer（首次调用时建池 + 建表）。

    首次调用会：
    1. 建 psycopg 异步连接池（autocommit=True：setup() 里有 CREATE INDEX CONCURRENTLY，
       不能在事务里跑；row_factory=dict_row：checkpointer 内部按列名取字段）
    2. 调 saver.setup()：幂等地建表 / 升级表结构（已是最新就什么都不做）
    """
    global _pool, _saver, _saver_loop
    loop = asyncio.get_running_loop()
    if _saver is not None and _saver_loop is loop:
        return _saver

    # 旧 loop 已经不用了（通常是测试切换了 loop）：旧连接池没法跨 loop 关闭，直接丢弃
    _pool = None
    _saver = None

    pool = AsyncConnectionPool(
        conninfo=_conninfo(),
        min_size=1,
        max_size=_POOL_MAX_SIZE,
        open=False,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    )
    await pool.open(wait=True, timeout=_CONNECT_TIMEOUT_S)
    saver = AsyncPostgresSaver(pool)
    try:
        await saver.setup()
    except Exception:
        await pool.close()
        raise

    _pool = pool
    _saver = saver
    _saver_loop = loop
    logger.info("Postgres checkpointer 已就绪")
    return saver


async def close_checkpointer() -> None:
    """关闭连接池并清空缓存。应用关闭、测试收尾时调用。"""
    global _pool, _saver, _saver_loop
    pool = _pool
    _pool = None
    _saver = None
    _saver_loop = None
    if pool is not None:
        await pool.close()
