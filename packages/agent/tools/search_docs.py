"""search_docs 工具：检索本地迷你知识库。

W5 阶段先用内置的几条 FAQ 做关键词/二元组检索（不依赖外部服务）；
到 v0.2 接入 pgvector RAG 时，只需要替换检索实现，工具名和参数保持不变。
"""

import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from packages.agent.tools.base import Tool, ToolContext


class SearchDocsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=200,
        description="要检索的关键词或问题，尽量带上具体名词、功能名或错误现象",
        examples=["密码重置链接失效"],
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="最多返回几条结果（1-5），默认 3；不需要查很多文档时保持默认即可",
        examples=[3],
    )


@dataclass(frozen=True)
class _Doc:
    doc_id: str
    title: str
    content: str


_KNOWLEDGE_BASE: tuple[_Doc, ...] = (
    _Doc(
        "KB-001",
        "密码重置链接失效怎么办",
        "密码重置链接有效期为 30 分钟，且只能使用一次。如果提示失效，请在登录页重新点击"
        "「忘记密码」获取新链接；若仍未收到邮件，请检查垃圾邮件箱，并确认邮箱是否为企业邮箱。"
        "连续申请 5 次后需等待 10 分钟再试。",
    ),
    _Doc(
        "KB-002",
        "订单发货与物流查询",
        "普通订单在付款后 48 小时内发货，发货后可在「我的订单」查看物流单号。"
        "如果超过 72 小时物流信息没有更新，可联系客服核查或补发。",
    ),
    _Doc(
        "KB-003",
        "退款政策与到账时间",
        "未发货订单可在付款后 2 小时内申请全额退款；已发货订单需在签收后 7 天内申请退货退款。"
        "退款审核通过后 3-5 个工作日原路退回，节假日顺延。",
    ),
    _Doc(
        "KB-004",
        "登录被锁定或提示密码错误",
        "连续输错密码 5 次账号会被锁定 15 分钟。可在锁定提示页等待自动解锁，"
        "或使用「忘记密码」重置。因风控触发的锁定不会因重置密码立即解除。",
    ),
    _Doc(
        "KB-005",
        "如何申请发票",
        "订单完成后 30 天内可在「订单详情-申请发票」填写抬头和税号，"
        "电子发票会在 3 个工作日内发送到账户邮箱。",
    ),
)

_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_RUN_RE = re.compile(r"[一-鿿]+")


def _tokens(text: str) -> set[str]:
    """粗粒度切词：英文数字按整词，中文按相邻两字切二元组。

    不引入分词库也能让「密码重置」命中文档里的「密码重置链接」。
    """
    lowered = text.lower()
    tokens = set(_WORD_RE.findall(lowered))
    for run in _CJK_RUN_RE.findall(lowered):
        if len(run) == 1:
            tokens.add(run)
        else:
            tokens.update(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


def _score(query_tokens: set[str], doc: _Doc) -> int:
    title_hits = len(query_tokens & _tokens(doc.title))
    body_hits = len(query_tokens & _tokens(doc.content))
    # 标题命中权重更高
    return title_hits * 2 + body_hits


def _snippet(content: str, limit: int = 280) -> str:
    if len(content) <= limit:
        return content
    return content[:limit] + "…"


def search_knowledge(query: str, top_k: int = 3) -> dict[str, Any]:
    """在本地迷你知识库里检索，返回最相关的 top_k 条文档（工具和 MCP server 共用）。"""
    query_tokens = _tokens(query)
    scored: list[tuple[int, _Doc]] = []
    for doc in _KNOWLEDGE_BASE:
        score = _score(query_tokens, doc)
        if score > 0:
            scored.append((score, doc))
    scored.sort(key=lambda item: (-item[0], item[1].doc_id))

    if not scored:
        return {
            "results": [],
            "message": (
                "知识库中没有找到相关内容。可以换个关键词再试一次；"
                "如果仍然找不到，请向用户追问更多细节，或调用 escalate_to_human 转人工。"
            ),
        }

    return {
        "results": [
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "snippet": _snippet(doc.content),
                "score": score,
            }
            for score, doc in scored[:top_k]
        ]
    }


async def _search_docs(_ctx: ToolContext, args: SearchDocsArgs) -> dict[str, Any]:
    return search_knowledge(args.query, args.top_k)


search_docs_tool = Tool[SearchDocsArgs](
    name="search_docs",
    description=(
        "检索企业技术支持知识库，获取产品使用说明、常见问题和排查步骤。"
        "当用户询问「怎么做」「为什么失败」「政策/规则是什么」等需要查资料的问题时先调用它；"
        "只返回最相关的知识片段。不要凭空编造知识库中没有的内容。"
    ),
    args_model=SearchDocsArgs,
    handler=_search_docs,
)
