"""结构化输出的业务模型：用户问题分诊（W5）+ W6 Agent 图里的两个判断。"""

import enum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TicketCategory(enum.StrEnum):
    account = "account"
    billing = "billing"
    technical = "technical"
    other = "other"


class TicketPriority(enum.StrEnum):
    low = "low"
    medium = "medium"
    high = "high"


class TriageResult(BaseModel):
    """把一句用户问题整理成结构化分诊结果。"""

    model_config = ConfigDict(extra="forbid")

    category: TicketCategory = Field(
        description="问题类别：account=账号登录，billing=订单/退款/发票，technical=产品故障，other=其他"
    )
    priority: TicketPriority = Field(
        description="优先级：low=一般咨询，medium=影响正常使用，high=完全无法使用或账号安全"
    )
    needs_human: bool = Field(description="是否需要转人工处理")
    summary: str = Field(
        min_length=5,
        max_length=200,
        description="一句话概括用户问题，不要编造用户没提到的信息",
        examples=["用户密码重置链接多次失效，无法完成登录"],
    )


class RouteDecision(BaseModel):
    """W6 路由节点用：回答前先判断这个问题要不要查知识库。"""

    model_config = ConfigDict(extra="forbid")

    needs_retrieval: bool = Field(
        description=(
            "是否需要先检索企业知识库：询问产品用法、政策规则、报错原因等需要查资料的问题为 true；"
            "寒暄、查订单/工单等直接调工具就能解决、不需要查资料的问题为 false"
        )
    )
    search_query: str = Field(
        default="",
        max_length=200,
        description=(
            "needs_retrieval=true 时给 search_docs 的检索词，保留具体名词；false 时填空字符串"
        ),
        examples=["密码重置链接失效"],
    )
    reason: str = Field(min_length=2, max_length=200, description="一句话说明判断理由")

    @model_validator(mode="after")
    def _query_required_when_retrieving(self) -> Self:
        # 跨字段规则 JSON Schema 表达不了，靠 Pydantic 在本地校验；
        # 不合格会抛 ValidationError，complete_structured 会把错误喂回模型重试。
        if self.needs_retrieval and not self.search_query.strip():
            raise ValueError("needs_retrieval 为 true 时 search_query 不能为空")
        return self


class TicketDecision(BaseModel):
    """W6 建单判断节点用：回答完之后决定要不要建一张工单留给后续跟进。"""

    model_config = ConfigDict(extra="forbid")

    needs_ticket: bool = Field(
        description=(
            "是否需要建工单：问题还没解决、需要人工或其他团队跟进、用户明确要求跟进时为 true；"
            "已经解答清楚、不需要后续处理时为 false"
        )
    )
    title: str = Field(
        default="",
        max_length=120,
        description="needs_ticket=true 时的一句话工单标题；false 时填空字符串",
        examples=["密码重置链接无法打开"],
    )
    description: str = Field(
        default="",
        max_length=2000,
        description=(
            "needs_ticket=true 时的问题摘要：现象、已尝试步骤、当前结论；false 时填空字符串"
        ),
        examples=["用户点击密码重置链接提示已失效，重新申请两次仍失败。"],
    )
    reason: str = Field(min_length=2, max_length=200, description="一句话说明判断理由")

    @model_validator(mode="after")
    def _ticket_fields_required_when_needed(self) -> Self:
        # 和 create_ticket 工具的参数下限保持一致（标题 >= 2 字，描述 >= 5 字）
        if self.needs_ticket:
            if len(self.title.strip()) < 2:
                raise ValueError("needs_ticket 为 true 时 title 至少 2 个字")
            if len(self.description.strip()) < 5:
                raise ValueError("needs_ticket 为 true 时 description 至少 5 个字")
        return self
