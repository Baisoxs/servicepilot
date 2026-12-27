"""结构化输出的业务模型示例：用户问题分诊。"""

import enum

from pydantic import BaseModel, ConfigDict, Field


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
