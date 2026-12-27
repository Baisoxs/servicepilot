"""全局配置。

所有环境变量只在这里读一次，其他模块统一从这里拿：

from packages.core.config import get_settings

"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根目录：config.py -> core -> packages -> 项目根
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    """字段名小写，对应 .env 里的大写变量（pydantic 自动不区分大小写）。"""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- LLM ----
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"

    # ---- Postgres ----
    database_url: str = "postgresql+psycopg://servicepilot:servicepilot@localhost:5432/servicepilot"

    # ---- Redis ----
    redis_url: str = "redis://localhost:6379/0"
    # 会话列表缓存有效期（秒）。每个用户的每个分页 key 各自倒计时。
    conversation_cache_ttl_s: int = 60

    # ---- 限流 ----
    # 每个用户在一个窗口内最多能发多少次 /v1/chat
    rate_limit_chat_limit: int = 20
    rate_limit_chat_window_s: int = 60

    # ---- MinIO / S3 ----
    minio_root_user: str = "minioadmin"
    minio_root_password: str = "minioadmin"
    minio_endpoint: str = "localhost:9000"
    minio_bucket: str = "servicepilot"

    # ---- Auth ----
    # 本地开发默认值；生产必须用环境变量 JWT_SECRET 覆盖成长随机串。
    # 生成方式：python -c "import secrets; print(secrets.token_urlsafe(48))"
    jwt_secret: str = "dev-only-secret-change-me-0123456789abcdef"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 15
    refresh_token_expire_days: int = 7

    # ---- App ----
    app_env: str = "local"
    log_level: str = "INFO"

    # ---- 流式 ----
    llm_max_concurrency: int = 4
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    llm_retry_base_delay: float = 0.5
    llm_retry_max_delay: float = 8.0
    # SSE 心跳间隔：超过这个秒数没有新数据，就发一行注释保活
    sse_heartbeat_s: float = 15.0

    # ---- Agent / 工具调用 ----
    # 一次 Agent 请求最多让模型「想一想 -> 调工具」几轮，防止无限循环
    agent_max_steps: int = 6
    # 一次 Agent 请求的总时长上限（秒）：从开始到出最终回答，超时直接中止。
    # agent_max_steps 管「最多几轮」，这个管「最多多久」，两者一起防死循环。
    agent_timeout_s: float = 60.0
    # 循环检测：同一轮 Agent 运行里，同一个工具 + 完全相同的参数最多出现几次。
    # 超过这个次数说明模型在原地打转（比如反复用错参数调同一个工具），直接停下。
    # 2 表示：第 1 次正常、第 2 次警告、第 3 次判定为循环。
    agent_max_repeat_calls: int = 2
    # 接上会话时，最多把最近多少条历史消息带进 Agent 的上下文
    agent_history_limit: int = 10
    # 单个工具执行超过多少秒算超时（超时结果会作为错误回传给模型）
    tool_timeout_s: float = 5.0
    # 单个工具结果最多返回多少字符，超出就截断，避免把上下文撑爆
    tool_max_result_chars: int = 2000
    # 结构化输出解析失败时最多尝试几次（包含第一次）
    structured_max_attempts: int = 3
    # 是否让供应商用 json_schema 严格约束输出。
    # DeepSeek 等兼容接口默认只支持 json_object，所以默认关闭；
    # 换到支持 json_schema 的供应商时可以设成 true。
    structured_use_json_schema: bool = False


@lru_cache
def get_settings() -> Settings:
    """单例：第一次调用读 .env，之后直接返回缓存。"""
    return Settings()
