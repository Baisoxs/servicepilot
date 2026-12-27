"""把 Pydantic 校验错误整理成模型和人都看得懂的一句话。

Pydantic 默认的报错对象字段很多，直接 str() 又长又乱。
这里只保留最有用的两部分：哪个字段（loc）+ 出了什么问题（msg）。
模型看到这种文字才知道该改哪里，这就是「错误要可读、可行动」。
"""

from pydantic import ValidationError


def format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors(include_url=False):
        location = ".".join(str(item) for item in err.get("loc", ())) or "(根)"
        message = err.get("msg", "校验失败")
        parts.append(f"{location}: {message}")
    return "；".join(parts)
