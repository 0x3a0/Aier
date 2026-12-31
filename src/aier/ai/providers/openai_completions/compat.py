from pydantic import BaseModel, ConfigDict


class OpenAICompat(BaseModel):
    """OpenAI 兼容生态的方言配置；实例不可变，可安全复用。"""

    model_config = ConfigDict(frozen=True)

    #: 出站历史助手消息中思考内容写入的字段名；None 表示完全省略该非标字段。
    reasoning_field: str | None = "reasoning_content"
