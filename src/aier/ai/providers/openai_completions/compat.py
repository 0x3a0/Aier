from pydantic import BaseModel, ConfigDict, field_validator

#: 助手消息信封中由框架托管的字段，不可被出站思考字段覆盖。
_RESERVED_REASONING_FIELDS = frozenset({"role", "content", "tool_calls"})


class OpenAICompat(BaseModel):
    """OpenAI 兼容生态的方言配置；实例不可变，可安全复用。"""

    model_config = ConfigDict(frozen=True)

    #: 出站历史助手消息中思考内容写入的字段名；None 表示完全省略该非标字段。
    reasoning_field: str | None = "reasoning_content"

    @field_validator("reasoning_field")
    @classmethod
    def _validate_reasoning_field(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("reasoning_field 不可为空字符串或纯空白")
        if value in _RESERVED_REASONING_FIELDS:
            raise ValueError(f"reasoning_field 不可覆盖框架托管字段: {value}")
        return value


#: 缺省兼容配置：出站思考内容写回 reasoning_content。
DEFAULT_OPENAI_COMPAT = OpenAICompat()
