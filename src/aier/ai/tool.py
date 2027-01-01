from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator


class ToolDefinition(BaseModel):
    """协议无关的工具声明：名称、描述与参数 JSON Schema。

    仅描述可被模型选择调用的工具，不包含执行逻辑；各 Provider 在编解码边界
    将其转换为具体线协议的格式。
    """

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    parameters: dict[str, Any]
    strict: bool | None = None

    @field_validator("name", "description")
    @classmethod
    def _reject_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("name 与 description 不可为空")
        return value
