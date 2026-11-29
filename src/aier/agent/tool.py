from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from ..ai.tool import ToolSchema


@dataclass(frozen=True, slots=True)
class AgentTool:
    """Agent 层可执行的工具：参数模型是参数定义的唯一来源。

    参数模型用于生成 function tool schema，也用于执行前的参数校验；
    handler 接收已验证的参数模型实例，返回字符串结果。
    """

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any], Awaitable[str]]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("工具 name 不可为空")
        if not self.description:
            raise ValueError(f"工具 {self.name} 缺少 description")
        if not (isinstance(self.args_model, type) and issubclass(self.args_model, BaseModel)):
            raise TypeError(f"工具 {self.name} 的 args_model 必须是 BaseModel 子类")
        if not callable(self.handler):
            raise TypeError(f"工具 {self.name} 的 handler 不可调用")

    def to_schema(self) -> ToolSchema:
        """生成 AI 层使用的 function tool schema；handler 等运行时字段不参与。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }
