from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from types import TracebackType
from typing import Any, Self

from ..tool import ToolSchema
from ..types import AssistantMessageEvent, Context


class LLMModel(ABC):
    """所有 LLM provider 的抽象基类"""

    @abstractmethod
    def stream_invoke(
        self, context: Context, **kwargs: Any
    ) -> AsyncGenerator[AssistantMessageEvent]:
        """返回异步事件流；提前停止时调用方应显式关闭流。

        `kwargs` 会原样透传给底层 SDK（temperature、extra_body 等），
        因此无法给出比 `Any` 更精确的类型。
        """

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()

    @abstractmethod
    async def close(self) -> None:
        """关闭模型客户端。"""

    @abstractmethod
    def _convert_tools(self, tools: list[ToolSchema]) -> list[dict[str, Any]]:
        """校验并转换工具描述为当前 provider 的格式。"""
