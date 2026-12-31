"""测试用的假模型：按脚本产出事件，不访问网络。

假模型不是交付物，只作为测试资产存在；它实现真实的 `Model` 契约，
因此测试驱动的是与真实 provider 相同的事件消费路径。
"""

from collections.abc import AsyncGenerator, Sequence
from typing import override

from aier.ai import Context, Model, ModelOptions
from aier.ai.types import (
    AssistantMessage,
    AssistantMessageEvent,
    FinishReason,
    StreamEndEvent,
    StreamStartEvent,
    TextContent,
    TextDeltaEvent,
    TextEndEvent,
    TextStartEvent,
    ThinkingContent,
    ThinkingDeltaEvent,
    ThinkingEndEvent,
    ThinkingStartEvent,
    ToolCall,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
)


def assistant(
    *blocks: TextContent | ThinkingContent | ToolCall,
    finish_reason: FinishReason = "stop",
) -> AssistantMessage:
    """构造一条脚本消息；content 按传入顺序表达块结构。"""
    return AssistantMessage(
        role="assistant",
        content=list(blocks),
        provider="fake",
        model="fake-model",
        response_id="fake-response",
        create_timestamp=0,
        finish_reason=finish_reason,
    )


class FakeModel(Model):
    """按脚本依次返回预设消息，脚本耗尽即报错。"""

    def __init__(self, turns: Sequence[AssistantMessage]) -> None:
        self._turns = list(turns)
        self.contexts: list[Context] = []
        self.options: list[ModelOptions | None] = []

    @property
    @override
    def model_name(self) -> str:
        return "fake-model"

    @property
    @override
    def provider(self) -> str:
        return "fake"

    @override
    async def stream_invoke(
        self, context: Context, options: ModelOptions | None = None
    ) -> AsyncGenerator[AssistantMessageEvent]:
        self.contexts.append(context)
        self.options.append(options)
        if not self._turns:
            raise RuntimeError("假模型脚本已耗尽")

        scripted = self._turns.pop(0)
        yield StreamStartEvent()

        tool_index = 0
        for block in scripted.content:
            if isinstance(block, TextContent):
                yield TextStartEvent()
                yield TextDeltaEvent(delta=block.text)
                yield TextEndEvent(content=block.text)
            elif isinstance(block, ThinkingContent):
                yield ThinkingStartEvent()
                yield ThinkingDeltaEvent(delta=block.thinking)
                yield ThinkingEndEvent(content=block.thinking)
            else:
                yield ToolCallStartEvent(index=tool_index)
                yield ToolCallDeltaEvent(index=tool_index, delta=block.arguments)
                yield ToolCallEndEvent(index=tool_index, tool_call=block)
                tool_index += 1

        finish_reason = scripted.finish_reason
        if finish_reason is None:
            raise RuntimeError("脚本消息缺少 finish_reason")
        yield StreamEndEvent(finish_reason=finish_reason, message=scripted)

    @override
    async def close(self) -> None:
        pass
