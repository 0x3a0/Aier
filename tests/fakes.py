"""测试用的假模型：按脚本产出事件，不访问网络。

假模型不是交付物，只作为测试资产存在；它实现真实的 `LLMModel` 契约，
因此测试驱动的是与真实 provider 相同的事件消费路径。
"""

from collections.abc import AsyncGenerator, Sequence
from typing import Any, override

from aier.ai.providers import LLMModel
from aier.ai.tool import ToolSchema
from aier.ai.types import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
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
        model="fake-model",
        response_id="fake-response",
        create_timestamp=0,
        finish_reason=finish_reason,
    )


class FakeModel(LLMModel):
    """按脚本依次返回预设消息，脚本耗尽即报错。"""

    def __init__(self, turns: Sequence[AssistantMessage]) -> None:
        self._turns = list(turns)
        self.contexts: list[Context] = []

    @override
    async def stream_invoke(
        self, context: Context, **kwargs: Any
    ) -> AsyncGenerator[AssistantMessageEvent]:
        self.contexts.append(context)
        if not self._turns:
            raise RuntimeError("假模型脚本已耗尽")

        scripted = self._turns.pop(0)
        portion = AssistantMessage(
            role="assistant",
            content=[],
            model=scripted.model,
            response_id=scripted.response_id,
            create_timestamp=scripted.create_timestamp,
        )
        yield StreamStartEvent(portion=portion)

        tool_index = 0
        for block in scripted.content:
            if isinstance(block, TextContent):
                text = TextContent(text="")
                portion.content.append(text)
                yield TextStartEvent(portion=portion)
                text.text = block.text
                yield TextDeltaEvent(delta=block.text, portion=portion)
                yield TextEndEvent(content=text.text, portion=portion)
            elif isinstance(block, ThinkingContent):
                thinking = ThinkingContent(thinking="")
                portion.content.append(thinking)
                yield ThinkingStartEvent(portion=portion)
                thinking.thinking = block.thinking
                yield ThinkingDeltaEvent(delta=block.thinking, portion=portion)
                yield ThinkingEndEvent(content=thinking.thinking, portion=portion)
            else:
                call = ToolCall(id=block.id, name=block.name, arguments="")
                portion.content.append(call)
                yield ToolCallStartEvent(index=tool_index, portion=portion)
                call.arguments = block.arguments
                yield ToolCallDeltaEvent(index=tool_index, delta=block.arguments, portion=portion)
                yield ToolCallEndEvent(index=tool_index, tool_call=call, portion=portion)
                tool_index += 1

        finish_reason = scripted.finish_reason
        if finish_reason is None:
            raise RuntimeError("脚本消息缺少 finish_reason")
        portion.finish_reason = finish_reason
        yield StreamEndEvent(finish_reason=finish_reason, portion=portion)

    @override
    async def close(self) -> None:
        pass

    @override
    def _convert_tools(self, tools: list[ToolSchema]) -> list[dict[str, Any]]:
        return tools
