from .types import (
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
    Usage,
)


class AssistantStreamAccumulator:
    """协议无关的助手响应流状态机。

    负责维护单次响应的元信息、活动内容块（思考、文本、工具调用）与结束原因，
    并将各 Provider 抽取出的增量转换为统一、不可变的流式事件。
    """

    def __init__(self, provider: str = "", model: str = "") -> None:
        self._message = AssistantMessage(
            role="assistant",
            content=[],
            provider=provider,
            model=model,
            response_id="",
            usage=None,
            finish_reason=None,
            create_timestamp=0,
        )
        self._thinking_block: ThinkingContent | None = None
        self._text_block: TextContent | None = None
        self._tool_call_blocks: dict[int, ToolCall] = {}
        self._started = False
        self._finalized = False

    def start(self) -> StreamStartEvent:
        """标记流开始，返回轻量的流开始事件。"""
        self._ensure_not_finalized()
        if self._started:
            raise RuntimeError("流已经开始，不能重复 start")
        self._started = True
        return StreamStartEvent()

    def set_metadata(
        self,
        response_id: str | None = None,
        create_timestamp: int | None = None,
        *,
        provider: str | None = None,
        model: str | None = None,
    ) -> None:
        """更新响应元信息；传入 None 表示该字段本次缺失，不覆盖已有值。"""
        self._ensure_not_finalized()
        if provider is not None:
            self._message.provider = provider
        if model is not None:
            self._message.model = model
        if response_id is not None:
            self._message.response_id = response_id
        if create_timestamp is not None:
            self._message.create_timestamp = create_timestamp

    def append_thinking(self, delta: str) -> list[AssistantMessageEvent]:
        """追加思考增量；空增量是无副作用操作。"""
        if not delta:
            return []
        self._ensure_not_finalized()

        events: list[AssistantMessageEvent] = []
        if self._text_block is not None:
            events.extend(self._close_text())
        if self._tool_call_blocks:
            events.extend(self._close_tool_calls())

        if self._thinking_block is None:
            block = ThinkingContent(thinking="")
            self._message.content.append(block)
            self._thinking_block = block
            events.append(ThinkingStartEvent())

        self._thinking_block.thinking += delta
        events.append(ThinkingDeltaEvent(delta=delta))
        return events

    def append_text(self, delta: str) -> list[AssistantMessageEvent]:
        """追加文本增量；空增量是无副作用操作，不会关闭活动块。"""
        if not delta:
            return []
        self._ensure_not_finalized()

        events: list[AssistantMessageEvent] = []
        if self._thinking_block is not None:
            events.extend(self._close_thinking())
        if self._tool_call_blocks:
            events.extend(self._close_tool_calls())

        if self._text_block is None:
            block = TextContent(text="")
            self._message.content.append(block)
            self._text_block = block
            events.append(TextStartEvent())

        self._text_block.text += delta
        events.append(TextDeltaEvent(delta=delta))
        return events

    def append_tool_call(
        self, index: int, *, id: str = "", name: str = "", arguments: str = ""
    ) -> list[AssistantMessageEvent]:
        """追加某一路工具调用增量；参数为空时只维护块状态，不发出空增量事件。"""
        self._ensure_not_finalized()
        events: list[AssistantMessageEvent] = []
        if self._thinking_block is not None:
            events.extend(self._close_thinking())
        if self._text_block is not None:
            events.extend(self._close_text())

        block = self._tool_call_blocks.get(index)
        if block is None:
            block = ToolCall(id="", name="", arguments="")
            self._tool_call_blocks[index] = block
            self._message.content.append(block)
            events.append(ToolCallStartEvent(index=index))

        # 部分兼容接口会在多个 chunk 重复携带同一个 id；已有非空 id 时保持首个值。
        if id and not block.id:
            block.id = id
        if name:
            block.name += name
        if arguments:
            block.arguments += arguments
            events.append(ToolCallDeltaEvent(index=index, delta=arguments))
        return events

    def on_finish_reason(self, reason: FinishReason) -> list[AssistantMessageEvent]:
        """记录结束原因并立即闭合所有活动块，但不提前发出 StreamEndEvent。"""
        self._ensure_not_finalized()
        self._message.finish_reason = reason
        return self._close_all()

    def set_usage(self, usage: Usage) -> None:
        """写入用量；尾随空 choices chunk 的 usage 会在 finalize 前汇入最终消息。"""
        self._ensure_not_finalized()
        self._message.usage = usage

    def finalize(self) -> StreamEndEvent:
        """结束流并返回携带完整 AssistantMessage 快照的流结束事件。"""
        if self._finalized:
            raise RuntimeError("流已经结束，不能重复 finalize")
        if self._message.finish_reason is None:
            raise RuntimeError("模型响应流缺少结束原因（finish_reason）")

        self._close_all()
        self._finalized = True
        return StreamEndEvent(
            finish_reason=self._message.finish_reason,
            message=self._message.model_copy(deep=True),
        )

    def _ensure_not_finalized(self) -> None:
        if self._finalized:
            raise RuntimeError("流已经结束，不能继续修改状态")

    def _close_thinking(self) -> list[AssistantMessageEvent]:
        if self._thinking_block is None:
            return []
        block = self._thinking_block
        self._thinking_block = None
        return [ThinkingEndEvent(content=block.thinking)]

    def _close_text(self) -> list[AssistantMessageEvent]:
        if self._text_block is None:
            return []
        block = self._text_block
        self._text_block = None
        return [TextEndEvent(content=block.text)]

    def _close_tool_calls(self) -> list[AssistantMessageEvent]:
        if not self._tool_call_blocks:
            return []
        events: list[AssistantMessageEvent] = [
            ToolCallEndEvent(index=index, tool_call=block.model_copy(deep=True))
            for index, block in sorted(self._tool_call_blocks.items())
        ]
        self._tool_call_blocks.clear()
        return events

    def _close_all(self) -> list[AssistantMessageEvent]:
        return [*self._close_thinking(), *self._close_text(), *self._close_tool_calls()]
