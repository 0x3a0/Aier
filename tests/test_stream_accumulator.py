import pytest

from aier.ai import AssistantStreamAccumulator
from aier.ai.types import (
    FinishReason,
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


def test_text_stream_lifecycle_and_metadata() -> None:
    accumulator = AssistantStreamAccumulator(provider="test-provider", model="test-model")

    start = accumulator.start()
    assert isinstance(start, StreamStartEvent)

    accumulator.set_metadata(response_id="resp-1", create_timestamp=1700000000)
    assert accumulator.append_text("") == []

    first = accumulator.append_text("你")
    assert [event.type for event in first] == ["text_start", "text_delta"]
    assert isinstance(first[1], TextDeltaEvent)
    assert first[1].delta == "你"

    # 空增量不产生任何事件，也不关闭当前文本块
    assert accumulator.append_text("") == []

    second = accumulator.append_text("好")
    assert [event.type for event in second] == ["text_delta"]

    closing = accumulator.on_finish_reason("stop")
    assert closing == [TextEndEvent(content="你好")]

    accumulator.set_usage(Usage(input=10, output=4, total_tokens=14))
    end = accumulator.finalize()

    assert end.finish_reason == "stop"
    assert end.message.provider == "test-provider"
    assert end.message.model == "test-model"
    assert end.message.response_id == "resp-1"
    assert end.message.create_timestamp == 1700000000
    assert end.message.finish_reason == "stop"
    assert end.message.usage == Usage(input=10, output=4, total_tokens=14)
    assert len(end.message.content) == 1
    assert isinstance(end.message.content[0], TextContent)
    assert end.message.content[0].text == "你好"


def test_thinking_lifecycle_ignores_empty_deltas_and_auto_closes_at_finish() -> None:
    accumulator = AssistantStreamAccumulator(provider="test-provider", model="test-model")
    _ = accumulator.start()

    first = accumulator.append_thinking("先")
    assert [event.type for event in first] == ["thinking_start", "thinking_delta"]
    assert isinstance(first[0], ThinkingStartEvent)
    assert isinstance(first[1], ThinkingDeltaEvent)
    assert first[1].delta == "先"

    # 空字符串增量与空 delta chunk 不产生事件，也不会关闭活动思考块
    assert accumulator.append_thinking("") == []
    assert accumulator.append_text("") == []

    second = accumulator.append_thinking("想")
    assert second == [ThinkingDeltaEvent(delta="想")]

    closing = accumulator.on_finish_reason("stop")
    assert closing == [ThinkingEndEvent(content="先想")]

    end = accumulator.finalize()
    assert end.finish_reason == "stop"
    assert end.message.content == [ThinkingContent(thinking="先想")]


def test_thinking_switches_to_text_by_closing_thinking_before_text_start() -> None:
    accumulator = AssistantStreamAccumulator(provider="test-provider", model="test-model")
    _ = accumulator.start()
    _ = accumulator.append_thinking("先想")

    events = accumulator.append_text("答")

    assert events == [
        ThinkingEndEvent(content="先想"),
        TextStartEvent(),
        TextDeltaEvent(delta="答"),
    ]

    _ = accumulator.on_finish_reason("stop")
    end = accumulator.finalize()
    assert end.message.content == [
        ThinkingContent(thinking="先想"),
        TextContent(text="答"),
    ]


def test_finish_reason_closes_text_before_trailing_usage() -> None:
    accumulator = AssistantStreamAccumulator(provider="test-provider", model="test-model")
    _ = accumulator.start()
    _ = accumulator.append_text("hello")

    events = accumulator.on_finish_reason("unknown")
    assert events == [TextEndEvent(content="hello")]

    accumulator.set_usage(Usage(input=1, output=2, total_tokens=3))
    end = accumulator.finalize()

    assert end.finish_reason == "unknown"
    assert end.message.finish_reason == "unknown"
    assert end.message.usage == Usage(input=1, output=2, total_tokens=3)


def test_missing_finish_reason_raises_without_stream_end() -> None:
    accumulator = AssistantStreamAccumulator(provider="test-provider", model="test-model")
    _ = accumulator.start()
    _ = accumulator.append_text("partial")

    with pytest.raises(RuntimeError, match="缺少结束原因"):
        accumulator.finalize()


@pytest.mark.parametrize("reason", ["stop", "tool_calls", "length", "content_filter", "unknown"])
def test_known_finish_reasons_are_preserved(reason: FinishReason) -> None:
    accumulator = AssistantStreamAccumulator(provider="test-provider", model="test-model")
    _ = accumulator.start()

    assert accumulator.on_finish_reason(reason) == []
    assert accumulator.finalize().finish_reason == reason


def test_text_switches_to_interleaved_tool_calls_and_closes_text() -> None:
    accumulator = AssistantStreamAccumulator(provider="test-provider", model="test-model")
    _ = accumulator.start()
    _ = accumulator.append_text("先查一下")

    assert accumulator.append_tool_call(0, id="call-1", name="weather") == [
        TextEndEvent(content="先查一下"),
        ToolCallStartEvent(index=0),
    ]
    assert accumulator.append_tool_call(1, id="call-2", name="time", arguments='{"tz":') == [
        ToolCallStartEvent(index=1),
        ToolCallDeltaEvent(index=1, delta='{"tz":'),
    ]
    assert accumulator.append_tool_call(0, arguments='"北京"') == [
        ToolCallDeltaEvent(index=0, delta='"北京"'),
    ]
    assert accumulator.append_tool_call(1, arguments='"UTC"}') == [
        ToolCallDeltaEvent(index=1, delta='"UTC"}'),
    ]

    closing = accumulator.on_finish_reason("tool_calls")
    assert closing == [
        ToolCallEndEvent(
            index=0,
            tool_call=ToolCall(id="call-1", name="weather", arguments='"北京"'),
        ),
        ToolCallEndEvent(
            index=1,
            tool_call=ToolCall(id="call-2", name="time", arguments='{"tz":"UTC"}'),
        ),
    ]

    end = accumulator.finalize()
    assert end.finish_reason == "tool_calls"
    assert end.message.content == [
        TextContent(text="先查一下"),
        ToolCall(id="call-1", name="weather", arguments='"北京"'),
        ToolCall(id="call-2", name="time", arguments='{"tz":"UTC"}'),
    ]


def test_tool_call_closes_open_thinking_block() -> None:
    accumulator = AssistantStreamAccumulator(provider="test-provider", model="test-model")
    _ = accumulator.start()
    _ = accumulator.append_thinking("先想一想")

    events = accumulator.append_tool_call(0, id="call-1", name="add", arguments='{"a":1}')

    assert events == [
        ThinkingEndEvent(content="先想一想"),
        ToolCallStartEvent(index=0),
        ToolCallDeltaEvent(index=0, delta='{"a":1}'),
    ]
    _ = accumulator.on_finish_reason("tool_calls")
    assert accumulator.finalize().message.content == [
        ThinkingContent(thinking="先想一想"),
        ToolCall(id="call-1", name="add", arguments='{"a":1}'),
    ]


def test_duplicate_tool_call_id_is_idempotent() -> None:
    accumulator = AssistantStreamAccumulator(provider="test-provider", model="test-model")
    _ = accumulator.start()
    _ = accumulator.append_tool_call(0, id="call-1", name="add")

    assert accumulator.append_tool_call(0, id="call-1", arguments='{"a":') == [
        ToolCallDeltaEvent(index=0, delta='{"a":'),
    ]
    assert accumulator.append_tool_call(0, id="call-1", arguments="1}") == [
        ToolCallDeltaEvent(index=0, delta="1}"),
    ]

    _ = accumulator.on_finish_reason("tool_calls")
    assert accumulator.finalize().message.content == [
        ToolCall(id="call-1", name="add", arguments='{"a":1}'),
    ]


def test_finish_reason_closes_tool_calls_in_ascending_index_order() -> None:
    accumulator = AssistantStreamAccumulator(provider="test-provider", model="test-model")
    _ = accumulator.start()
    _ = accumulator.append_tool_call(2, id="call-3", name="c", arguments="{}")
    _ = accumulator.append_tool_call(0, id="call-1", name="a", arguments="{}")

    closing = accumulator.on_finish_reason("tool_calls")

    assert [event.index for event in closing] == [0, 2]
    assert [event.tool_call.id for event in closing] == ["call-1", "call-3"]


def test_tool_call_without_arguments_emits_only_start_event() -> None:
    accumulator = AssistantStreamAccumulator(provider="test-provider", model="test-model")
    _ = accumulator.start()

    assert accumulator.append_tool_call(0, id="call-1", name="add", arguments="") == [
        ToolCallStartEvent(index=0)
    ]
    assert accumulator.append_tool_call(0, id="call-1", name="", arguments="") == []

    _ = accumulator.on_finish_reason("tool_calls")
    assert accumulator.finalize().message.content == [
        ToolCall(id="call-1", name="add", arguments="")
    ]


def test_finalize_snapshots_message_and_rejects_later_mutation() -> None:
    accumulator = AssistantStreamAccumulator(provider="test-provider", model="test-model")
    _ = accumulator.start()
    _ = accumulator.append_text("完整回答")
    _ = accumulator.on_finish_reason("stop")

    end = accumulator.finalize()

    with pytest.raises(RuntimeError, match="已经结束"):
        accumulator.append_text("追加内容")
    with pytest.raises(RuntimeError, match="已经结束"):
        accumulator.set_usage(Usage(input=1, output=1, total_tokens=2))
    with pytest.raises(RuntimeError, match="已经结束"):
        accumulator.finalize()

    assert end.message.content[0].text == "完整回答"
    assert end.message.usage is None
