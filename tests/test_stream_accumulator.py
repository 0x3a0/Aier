import pytest

from aier.ai import AssistantStreamAccumulator
from aier.ai.types import (
    FinishReason,
    StreamStartEvent,
    TextContent,
    TextDeltaEvent,
    TextEndEvent,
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
