import pytest
from pydantic import ValidationError

import aier
from aier.ai import ModelOptions
from aier.ai.types import (
    AssistantMessage,
    StreamEndEvent,
    StreamStartEvent,
    TextDeltaEvent,
    TextEndEvent,
    TextStartEvent,
)


def test_model_options_defaults_and_immutability() -> None:
    first = ModelOptions()
    second = ModelOptions()

    assert first.temperature is None
    assert first.max_tokens is None
    assert first.top_p is None
    assert first.stop is None
    assert first.timeout is None
    assert first.include_usage is None
    assert first.extra == {}
    # 默认字典不能在不同实例之间共享
    assert first.extra is not second.extra

    with pytest.raises(ValidationError):
        first.temperature = 0.5  # type: ignore[misc]


def test_stream_events_do_not_expose_partial_message() -> None:
    message = AssistantMessage(
        role="assistant",
        content=[],
        provider="openai-completions",
        model="test-model",
        response_id="resp-1",
        create_timestamp=1,
        finish_reason="unknown",
    )

    for event in (
        StreamStartEvent(),
        TextStartEvent(),
        TextDeltaEvent(delta="你"),
        TextEndEvent(content="你好"),
    ):
        assert not hasattr(event, "portion")
        with pytest.raises(ValidationError):
            event.type = "changed"  # type: ignore[misc]

    end = StreamEndEvent(finish_reason="unknown", message=message)
    assert end.finish_reason == "unknown"
    assert end.message is message
    assert not hasattr(end, "portion")


def test_importing_aier_does_not_patch_external_pydantic_str() -> None:
    from pydantic import BaseModel

    class ExternalModel(BaseModel):
        value: int

    item = ExternalModel(value=1)

    assert "aier" in __import__("sys").modules
    assert str(item) == "value=1"
    assert str(item) != repr(item)
    assert hasattr(aier, "ModelOptions")
