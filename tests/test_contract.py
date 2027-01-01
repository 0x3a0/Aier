import pytest
from pydantic import ValidationError

import aier
from aier.ai import Context, ModelOptions, ToolDefinition, UserMessage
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


def test_tool_definition_is_immutable_and_defaults_strict_to_none() -> None:
    parameters: dict[str, object] = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }
    definition = ToolDefinition(
        name="weather",
        description="查询城市天气",
        parameters=parameters,
    )

    assert definition.name == "weather"
    assert definition.description == "查询城市天气"
    assert definition.parameters == parameters
    assert definition.strict is None
    assert (
        ToolDefinition(
            name="weather", description="查询城市天气", parameters=parameters, strict=True
        ).strict
        is True
    )

    with pytest.raises(ValidationError):
        definition.name = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        definition.strict = False  # type: ignore[misc]


@pytest.mark.parametrize(
    ("name", "description"),
    [("", "查询城市天气"), ("   ", "查询城市天气"), ("weather", ""), ("weather", "   ")],
)
def test_tool_definition_rejects_empty_name_or_description(name: str, description: str) -> None:
    with pytest.raises(ValidationError):
        ToolDefinition(name=name, description=description, parameters={"type": "object"})


def test_context_tools_only_accept_tool_definitions() -> None:
    context = Context(
        messages=[UserMessage(content="你好")],
        tools=[ToolDefinition(name="weather", description="查询城市天气", parameters={})],
    )

    assert isinstance(context.tools[0], ToolDefinition)
    with pytest.raises(ValidationError):
        Context(
            messages=[UserMessage(content="你好")],
            tools=[{"type": "function", "function": {"name": "weather"}}],  # type: ignore[list-item]
        )


def test_public_exports_expose_current_model_contract() -> None:
    import aier.ai as ai

    assert aier.Model is ai.Model
    assert aier.ModelOptions is ai.ModelOptions
    assert aier.ToolDefinition is ai.ToolDefinition
    for package in (aier, ai):
        assert all(hasattr(package, name) for name in package.__all__)
        assert "ToolSchema" not in package.__all__
        assert not hasattr(package, "ToolSchema")


def test_importing_aier_does_not_patch_external_pydantic_str() -> None:
    from pydantic import BaseModel

    class ExternalModel(BaseModel):
        value: int

    item = ExternalModel(value=1)

    assert "aier" in __import__("sys").modules
    assert str(item) == "value=1"
    assert str(item) != repr(item)
    assert hasattr(aier, "ModelOptions")
