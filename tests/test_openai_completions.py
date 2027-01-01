import asyncio
import json
from collections.abc import Sequence
from contextlib import aclosing
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import ValidationError

from aier.ai import Context, ModelOptions, ToolDefinition, UserMessage
from aier.ai.providers import OpenAICompat, OpenAICompletionsModel
from aier.ai.types import (
    AssistantMessage,
    AssistantMessageEvent,
    StreamEndEvent,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResultMessage,
    Usage,
)


def _chunk(
    *,
    content: str | None = None,
    finish_reason: str | None = None,
    usage: dict[str, int] | None = None,
    delta_extra: dict[str, Any] | None = None,
    empty_choices: bool = False,
) -> dict[str, Any]:
    delta: dict[str, Any] = {}
    if content is not None:
        delta["content"] = content
    if delta_extra:
        delta.update(delta_extra)
    choices: list[dict[str, Any]] = []
    if not empty_choices:
        choices.append({"index": 0, "delta": delta, "finish_reason": finish_reason})
    chunk: dict[str, Any] = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "test-model",
        "choices": choices,
    }
    if usage is not None:
        chunk["usage"] = usage
    return chunk


def _sse(chunks: Sequence[dict[str, Any]]) -> bytes:
    parts = [f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n" for chunk in chunks]
    parts.append("data: [DONE]\n\n")
    return "".join(parts).encode("utf-8")


def _client_for(chunks: Sequence[dict[str, Any]], requests: list[dict[str, Any]]) -> AsyncOpenAI:
    body = _sse(chunks)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body,
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return AsyncOpenAI(
        api_key="test-key",
        base_url="https://example.test/v1",
        http_client=http_client,
    )


async def _collect(
    model: OpenAICompletionsModel,
    context: Context,
    options: ModelOptions | None = None,
) -> list[AssistantMessageEvent]:
    return [event async for event in model.stream_invoke(context, options)]


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def _assistant_message(*blocks: TextContent | ThinkingContent) -> AssistantMessage:
    return AssistantMessage(
        role="assistant",
        content=list(blocks),
        provider="openai-completions",
        model="test-model",
        response_id="chatcmpl-0",
        create_timestamp=1699999999,
        finish_reason="stop",
    )


def _assistant_text(text: str) -> AssistantMessage:
    return _assistant_message(TextContent(text=text))


def _request_messages(context: Context, compat: OpenAICompat | None = None) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []

    async def scenario() -> None:
        client = _client_for([_chunk(content="ok"), _chunk(finish_reason="stop")], requests)
        try:
            model = OpenAICompletionsModel("test-model", client=client, compat=compat)
            await _collect(model, context)
        finally:
            await client.close()

    _run(scenario())
    return requests[0]["messages"]


def _stream_events(
    chunks: Sequence[dict[str, Any]], compat: OpenAICompat | None = None
) -> list[AssistantMessageEvent]:
    async def scenario() -> list[AssistantMessageEvent]:
        client = _client_for(chunks, [])
        try:
            model = OpenAICompletionsModel("test-model", client=client, compat=compat)
            return await _collect(model, Context(messages=[UserMessage(content="hi")]))
        finally:
            await client.close()

    return _run(scenario())


def _thinking_history() -> Context:
    return Context(
        messages=[
            UserMessage(content="问"),
            _assistant_message(ThinkingContent(thinking="先想"), TextContent(text="答")),
        ]
    )


def _tool_definition(*, name: str = "add", strict: bool | None = None) -> ToolDefinition:
    return ToolDefinition(
        name=name,
        description="计算两个整数之和",
        parameters={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
        strict=strict,
    )


def test_tool_definitions_serialize_to_openai_functions() -> None:
    requests: list[dict[str, Any]] = []

    async def scenario() -> None:
        client = _client_for([_chunk(content="ok"), _chunk(finish_reason="stop")], requests)
        try:
            model = OpenAICompletionsModel("test-model", client=client)
            await _collect(
                model,
                Context(
                    messages=[UserMessage(content="hi")],
                    tools=[_tool_definition(), _tool_definition(name="multiply", strict=False)],
                ),
            )
        finally:
            await client.close()

    _run(scenario())

    assert requests[0]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "add",
                "description": "计算两个整数之和",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                    "required": ["a", "b"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "multiply",
                "description": "计算两个整数之和",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                    "required": ["a", "b"],
                },
                "strict": False,
            },
        },
    ]


def test_strict_true_is_forwarded_in_function_tool() -> None:
    requests: list[dict[str, Any]] = []

    async def scenario() -> None:
        client = _client_for([_chunk(content="ok"), _chunk(finish_reason="stop")], requests)
        try:
            model = OpenAICompletionsModel("test-model", client=client)
            await _collect(
                model,
                Context(
                    messages=[UserMessage(content="hi")],
                    tools=[_tool_definition(strict=True)],
                ),
            )
        finally:
            await client.close()

    _run(scenario())

    assert requests[0]["tools"][0]["function"]["strict"] is True


@pytest.mark.parametrize("tools", [None, []])
def test_missing_or_empty_tools_omit_tools_field(
    tools: list[ToolDefinition] | None,
) -> None:
    requests: list[dict[str, Any]] = []

    async def scenario() -> None:
        client = _client_for([_chunk(content="ok"), _chunk(finish_reason="stop")], requests)
        try:
            model = OpenAICompletionsModel("test-model", client=client)
            await _collect(
                model,
                Context(messages=[UserMessage(content="hi")], tools=tools),
            )
        finally:
            await client.close()

    _run(scenario())

    assert "tools" not in requests[0]


def test_tool_call_and_tool_result_round_trip_serialization() -> None:
    assistant = AssistantMessage(
        role="assistant",
        content=[
            ThinkingContent(thinking="先算一下"),
            TextContent(text="我来计算"),
            ToolCall(id="call-1", name="add", arguments='{"a": 1, "b": 2}'),
        ],
        provider="openai-completions",
        model="test-model",
        response_id="chatcmpl-0",
        create_timestamp=1699999999,
        finish_reason="tool_calls",
    )
    context = Context(
        messages=[
            UserMessage(content="1 加 2 等于几"),
            assistant,
            ToolResultMessage(
                id="call-1",
                name="add",
                content=[TextContent(text="3")],
            ),
        ]
    )

    messages = _request_messages(context)

    assert messages == [
        {"role": "user", "content": "1 加 2 等于几"},
        {
            "role": "assistant",
            "content": "我来计算",
            "reasoning_content": "先算一下",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "add", "arguments": '{"a": 1, "b": 2}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "3"},
    ]


def test_assistant_message_with_only_tool_calls_has_null_content() -> None:
    assistant = AssistantMessage(
        role="assistant",
        content=[ToolCall(id="call-1", name="add", arguments="{}")],
        provider="openai-completions",
        model="test-model",
        response_id="chatcmpl-0",
        create_timestamp=1699999999,
        finish_reason="tool_calls",
    )

    messages = _request_messages(Context(messages=[assistant]))

    assert messages == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "add", "arguments": "{}"},
                }
            ],
        }
    ]


def _tool_chunk(
    index: int,
    *,
    id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
) -> dict[str, Any]:
    call: dict[str, Any] = {"index": index}
    if id is not None:
        call["id"] = id
        call["type"] = "function"
    if name is not None or arguments is not None:
        function: dict[str, Any] = {}
        if name is not None:
            function["name"] = name
        if arguments is not None:
            function["arguments"] = arguments
        call["function"] = function
    return _chunk(delta_extra={"tool_calls": [call]})


def test_interleaved_tool_call_stream_end_to_end() -> None:
    events = _stream_events(
        [
            _chunk(content="先查两个城市"),
            _tool_chunk(0, id="call-1", name="weather"),
            _tool_chunk(1, id="call-2", name="time"),
            _tool_chunk(0, arguments='{"city": "北'),
            _tool_chunk(1, arguments='{"tz": "UTC"}'),
            _tool_chunk(0, arguments='京"}'),
            _chunk(finish_reason="tool_calls"),
        ]
    )

    assert [event.type for event in events] == [
        "stream_start",
        "text_start",
        "text_delta",
        "text_end",
        "tool_call_start",
        "tool_call_start",
        "tool_call_delta",
        "tool_call_delta",
        "tool_call_delta",
        "tool_call_end",
        "tool_call_end",
        "stream_end",
    ]
    assert [event.index for event in events if event.type == "tool_call_start"] == [0, 1]
    assert [(event.index, event.delta) for event in events if event.type == "tool_call_delta"] == [
        (0, '{"city": "北'),
        (1, '{"tz": "UTC"}'),
        (0, '京"}'),
    ]
    assert [event.index for event in events if event.type == "tool_call_end"] == [0, 1]

    end = events[-1]
    assert isinstance(end, StreamEndEvent)
    assert end.finish_reason == "tool_calls"
    assert end.message.content == [
        TextContent(text="先查两个城市"),
        ToolCall(id="call-1", name="weather", arguments='{"city": "北京"}'),
        ToolCall(id="call-2", name="time", arguments='{"tz": "UTC"}'),
    ]


def test_thinking_text_interleaved_tool_calls_and_trailing_usage_end_to_end() -> None:
    events = _stream_events(
        [
            _chunk(delta_extra={"reasoning_content": "先"}),
            _chunk(delta_extra={"reasoning_content": "想"}),
            _chunk(content="我来"),
            _chunk(content="查一下"),
            _tool_chunk(0, id="call-1", name="weather"),
            _tool_chunk(1, id="call-2", name="time"),
            _tool_chunk(0, arguments='{"city": "北'),
            _tool_chunk(1, arguments='{"tz": "UTC"}'),
            _tool_chunk(0, arguments='京"}'),
            _chunk(finish_reason="tool_calls"),
            {
                "object": "chat.completion.chunk",
                "choices": [],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
            },
        ]
    )

    assert [event.type for event in events] == [
        "stream_start",
        "thinking_start",
        "thinking_delta",
        "thinking_delta",
        "thinking_end",
        "text_start",
        "text_delta",
        "text_delta",
        "text_end",
        "tool_call_start",
        "tool_call_start",
        "tool_call_delta",
        "tool_call_delta",
        "tool_call_delta",
        "tool_call_end",
        "tool_call_end",
        "stream_end",
    ]
    assert [event.delta for event in events if event.type == "thinking_delta"] == ["先", "想"]
    assert next(event.content for event in events if event.type == "thinking_end") == "先想"
    assert [event.delta for event in events if event.type == "text_delta"] == ["我来", "查一下"]
    assert next(event.content for event in events if event.type == "text_end") == "我来查一下"
    assert [(event.index, event.delta) for event in events if event.type == "tool_call_delta"] == [
        (0, '{"city": "北'),
        (1, '{"tz": "UTC"}'),
        (0, '京"}'),
    ]
    assert [event.index for event in events if event.type == "tool_call_end"] == [0, 1]
    assert [event.tool_call for event in events if event.type == "tool_call_end"] == [
        ToolCall(id="call-1", name="weather", arguments='{"city": "北京"}'),
        ToolCall(id="call-2", name="time", arguments='{"tz": "UTC"}'),
    ]

    end = events[-1]
    assert isinstance(end, StreamEndEvent)
    assert end.finish_reason == "tool_calls"
    assert end.message.provider == "openai-completions"
    assert end.message.model == "test-model"
    assert end.message.response_id == "chatcmpl-1"
    assert end.message.create_timestamp == 1700000000
    assert end.message.finish_reason == "tool_calls"
    assert end.message.usage == Usage(input=12, output=8, total_tokens=20)
    assert end.message.content == [
        ThinkingContent(thinking="先想"),
        TextContent(text="我来查一下"),
        ToolCall(id="call-1", name="weather", arguments='{"city": "北京"}'),
        ToolCall(id="call-2", name="time", arguments='{"tz": "UTC"}'),
    ]


def test_duplicate_tool_call_id_is_deduplicated_end_to_end() -> None:
    events = _stream_events(
        [
            _tool_chunk(0, id="call-1", name="add", arguments='{"a":'),
            _tool_chunk(0, id="call-1", arguments='1, "b": 2}'),
            _chunk(finish_reason="tool_calls"),
        ]
    )

    assert [event.type for event in events].count("tool_call_start") == 1
    end = events[-1]
    assert isinstance(end, StreamEndEvent)
    assert end.message.content == [
        ToolCall(id="call-1", name="add", arguments='{"a":1, "b": 2}'),
    ]


def test_tool_call_and_tool_result_multi_turn_round_trip_end_to_end() -> None:
    requests: list[dict[str, Any]] = []
    first_body = _sse(
        [
            _tool_chunk(0, id="call-1", name="add", arguments='{"a": 1,'),
            _tool_chunk(0, arguments=' "b": 2}'),
            _chunk(finish_reason="tool_calls"),
        ]
    )
    second_body = _sse([_chunk(content="等于 3"), _chunk(finish_reason="stop")])

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        body = first_body if len(requests) == 1 else second_body
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    async def scenario() -> tuple[AssistantMessage, list[AssistantMessage]]:
        http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        client = AsyncOpenAI(
            api_key="test-key",
            base_url="https://example.test/v1",
            http_client=http_client,
        )
        try:
            model = OpenAICompletionsModel("test-model", client=client)
            context = Context(
                messages=[UserMessage(content="1 加 2 等于几")],
                tools=[_tool_definition()],
            )
            first_events = await _collect(model, context)
            first_end = first_events[-1]
            assert isinstance(first_end, StreamEndEvent)

            context.messages.append(first_end.message)
            context.messages.append(
                ToolResultMessage(
                    id="call-1",
                    name="add",
                    content=[TextContent(text="3")],
                )
            )
            second_events = await _collect(model, context)
            second_end = second_events[-1]
            assert isinstance(second_end, StreamEndEvent)
            return first_end.message, [first_end.message, second_end.message]
        finally:
            await client.close()

    first_message, _ = _run(scenario())

    assert first_message.finish_reason == "tool_calls"
    assert first_message.content == [
        ToolCall(id="call-1", name="add", arguments='{"a": 1, "b": 2}'),
    ]
    assert len(requests) == 2
    assert requests[0]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "add",
                "description": "计算两个整数之和",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                    "required": ["a", "b"],
                },
            },
        }
    ]
    assert requests[1]["messages"] == [
        {"role": "user", "content": "1 加 2 等于几"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "add", "arguments": '{"a": 1, "b": 2}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "3"},
    ]


def test_openai_compat_defaults_and_immutability() -> None:
    compat = OpenAICompat()

    assert compat.reasoning_field == "reasoning_content"
    with pytest.raises(ValidationError):
        compat.reasoning_field = None  # type: ignore[misc]


@pytest.mark.parametrize("field", ["", "   ", "role", "content", "tool_calls"])
def test_openai_compat_rejects_invalid_reasoning_field(field: str) -> None:
    with pytest.raises(ValidationError):
        OpenAICompat(reasoning_field=field)


def test_custom_reasoning_field_serializes_thinking() -> None:
    messages = _request_messages(
        _thinking_history(), compat=OpenAICompat(reasoning_field="reasoning")
    )

    assistant = messages[-1]
    assert assistant == {"role": "assistant", "content": "答", "reasoning": "先想"}
    assert "reasoning_content" not in assistant


def test_default_compat_serializes_thinking_as_reasoning_content() -> None:
    messages = _request_messages(_thinking_history())

    assert messages[-1] == {"role": "assistant", "content": "答", "reasoning_content": "先想"}


def test_disabled_reasoning_field_omits_thinking() -> None:
    messages = _request_messages(_thinking_history(), compat=OpenAICompat(reasoning_field=None))

    assistant = messages[-1]
    assert assistant == {"role": "assistant", "content": "答"}
    assert "reasoning_content" not in assistant
    assert "reasoning" not in assistant


def test_empty_thinking_omits_reasoning_field() -> None:
    context = Context(
        messages=[
            UserMessage(content="问"),
            _assistant_message(ThinkingContent(thinking=""), TextContent(text="答")),
        ]
    )

    messages = _request_messages(context)

    assert messages[-1] == {"role": "assistant", "content": "答"}


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_stream_parses_reasoning_fields(field: str) -> None:
    events = _stream_events(
        [
            _chunk(delta_extra={field: "先"}),
            _chunk(delta_extra={field: "想"}),
            _chunk(finish_reason="stop"),
        ]
    )

    assert [event.type for event in events] == [
        "stream_start",
        "thinking_start",
        "thinking_delta",
        "thinking_delta",
        "thinking_end",
        "stream_end",
    ]
    assert events[2].delta == "先"
    assert events[3].delta == "想"
    assert events[4].content == "先想"
    end = events[-1]
    assert isinstance(end, StreamEndEvent)
    assert end.message.content == [ThinkingContent(thinking="先想")]


def test_empty_heartbeat_chunks_do_not_close_thinking_block() -> None:
    events = _stream_events(
        [
            _chunk(delta_extra={"reasoning_content": "第一段"}),
            _chunk(),
            _chunk(delta_extra={"reasoning_content": "", "content": ""}),
            _chunk(delta_extra={"reasoning_content": "第二段"}),
            _chunk(finish_reason="stop"),
        ]
    )

    assert [event.type for event in events] == [
        "stream_start",
        "thinking_start",
        "thinking_delta",
        "thinking_delta",
        "thinking_end",
        "stream_end",
    ]
    assert events[2].delta == "第一段"
    assert events[3].delta == "第二段"
    assert events[4].content == "第一段第二段"
    end = events[-1]
    assert isinstance(end, StreamEndEvent)
    assert end.message.content == [ThinkingContent(thinking="第一段第二段")]


def test_thinking_switches_to_text_with_thinking_end_before_text_start() -> None:
    events = _stream_events(
        [
            _chunk(delta_extra={"reasoning_content": "先想"}),
            _chunk(content="答"),
            _chunk(finish_reason="stop"),
        ]
    )

    assert [event.type for event in events] == [
        "stream_start",
        "thinking_start",
        "thinking_delta",
        "thinking_end",
        "text_start",
        "text_delta",
        "text_end",
        "stream_end",
    ]
    assert events[3].content == "先想"
    assert events[5].delta == "答"
    end = events[-1]
    assert isinstance(end, StreamEndEvent)
    assert end.message.content == [
        ThinkingContent(thinking="先想"),
        TextContent(text="答"),
    ]


def test_request_body_and_text_stream_end_to_end() -> None:
    requests: list[dict[str, Any]] = []

    async def scenario() -> tuple[list[AssistantMessageEvent], list[dict[str, Any]]]:
        chunks = [
            _chunk(content="你", delta_extra={"role": "assistant"}),
            _chunk(content="好"),
            _chunk(finish_reason="stop"),
            # 尾随 usage 汇总块可以只带 choices 与 usage，不覆盖已收到的元数据。
            {
                "object": "chat.completion.chunk",
                "choices": [],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        ]
        client = _client_for(chunks, requests)
        try:
            model = OpenAICompletionsModel("test-model", client=client)
            context = Context(
                system_prompt="你是助手",
                messages=[UserMessage(content="打个招呼"), _assistant_text("你好")],
            )
            options = ModelOptions(
                temperature=0.5,
                max_tokens=128,
                top_p=0.9,
                stop=["停"],
                timeout=5.0,
                include_usage=True,
                extra={"extra_body": {"top_k": 5}},
            )
            events = await _collect(model, context, options)
        finally:
            await client.close()

        assert len(requests) == 1
        body = requests[0]
        assert body["model"] == "test-model"
        assert body["stream"] is True
        assert body["messages"] == [
            {"role": "system", "content": "你是助手"},
            {"role": "user", "content": "打个招呼"},
            {"role": "assistant", "content": "你好"},
        ]
        assert body["temperature"] == 0.5
        assert body["max_tokens"] == 128
        assert body["top_p"] == 0.9
        assert body["stop"] == ["停"]
        assert body["stream_options"] == {"include_usage": True}
        assert body["top_k"] == 5
        assert "tools" not in body
        assert "timeout" not in body
        return events, requests

    events, _ = _run(scenario())

    assert [event.type for event in events] == [
        "stream_start",
        "text_start",
        "text_delta",
        "text_delta",
        "text_end",
        "stream_end",
    ]
    for event in events[:-1]:
        assert not hasattr(event, "portion")

    assert events[2].delta == "你"
    assert events[3].delta == "好"
    assert events[4].content == "你好"

    end = events[-1]
    assert isinstance(end, StreamEndEvent)
    assert end.finish_reason == "stop"
    message = end.message
    assert message.provider == "openai-completions"
    assert message.model == "test-model"
    assert message.response_id == "chatcmpl-1"
    assert message.create_timestamp == 1700000000
    assert message.finish_reason == "stop"
    assert message.usage == Usage(input=10, output=5, total_tokens=15)
    assert [block.type for block in message.content] == ["text"]
    assert isinstance(message.content[0], TextContent)
    assert message.content[0].text == "你好"


@pytest.mark.parametrize(
    ("include_usage", "expected"),
    [(True, {"include_usage": True}), (False, {"include_usage": False}), (None, None)],
)
def test_include_usage_maps_to_stream_options(
    include_usage: bool | None, expected: dict[str, bool] | None
) -> None:
    requests: list[dict[str, Any]] = []

    async def scenario() -> None:
        client = _client_for([_chunk(content="ok"), _chunk(finish_reason="stop")], requests)
        try:
            model = OpenAICompletionsModel("test-model", client=client)
            await _collect(
                model,
                Context(messages=[UserMessage(content="hi")]),
                ModelOptions(include_usage=include_usage),
            )
        finally:
            await client.close()

    _run(scenario())

    if expected is None:
        assert "stream_options" not in requests[0]
    else:
        assert requests[0]["stream_options"] == expected


@pytest.mark.parametrize("field", ["model", "messages", "tools", "stream"])
@pytest.mark.parametrize("extra_body", [False, True])
def test_extra_cannot_override_managed_fields(field: str, extra_body: bool) -> None:
    requests: list[dict[str, Any]] = []
    extra = {"extra_body": {field: "override"}} if extra_body else {field: "override"}

    async def scenario() -> None:
        client = _client_for([_chunk(content="ok"), _chunk(finish_reason="stop")], requests)
        try:
            model = OpenAICompletionsModel("test-model", client=client)
            await _collect(
                model,
                Context(messages=[UserMessage(content="hi")]),
                ModelOptions(extra=extra),
            )
        finally:
            await client.close()

    with pytest.raises(ValueError, match=field):
        _run(scenario())
    assert requests == []


@pytest.mark.parametrize("invalid_n", [0, 2, 1.0, "1", True])
@pytest.mark.parametrize("extra_body", [False, True])
def test_extra_rejects_invalid_n(invalid_n: Any, extra_body: bool) -> None:
    requests: list[dict[str, Any]] = []
    extra = {"extra_body": {"n": invalid_n}} if extra_body else {"n": invalid_n}

    async def scenario() -> None:
        client = _client_for([_chunk(content="ok"), _chunk(finish_reason="stop")], requests)
        try:
            model = OpenAICompletionsModel("test-model", client=client)
            await _collect(
                model,
                Context(messages=[UserMessage(content="hi")]),
                ModelOptions(extra=extra),
            )
        finally:
            await client.close()

    with pytest.raises(ValueError, match="n=1"):
        _run(scenario())
    assert requests == []


def test_extra_n_one_and_seed_are_forwarded() -> None:
    requests: list[dict[str, Any]] = []

    async def scenario() -> None:
        client = _client_for([_chunk(content="ok"), _chunk(finish_reason="stop")], requests)
        try:
            model = OpenAICompletionsModel("test-model", client=client)
            await _collect(
                model,
                Context(messages=[UserMessage(content="hi")]),
                ModelOptions(extra={"n": 1, "seed": 42}),
            )
        finally:
            await client.close()

    _run(scenario())

    assert requests[0]["n"] == 1
    assert requests[0]["seed"] == 42


def test_unknown_finish_reason_is_normalized() -> None:
    requests: list[dict[str, Any]] = []

    async def scenario() -> list[AssistantMessageEvent]:
        client = _client_for(
            [_chunk(content="hi"), _chunk(finish_reason="some_new_reason")], requests
        )
        try:
            model = OpenAICompletionsModel("test-model", client=client)
            return await _collect(model, Context(messages=[UserMessage(content="hi")]))
        finally:
            await client.close()

    events = _run(scenario())
    end = events[-1]

    assert isinstance(end, StreamEndEvent)
    assert end.finish_reason == "unknown"
    assert end.message.finish_reason == "unknown"


def test_missing_finish_reason_raises_without_stream_end() -> None:
    requests: list[dict[str, Any]] = []
    events: list[AssistantMessageEvent] = []

    async def scenario() -> None:
        client = _client_for([_chunk(content="partial")], requests)
        try:
            model = OpenAICompletionsModel("test-model", client=client)
            async for event in model.stream_invoke(Context(messages=[UserMessage(content="hi")])):
                events.append(event)
        finally:
            await client.close()

    with pytest.raises(RuntimeError, match="缺少结束原因"):
        _run(scenario())

    assert events, "应在失败前已产出部分流式事件"
    assert not any(isinstance(event, StreamEndEvent) for event in events)


class _TrackingByteStream(httpx.AsyncByteStream):
    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self.closed = False

    async def __aiter__(self) -> Any:
        for line in self._payload.splitlines(keepends=True):
            yield line
            await asyncio.sleep(0)

    async def aclose(self) -> None:
        self.closed = True


def test_aclosing_aborts_stream_and_keeps_model_usable() -> None:
    requests: list[dict[str, Any]] = []
    tracking_streams: list[_TrackingByteStream] = []

    long_chunks = _sse(
        [
            _chunk(content="第一段"),
            _chunk(content="第二段"),
            _chunk(finish_reason="stop"),
        ]
    )
    short_chunks = _sse([_chunk(content="继续"), _chunk(finish_reason="stop")])

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        payload = long_chunks if len(requests) == 1 else short_chunks
        stream = _TrackingByteStream(payload)
        tracking_streams.append(stream)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=stream,
        )

    async def scenario() -> list[AssistantMessageEvent]:
        http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        client = AsyncOpenAI(
            api_key="test-key",
            base_url="https://example.test/v1",
            http_client=http_client,
        )
        try:
            model = OpenAICompletionsModel("test-model", client=client)
            context = Context(messages=[UserMessage(content="hi")])
            async with aclosing(model.stream_invoke(context)) as stream:
                async for event in stream:
                    if event.type == "text_delta":
                        break
            assert tracking_streams[0].closed
            assert not client.is_closed()

            return await _collect(model, context)
        finally:
            await client.close()

    events = _run(scenario())

    assert len(requests) == 2
    assert isinstance(events[-1], StreamEndEvent)
    assert events[-1].message.provider == "openai-completions"


def test_external_client_is_not_closed_by_model() -> None:
    async def scenario() -> bool:
        client = _client_for([], [])
        model = OpenAICompletionsModel("test-model", client=client)

        await model.close()

        return client.is_closed()

    assert _run(scenario()) is False


def test_internal_client_is_closed_by_model() -> None:
    async def scenario() -> tuple[bool, bool]:
        model = OpenAICompletionsModel("test-model", "test-key")
        client = model.client
        before = client.is_closed()
        await model.close()
        return before, client.is_closed()

    before, after = _run(scenario())
    assert before is False
    assert after is True


def test_async_context_manager_closes_only_internal_client() -> None:
    async def scenario() -> tuple[bool, bool]:
        external = _client_for([], [])
        external_model = OpenAICompletionsModel("test-model", client=external)
        async with external_model:
            pass

        internal_model = OpenAICompletionsModel("test-model", "test-key")
        internal_client = internal_model.client
        async with internal_model:
            pass

        result = (external.is_closed(), internal_client.is_closed())
        await external.close()
        return result

    external_closed, internal_closed = _run(scenario())
    assert external_closed is False
    assert internal_closed is True
