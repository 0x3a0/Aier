import asyncio
import json
from collections.abc import Sequence
from contextlib import aclosing
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import ValidationError

from aier.ai import Context, ModelOptions, UserMessage
from aier.ai.providers import OpenAICompat, OpenAICompletionsModel
from aier.ai.types import (
    AssistantMessage,
    AssistantMessageEvent,
    StreamEndEvent,
    TextContent,
    ThinkingContent,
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


def _thinking_history() -> Context:
    return Context(
        messages=[
            UserMessage(content="问"),
            _assistant_message(ThinkingContent(thinking="先想"), TextContent(text="答")),
        ]
    )


def test_openai_compat_defaults_and_immutability() -> None:
    compat = OpenAICompat()

    assert compat.reasoning_field == "reasoning_content"
    with pytest.raises(ValidationError):
        compat.reasoning_field = None  # type: ignore[misc]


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
    requests: list[dict[str, Any]] = []

    async def scenario() -> list[AssistantMessageEvent]:
        chunks = [
            _chunk(delta_extra={field: "先"}),
            _chunk(delta_extra={field: "想"}),
            _chunk(finish_reason="stop"),
        ]
        client = _client_for(chunks, requests)
        try:
            model = OpenAICompletionsModel("test-model", client=client)
            return await _collect(model, Context(messages=[UserMessage(content="hi")]))
        finally:
            await client.close()

    events = _run(scenario())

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
    requests: list[dict[str, Any]] = []

    async def scenario() -> list[AssistantMessageEvent]:
        chunks = [
            _chunk(delta_extra={"reasoning_content": "第一段"}),
            _chunk(),
            _chunk(delta_extra={"reasoning_content": "", "content": ""}),
            _chunk(delta_extra={"reasoning_content": "第二段"}),
            _chunk(finish_reason="stop"),
        ]
        client = _client_for(chunks, requests)
        try:
            model = OpenAICompletionsModel("test-model", client=client)
            return await _collect(model, Context(messages=[UserMessage(content="hi")]))
        finally:
            await client.close()

    events = _run(scenario())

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
    requests: list[dict[str, Any]] = []

    async def scenario() -> list[AssistantMessageEvent]:
        chunks = [
            _chunk(delta_extra={"reasoning_content": "先想"}),
            _chunk(content="答"),
            _chunk(finish_reason="stop"),
        ]
        client = _client_for(chunks, requests)
        try:
            model = OpenAICompletionsModel("test-model", client=client)
            return await _collect(model, Context(messages=[UserMessage(content="hi")]))
        finally:
            await client.close()

    events = _run(scenario())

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
