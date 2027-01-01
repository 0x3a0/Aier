from collections.abc import AsyncGenerator
from typing import cast, override

from openai import AsyncOpenAI, AsyncStream
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice

from ...model import Model, ModelOptions
from ...stream import AssistantStreamAccumulator
from ...types import AssistantMessageEvent, Context, Usage
from .codec import (
    build_request,
    extract_reasoning_delta,
    extract_tool_call_delta,
    parse_finish_reason,
)
from .compat import DEFAULT_OPENAI_COMPAT, OpenAICompat


class OpenAICompletionsModel(Model):
    """OpenAI Chat Completions 协议的薄客户端模型壳。

    出站请求编解码与增量流状态机分别由 `codec.build_request` 与
    `AssistantStreamAccumulator` 承担；本类只负责持有客户端、发起流式请求并
    把 SDK chunk 抽取后喂给状态机。
    """

    def __init__(
        self,
        model_name: str,
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        client: AsyncOpenAI | None = None,
        compat: OpenAICompat | None = None,
    ) -> None:
        if not model_name:
            raise ValueError("model_name 不可为空：请指定要使用的模型名")

        self._model_name = model_name
        self._compat: OpenAICompat = compat if compat is not None else DEFAULT_OPENAI_COMPAT
        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            if not api_key:
                raise ValueError("api_key 不可为空：请提供 API 密钥或注入 client")
            # base_url 必须传 None 而不是空字符串：空字符串会被 SDK 保留，
            # 导致请求地址缺少主机，只有 None 才会回退到官方地址。
            self._client = AsyncOpenAI(api_key=api_key, base_url=base_url or None)
            self._owns_client = True

    @property
    @override
    def model_name(self) -> str:
        return self._model_name

    @property
    @override
    def provider(self) -> str:
        return "openai-completions"

    @property
    def client(self) -> AsyncOpenAI:
        """底层 SDK 客户端；外部注入时归调用方所有，不由模型关闭。"""
        return self._client

    @override
    async def close(self) -> None:
        if self._owns_client:
            await self._client.close()

    @override
    async def stream_invoke(
        self, context: Context, options: ModelOptions | None = None
    ) -> AsyncGenerator[AssistantMessageEvent]:
        params = build_request(self._model_name, context, options, compat=self._compat)
        stream = cast(
            AsyncStream[ChatCompletionChunk],
            await self._client.chat.completions.create(**params),
        )

        accumulator = AssistantStreamAccumulator(provider=self.provider, model=self._model_name)
        async with stream:
            yield accumulator.start()
            async for chunk in stream:
                # 尾随的 usage 汇总块可能缺少元数据，不能覆盖之前的有效值。
                accumulator.set_metadata(
                    response_id=chunk.id,
                    create_timestamp=chunk.created,
                )

                choice: Choice | None = chunk.choices[0] if chunk.choices else None
                delta = choice.delta if choice is not None else None
                if delta is not None:
                    reasoning = extract_reasoning_delta(delta)
                    if reasoning:
                        for event in accumulator.append_thinking(reasoning):
                            yield event
                    if delta.content:
                        for event in accumulator.append_text(delta.content):
                            yield event
                    if delta.tool_calls:
                        for call in delta.tool_calls:
                            name, arguments = extract_tool_call_delta(call)
                            for event in accumulator.append_tool_call(
                                call.index,
                                id=call.id or "",
                                name=name,
                                arguments=arguments,
                            ):
                                yield event

                raw_finish_reason = choice.finish_reason if choice is not None else None
                finish_reason = parse_finish_reason(raw_finish_reason)
                if finish_reason is not None:
                    for event in accumulator.on_finish_reason(finish_reason):
                        yield event

                if chunk.usage is not None:
                    accumulator.set_usage(
                        Usage(
                            input=chunk.usage.prompt_tokens,
                            output=chunk.usage.completion_tokens,
                            total_tokens=chunk.usage.total_tokens,
                        )
                    )

        yield accumulator.finalize()
