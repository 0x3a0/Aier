from collections.abc import AsyncGenerator, Sequence
from typing import Any, cast, override

from openai import AsyncOpenAI, AsyncStream
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import (
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
)

from ..tool import ToolSchema
from ..types import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    FinishReason,
    Message,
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
    UserMessage,
)
from .base import LLMModel

RequestParams = dict[str, Any]


class OpenAIModel(LLMModel):
    model_name: str
    client: AsyncOpenAI

    def __init__(self, model_name: str, api_key: str, base_url: str | None) -> None:
        self.model_name = model_name
        self.client = self._create_client(api_key, base_url)

    def _create_client(self, api_key: str, base_url: str | None) -> AsyncOpenAI:
        # base_url 必须传 None 而不是空字符串：空字符串会被 SDK 保留，
        # 导致请求地址缺少主机，只有 None 才会回退到官方地址。
        return AsyncOpenAI(api_key=api_key, base_url=base_url)

    @override
    async def close(self) -> None:
        await self.client.close()

    def _transform_messages(self, messages: Sequence[Message]) -> list[dict[str, Any]]:
        """将输入的上下文转换成标准的 OpenAI 格式"""
        transformed_messages: list[dict[str, Any]] = []
        for msg in messages:
            if isinstance(msg, UserMessage):
                transformed_messages.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AssistantMessage):
                text = "".join(
                    block.text for block in msg.content if isinstance(block, TextContent)
                )
                converted: dict[str, Any] = {"role": "assistant", "content": text or None}
                thinking = "".join(
                    block.thinking for block in msg.content if isinstance(block, ThinkingContent)
                )
                if thinking:
                    converted["reasoning_content"] = thinking
                calls = [
                    {
                        "id": block.id,
                        "type": "function",
                        "function": {"name": block.name, "arguments": block.arguments},
                    }
                    for block in msg.content
                    if isinstance(block, ToolCall)
                ]
                if calls:
                    converted["tool_calls"] = calls
                transformed_messages.append(converted)
            else:
                transformed_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.id,
                        "content": "".join(block.text for block in msg.content),
                    }
                )
        return transformed_messages

    @override
    def _convert_tools(self, tools: list[ToolSchema]) -> list[dict[str, Any]]:
        """校验支持的工具种类，保留调用方的完整 schema。"""
        if any(tool.get("type") != "function" for tool in tools):
            raise ValueError("目前仅支持 function 工具")
        return tools

    def _build_params(self, context: Context, kwargs: dict[str, Any]) -> RequestParams:
        """构建 OpenAI 的请求参数"""
        protected = {"model", "messages", "tools", "stream"}
        for options in (kwargs, kwargs.get("extra_body") or {}):
            conflicts = protected.intersection(options)
            if conflicts:
                raise ValueError(f"不可覆盖固定请求字段: {', '.join(sorted(conflicts))}")
            if "n" in options and (type(options["n"]) is not int or options["n"] != 1):
                raise ValueError("仅支持 n=1")
        messages: list[dict[str, Any]] = []
        if context.system_prompt:
            messages.append({"role": "system", "content": context.system_prompt})
        messages.extend(self._transform_messages(context.messages))

        params: RequestParams = {"model": self.model_name, "messages": messages, "stream": True}

        # Context.tools 默认为 None，未注册工具时不应把 tools 传给 API
        if context.tools:
            params["tools"] = self._convert_tools(context.tools)

        params.update(kwargs)
        return params

    @override
    async def stream_invoke(
        self, context: Context, **kwargs: Any
    ) -> AsyncGenerator[AssistantMessageEvent]:
        """流式输出"""
        llm_output = AssistantMessage(
            role="assistant",
            content=[],
            model=self.model_name,
            response_id="",
            usage=None,
            finish_reason=None,
            create_timestamp=0,
        )

        params = self._build_params(context, kwargs)
        stream = cast(
            AsyncStream[ChatCompletionChunk], await self.client.chat.completions.create(**params)
        )

        thinking_block: ThinkingContent | None = None
        text_block: TextContent | None = None
        tool_call_blocks: dict[int, ToolCall] = {}

        async with stream:
            yield StreamStartEvent(portion=llm_output)
            async for chunk in stream:
                # usage 汇总块可能缺少元数据，不能覆盖之前的有效值。
                if chunk.id is not None:  # pyright: ignore[reportUnnecessaryComparison]
                    llm_output.response_id = chunk.id

                if chunk.created is not None:  # pyright: ignore[reportUnnecessaryComparison]
                    llm_output.create_timestamp = chunk.created

                # usage 汇总块的 choices 可以为空。
                choice: Choice | None = chunk.choices[0] if chunk.choices else None
                delta = choice.delta if choice is not None else None
                finish_reason = _parse_finish_reason(choice)
                if finish_reason is not None:
                    # 后续 usage 汇总块不再携带结束原因。
                    llm_output.finish_reason = finish_reason

                events, thinking_block, text_block, tool_call_blocks = self._chunk_events(
                    llm_output, delta, thinking_block, text_block, tool_call_blocks, finish_reason
                )
                for event in events:
                    yield event

                if chunk.usage is not None:
                    llm_output.usage = Usage(
                        input=chunk.usage.prompt_tokens,
                        output=chunk.usage.completion_tokens,
                        total_tokens=chunk.usage.total_tokens,
                    )

        # 缺少结束原因表示响应不完整，不能将其伪装成正常结束。
        if llm_output.finish_reason is None:
            raise RuntimeError("模型响应流缺少结束原因")
        yield StreamEndEvent(finish_reason=llm_output.finish_reason, portion=llm_output)

    def _chunk_events(
        self,
        llm_output: AssistantMessage,
        delta: ChoiceDelta | None,
        thinking_block: ThinkingContent | None,
        text_block: TextContent | None,
        tool_call_blocks: dict[int, ToolCall],
        finish_reason: FinishReason | None,
    ) -> tuple[
        list[AssistantMessageEvent],
        ThinkingContent | None,
        TextContent | None,
        dict[int, ToolCall],
    ]:
        """把一个 chunk 转成零到多个事件，并返回更新后的 block 状态"""
        events: list[AssistantMessageEvent] = []

        if delta is None:
            return events, thinking_block, text_block, tool_call_blocks

        # reasoning_content 是供应商扩展字段，运行时可能不存在
        reasoning_content = getattr(delta, "reasoning_content", None)
        if reasoning_content:
            if thinking_block is None:
                thinking_block = ThinkingContent(thinking="")
                llm_output.content.append(thinking_block)
                events.append(ThinkingStartEvent(portion=llm_output))

            thinking_block.thinking += reasoning_content
            events.append(ThinkingDeltaEvent(delta=reasoning_content, portion=llm_output))

        if (
            reasoning_content is None
            or delta.content
            or delta.tool_calls
            or finish_reason is not None
        ) and thinking_block is not None:
            events.append(ThinkingEndEvent(content=thinking_block.thinking, portion=llm_output))
            thinking_block = None

        # content 字段是否存在
        text_content = delta.content
        if text_content:
            if text_block is None:
                text_block = TextContent(text="")
                llm_output.content.append(text_block)
                events.append(TextStartEvent(portion=llm_output))

            text_block.text += text_content
            events.append(TextDeltaEvent(delta=text_content, portion=llm_output))

        # tool_calls 字段是否存在
        if delta.tool_calls:
            # tool_calls 存在时，表明 text content 内容已经生成完毕
            if text_block is not None:
                events.append(TextEndEvent(content=text_block.text, portion=llm_output))
                text_block = None

            for call in delta.tool_calls:
                if call.index not in tool_call_blocks:
                    tool_call_blocks[call.index] = ToolCall(id="", name="", arguments="")
                    llm_output.content.append(tool_call_blocks[call.index])
                    events.append(ToolCallStartEvent(index=call.index, portion=llm_output))
                block = tool_call_blocks[call.index]
                block.id += call.id or ""
                block.name += _function_name(call)
                argument_delta = _function_arguments(call)
                block.arguments += argument_delta
                if argument_delta:
                    events.append(
                        ToolCallDeltaEvent(
                            index=call.index, delta=argument_delta, portion=llm_output
                        )
                    )

        # 处理 text content 结束的情况，分为两种：1. 模型完成生成 2. 模型调用工具
        if finish_reason is not None and text_block is not None:
            events.append(TextEndEvent(content=text_block.text, portion=llm_output))
            text_block = None

        if finish_reason is not None:
            for index, block in sorted(tool_call_blocks.items()):
                events.append(ToolCallEndEvent(index=index, tool_call=block, portion=llm_output))
            tool_call_blocks.clear()

        return events, thinking_block, text_block, tool_call_blocks


def _function_name(tool_call: ChoiceDeltaToolCall) -> str:
    if tool_call.function is None or tool_call.function.name is None:
        return ""
    return tool_call.function.name


def _function_arguments(tool_call: ChoiceDeltaToolCall) -> str:
    if tool_call.function is None or tool_call.function.arguments is None:
        return ""
    return tool_call.function.arguments


def _parse_finish_reason(choice: Choice | None) -> FinishReason | None:
    reason = choice.finish_reason if choice is not None else None
    if reason in ("stop", "length", "tool_calls", "content_filter"):
        return reason
    return None
