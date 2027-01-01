from collections.abc import Sequence
from typing import Any, assert_never

from openai.types.chat.chat_completion_chunk import ChoiceDelta, ChoiceDeltaToolCall

from ...tool import ToolDefinition
from ...types import (
    AssistantMessage,
    Context,
    FinishReason,
    Message,
    ModelOptions,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)
from .compat import DEFAULT_OPENAI_COMPAT, OpenAICompat

#: 由框架托管、不允许通过 `extra` / `extra_body` 覆盖的请求字段。
_MANAGED_FIELDS = frozenset({"model", "messages", "tools", "stream"})

#: 通用调用选项映射出的请求字段；与 `extra` 同时指定时视为冲突。
_GENERIC_FIELDS = frozenset(
    {"temperature", "max_tokens", "top_p", "stop", "timeout", "stream_options"}
)

#: 入站思考增量兼容的生态扩展字段，按优先级排列。
_REASONING_FIELDS = ("reasoning_content", "reasoning")


def build_request(
    model_name: str,
    context: Context,
    options: ModelOptions | None = None,
    *,
    compat: OpenAICompat = DEFAULT_OPENAI_COMPAT,
) -> dict[str, Any]:
    """纯函数出站编解码：将领域上下文与 Model Options 转成 OpenAI Chat Completions 请求参数。"""
    messages: list[dict[str, Any]] = []
    if context.system_prompt:
        messages.append({"role": "system", "content": context.system_prompt})
    messages.extend(_serialize_messages(context.messages, compat))

    params: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "stream": True,
    }

    # Context.tools 默认为 None，未注册工具时不应把 tools 传给 API。
    if context.tools:
        params["tools"] = _serialize_tools(context.tools)

    if options is not None:
        generic = _serialize_generic_options(options)
        params.update(generic)
        _apply_extra(params, options.extra, applied_generic=set(generic))

    return params


def _serialize_generic_options(options: ModelOptions) -> dict[str, Any]:
    generic: dict[str, Any] = {}
    if options.temperature is not None:
        generic["temperature"] = options.temperature
    if options.max_tokens is not None:
        generic["max_tokens"] = options.max_tokens
    if options.top_p is not None:
        generic["top_p"] = options.top_p
    if options.stop is not None:
        generic["stop"] = options.stop
    if options.timeout is not None:
        generic["timeout"] = options.timeout
    if options.include_usage is not None:
        generic["stream_options"] = {"include_usage": options.include_usage}
    return generic


def _apply_extra(
    params: dict[str, Any], extra: dict[str, Any], *, applied_generic: set[str]
) -> None:
    if not extra:
        return

    nested = extra.get("extra_body")
    if nested is not None and not isinstance(nested, dict):
        raise ValueError("extra_body 必须是 dict")

    scopes: list[dict[str, Any]] = [extra]
    if isinstance(nested, dict):
        scopes.append(nested)

    for scope in scopes:
        conflicts = _MANAGED_FIELDS.intersection(scope)
        if conflicts:
            raise ValueError(f"不可覆盖框架托管字段: {', '.join(sorted(conflicts))}")
        if "n" in scope and (type(scope["n"]) is not int or scope["n"] != 1):
            raise ValueError("仅支持 n=1")
        generic_conflicts = _GENERIC_FIELDS.intersection(scope).intersection(applied_generic)
        if generic_conflicts:
            raise ValueError(
                f"extra 不可覆盖已设置的调用选项: {', '.join(sorted(generic_conflicts))}"
            )

    params.update(extra)


def _serialize_messages(messages: Sequence[Message], compat: OpenAICompat) -> list[dict[str, Any]]:
    return [_serialize_message(message, compat) for message in messages]


def _serialize_message(message: Message, compat: OpenAICompat) -> dict[str, Any]:
    match message:
        case UserMessage():
            return {"role": "user", "content": message.content}
        case AssistantMessage():
            return _serialize_assistant_message(message, compat)
        case ToolResultMessage():
            return {
                "role": "tool",
                "tool_call_id": message.id,
                "content": "".join(block.text for block in message.content),
            }
        case _:
            assert_never(message)


def _serialize_assistant_message(message: AssistantMessage, compat: OpenAICompat) -> dict[str, Any]:
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    calls: list[dict[str, Any]] = []

    for block in message.content:
        match block:
            case TextContent():
                text_parts.append(block.text)
            case ThinkingContent():
                thinking_parts.append(block.thinking)
            case ToolCall():
                calls.append(
                    {
                        "id": block.id,
                        "type": "function",
                        "function": {"name": block.name, "arguments": block.arguments},
                    }
                )
            case _:
                assert_never(block)

    converted: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) or None}

    thinking = "".join(thinking_parts)
    if compat.reasoning_field is not None and thinking:
        converted[compat.reasoning_field] = thinking

    if calls:
        converted["tool_calls"] = calls

    return converted


def _serialize_tools(tools: Sequence[ToolDefinition]) -> list[dict[str, Any]]:
    """将协议无关的 Tool Definition 转为 OpenAI function 工具结构。"""
    serialized: list[dict[str, Any]] = []
    for tool in tools:
        function: dict[str, Any] = {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        }
        if tool.strict is not None:
            function["strict"] = tool.strict
        serialized.append({"type": "function", "function": function})
    return serialized


def parse_finish_reason(reason: str | None) -> FinishReason | None:
    """将 OpenAI 的结束原因规范化为领域枚举；未知非空值归为 unknown。"""
    match reason:
        case None | "":
            return None
        case "stop" | "tool_calls" | "length" | "content_filter":
            return reason
        case _:
            return "unknown"


def extract_reasoning_delta(delta: ChoiceDelta) -> str:
    """纯函数抽取思考增量：兼容 reasoning_content 与 reasoning 两种扩展字段。"""
    for field in _REASONING_FIELDS:
        value: Any = getattr(delta, field, None)
        if isinstance(value, str) and value:
            return value
    return ""


def extract_tool_call_delta(tool_call: ChoiceDeltaToolCall) -> tuple[str, str]:
    """纯函数抽取工具调用增量的名称与参数片段。"""
    function = tool_call.function
    if function is None:
        return "", ""
    return function.name or "", function.arguments or ""
