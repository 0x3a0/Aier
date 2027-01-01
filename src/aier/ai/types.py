from collections.abc import Sequence
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from .tool import ToolDefinition

#: 模型结束生成的原因。除标准四枚举外，未知但非空的结束原因统一归为 unknown。
FinishReason = Literal["stop", "tool_calls", "length", "content_filter", "unknown"]


class TextContent(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ThinkingContent(BaseModel):
    type: Literal["thinking"] = "thinking"
    thinking: str


class ToolCall(BaseModel):
    type: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    arguments: str


class Usage(BaseModel):
    input: int
    output: int
    total_tokens: int


class UserMessage(BaseModel):
    role: Literal["user"] = "user"
    content: str


class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: list[
        TextContent | ThinkingContent | ToolCall
    ]  # LLM返回的信息会包含多种可能，例如：content、reasoning_content、tool_call 等
    provider: str | None = None
    model: str
    response_id: str
    usage: Usage | None = None
    finish_reason: FinishReason | None = None
    create_timestamp: int


class ToolResultMessage(BaseModel):
    role: Literal["tool"] = "tool"
    id: str
    name: str
    content: list[TextContent]


Message = UserMessage | AssistantMessage | ToolResultMessage


class Context(BaseModel):
    # 允许使用 Pydantic 外的类型
    model_config: ClassVar[ConfigDict] = ConfigDict(arbitrary_types_allowed=True)

    system_prompt: str | None = None
    messages: list[Message]
    tools: list[ToolDefinition] | None = None


class ModelOptions(BaseModel):
    """单次推理请求的调用选项。

    跨 Provider 通用的生成参数直接建模；协议特有的扩展参数通过 `extra` 逃生舱显式透传。
    """

    model_config = ConfigDict(frozen=True)

    temperature: float | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    stop: str | Sequence[str] | None = None
    timeout: float | None = None
    include_usage: bool | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class _Event(BaseModel):
    """流式事件的私有基类：轻量且不可变，不携带可被后续 chunk 篡改的消息引用。"""

    model_config = ConfigDict(frozen=True)


class StreamStartEvent(_Event):
    type: Literal["stream_start"] = "stream_start"


class ThinkingStartEvent(_Event):
    type: Literal["thinking_start"] = "thinking_start"


class ThinkingDeltaEvent(_Event):
    type: Literal["thinking_delta"] = "thinking_delta"
    delta: str


class ThinkingEndEvent(_Event):
    type: Literal["thinking_end"] = "thinking_end"
    content: str


class TextStartEvent(_Event):
    type: Literal["text_start"] = "text_start"


class TextDeltaEvent(_Event):
    type: Literal["text_delta"] = "text_delta"
    delta: str


class TextEndEvent(_Event):
    type: Literal["text_end"] = "text_end"
    content: str


class ToolCallStartEvent(_Event):
    type: Literal["tool_call_start"] = "tool_call_start"
    index: int


class ToolCallDeltaEvent(_Event):
    type: Literal["tool_call_delta"] = "tool_call_delta"
    index: int
    delta: str


class ToolCallEndEvent(_Event):
    type: Literal["tool_call_end"] = "tool_call_end"
    index: int
    tool_call: ToolCall


class StreamEndEvent(_Event):
    type: Literal["stream_end"] = "stream_end"
    finish_reason: FinishReason
    message: AssistantMessage


AssistantMessageEvent = (
    StreamStartEvent
    | ThinkingStartEvent
    | ThinkingDeltaEvent
    | ThinkingEndEvent
    | TextStartEvent
    | TextDeltaEvent
    | TextEndEvent
    | StreamEndEvent
    | ToolCallStartEvent
    | ToolCallDeltaEvent
    | ToolCallEndEvent
)
