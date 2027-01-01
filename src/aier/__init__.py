"""Aier：从零实现的轻量 Agent 框架。

公开面只包含构造 Agent 所需的东西：

- `Agent` / `AgentTool` / `MaxIterationsError`
- `get_model` 与 `Context`（配置模型、查看上下文类型）
- 消息与事件类型
"""

from .agent import Agent, AgentEvent, AgentTool, MaxIterationsError, RunEndEvent, ToolResultEvent
from .ai import Context, Model, ModelOptions, ToolDefinition, UserMessage, get_model
from .ai.types import (
    AssistantMessage,
    Message,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResultMessage,
    Usage,
)

__all__ = [
    "Agent",
    "AgentEvent",
    "AgentTool",
    "AssistantMessage",
    "Context",
    "MaxIterationsError",
    "Message",
    "Model",
    "ModelOptions",
    "RunEndEvent",
    "TextContent",
    "ThinkingContent",
    "ToolCall",
    "ToolDefinition",
    "ToolResultEvent",
    "ToolResultMessage",
    "Usage",
    "UserMessage",
    "get_model",
]
