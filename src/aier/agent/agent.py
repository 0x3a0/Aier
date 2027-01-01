import json
from collections.abc import AsyncGenerator, Sequence

from pydantic import ValidationError

from ..ai import Model, ModelOptions
from ..ai.tool import ToolDefinition
from ..ai.types import (
    AssistantMessage,
    Context,
    Message,
    TextContent,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)
from .errors import MaxIterationsError
from .events import AgentEvent, RunEndEvent, ToolResultEvent
from .tool import AgentTool

#: 默认迭代上限，按模型请求次数计。10 次够跑「读几个文件再总结」，又不至于让死循环烧掉几十次请求。
DEFAULT_MAX_ITERATIONS = 10

#: 单条工具结果的默认字符上限，防止一次 read 把上下文打爆。
DEFAULT_MAX_TOOL_RESULT_CHARS = 20_000


class Agent:
    """持有模型、工具与对话历史的运行单元。

    模型负责选择工具；Agent 负责执行工具、回填结果并推进循环。
    历史跨 `run` 累积，由 Agent 持有；AI 层不追加、不修改历史。
    """

    def __init__(
        self,
        model: Model,
        *,
        tools: Sequence[AgentTool] | None = None,
        system_prompt: str | None = None,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        max_tool_result_chars: int = DEFAULT_MAX_TOOL_RESULT_CHARS,
        model_options: ModelOptions | None = None,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations 至少为 1")
        if max_tool_result_chars < 1:
            raise ValueError("max_tool_result_chars 至少为 1")

        self.model = model
        self.model_options = model_options
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations
        self.max_tool_result_chars = max_tool_result_chars
        self._tools = _build_registry(tools or ())
        self._messages: list[Message] = []

    @property
    def history(self) -> tuple[Message, ...]:
        """只读的对话历史，包含模型消息与工具结果。"""
        return tuple(self._messages)

    def reset(self) -> None:
        """清空对话历史；模型、工具与配置保持不变。"""
        self._messages.clear()

    async def run(self, user_input: str) -> AsyncGenerator[AgentEvent]:
        """执行一次运行。

        顺序产出 AI 层事件、工具结果事件与运行结束事件。达到迭代上限时抛出
        `MaxIterationsError`，此时不会产出 `run_end`。
        """
        self._messages.append(UserMessage(content=user_input))
        iterations = 0
        last_message: AssistantMessage | None = None

        while True:
            if iterations >= self.max_iterations:
                raise MaxIterationsError(iterations, last_message)

            iterations += 1
            last_message = None
            tool_calls: list[ToolCall] = []

            # 每次请求都基于当前完整历史重建上下文，AI 层只读取不修改。
            context = self._build_context()
            async for event in self.model.stream_invoke(context, self.model_options):
                yield event
                if event.type == "tool_call_end":
                    tool_calls.append(event.tool_call)
                elif event.type == "stream_end":
                    last_message = event.message

            if last_message is None:
                raise RuntimeError("模型响应缺少结束事件")

            self._messages.append(last_message)
            if last_message.finish_reason != "tool_calls":
                yield RunEndEvent(final_message=last_message, iterations=iterations)
                return
            if not tool_calls:
                raise RuntimeError("模型结束原因为 tool_calls，但没有返回工具调用")

            for call in tool_calls:
                text, success = await self._execute(call)
                text = self._truncate(text)
                self._messages.append(
                    ToolResultMessage(id=call.id, name=call.name, content=[TextContent(text=text)])
                )
                yield ToolResultEvent(
                    tool_call_id=call.id,
                    name=call.name,
                    content=text,
                    success=success,
                )

    def _build_context(self) -> Context:
        tools: list[ToolDefinition] | None = (
            [tool.to_definition() for tool in self._tools.values()] if self._tools else None
        )
        return Context(system_prompt=self.system_prompt, messages=self._messages, tools=tools)

    async def _execute(self, call: ToolCall) -> tuple[str, bool]:
        """执行一次工具调用，返回结果文本与是否成功；失败不抛出，交给模型自行修正。"""
        tool = self._tools.get(call.name)
        if tool is None:
            available = "、".join(self._tools) or "无"
            return f"未知工具：{call.name}；可用工具：{available}", False

        try:
            payload = json.loads(call.arguments or "{}")
        except json.JSONDecodeError as exc:
            return f"工具参数不是合法 JSON：{exc.msg}（位置 {exc.pos}）", False
        if not isinstance(payload, dict):
            return "工具参数必须是 JSON 对象", False

        try:
            args = tool.args_model.model_validate(payload)
        except ValidationError as exc:
            return f"工具参数校验失败：{exc}", False

        try:
            return await tool.handler(args), True
        except Exception as exc:
            return f"工具执行失败：{type(exc).__name__}: {exc}", False

    def _truncate(self, text: str) -> str:
        if len(text) <= self.max_tool_result_chars:
            return text
        return f"{text[: self.max_tool_result_chars]}\n…（已截断，原始长度 {len(text)} 字符）"


def _build_registry(tools: Sequence[AgentTool]) -> dict[str, AgentTool]:
    registry: dict[str, AgentTool] = {}
    for tool in tools:
        if tool.name in registry:
            raise ValueError(f"工具名重复：{tool.name}")
        registry[tool.name] = tool
    return registry
