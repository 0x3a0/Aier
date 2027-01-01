import asyncio
from collections.abc import Awaitable, Callable, Sequence

import pytest
from pydantic import BaseModel, Field

from aier import (
    Agent,
    AgentEvent,
    AgentTool,
    AssistantMessage,
    MaxIterationsError,
    ModelOptions,
    RunEndEvent,
    TextContent,
    ToolCall,
    ToolResultEvent,
    ToolResultMessage,
    UserMessage,
)
from fakes import FakeModel, assistant


class AddArgs(BaseModel):
    a: int = Field(description="第一个整数")
    b: int = Field(description="第二个整数")


def _add_tool(handler: Callable[[AddArgs], Awaitable[str]] | None = None) -> AgentTool:
    async def add(args: AddArgs) -> str:
        return str(args.a + args.b)

    return AgentTool(
        name="add",
        description="计算两个整数之和",
        args_model=AddArgs,
        handler=handler or add,
    )


def _run(agent: Agent, user_input: str) -> list[AgentEvent]:
    return asyncio.run(_collect(agent, user_input))


async def _collect(agent: Agent, user_input: str) -> list[AgentEvent]:
    return [event async for event in agent.run(user_input)]


def _run_expecting_error(agent: Agent, user_input: str) -> tuple[list[AgentEvent], BaseException]:
    return asyncio.run(_collect_expecting_error(agent, user_input))


async def _collect_expecting_error(
    agent: Agent, user_input: str
) -> tuple[list[AgentEvent], BaseException]:
    events: list[AgentEvent] = []
    try:
        async for event in agent.run(user_input):
            events.append(event)
    except BaseException as exc:
        return events, exc
    raise AssertionError("预期运行失败，但正常结束了")


def _text_of(message: AssistantMessage) -> str:
    return "".join(block.text for block in message.content if isinstance(block, TextContent))


def _results(events: Sequence[AgentEvent]) -> list[ToolResultEvent]:
    return [event for event in events if isinstance(event, ToolResultEvent)]


def test_single_turn_text_run() -> None:
    model = FakeModel([assistant(TextContent(text="你好"))])
    agent = Agent(model, system_prompt="你是助手")

    events = _run(agent, "你好")

    assert [event.type for event in events] == [
        "stream_start",
        "text_start",
        "text_delta",
        "text_end",
        "stream_end",
        "run_end",
    ]
    end = events[-1]
    assert isinstance(end, RunEndEvent)
    assert end.iterations == 1
    assert _text_of(end.final_message) == "你好"
    assert [message.role for message in agent.history] == ["user", "assistant"]
    assert isinstance(agent.history[0], UserMessage)
    # 未注册工具时上下文不带 tools，与 AI 层约定一致
    assert model.contexts[0].system_prompt == "你是助手"
    assert model.contexts[0].tools is None


def test_tool_definitions_are_passed_to_model() -> None:
    tool = _add_tool()
    model = FakeModel([assistant(TextContent(text="你好"))])
    agent = Agent(model, tools=[tool])

    _run(agent, "你好")

    assert model.contexts[0].tools == [tool.to_definition()]


def test_model_options_are_passed_through_each_round() -> None:
    options = ModelOptions(temperature=0.2, max_tokens=64, extra={"seed": 7})
    model = FakeModel(
        [
            assistant(
                ToolCall(id="call-1", name="add", arguments='{"a": 1, "b": 2}'),
                finish_reason="tool_calls",
            ),
            assistant(TextContent(text="结果是 3")),
        ]
    )
    agent = Agent(model, tools=[_add_tool()], model_options=options)

    events = _run(agent, "1 加 2 等于几")

    assert isinstance(events[-1], RunEndEvent)
    assert len(model.options) == 2
    assert model.options[0] is options
    assert model.options[1] is options


def test_model_options_default_to_none() -> None:
    model = FakeModel([assistant(TextContent(text="你好"))])
    agent = Agent(model)

    _run(agent, "你好")

    assert model.options == [None]


def test_multi_round_tool_execution() -> None:
    received: list[int] = []

    async def add(args: AddArgs) -> str:
        received.append(args.a + args.b)
        return str(args.a + args.b)

    model = FakeModel(
        [
            assistant(
                ToolCall(id="call-1", name="add", arguments='{"a": 1, "b": 2}'),
                finish_reason="tool_calls",
            ),
            assistant(
                ToolCall(id="call-2", name="add", arguments='{"a": 3, "b": 4}'),
                finish_reason="tool_calls",
            ),
            assistant(TextContent(text="两次结果分别是 3 和 7")),
        ]
    )
    agent = Agent(model, tools=[_add_tool(add)])

    events = _run(agent, "先算 1+2，再算 3+4")

    results = _results(events)
    assert [result.tool_call_id for result in results] == ["call-1", "call-2"]
    assert [result.content for result in results] == ["3", "7"]
    assert received == [3, 7]
    assert len(model.contexts) == 3
    assert [message.role for message in agent.history] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    end = events[-1]
    assert isinstance(end, RunEndEvent)
    assert end.iterations == 3
    assert _text_of(end.final_message) == "两次结果分别是 3 和 7"


def test_tool_call_round_trip() -> None:
    received: list[AddArgs] = []

    async def add(args: AddArgs) -> str:
        received.append(args)
        return str(args.a + args.b)

    model = FakeModel(
        [
            assistant(
                ToolCall(id="call-1", name="add", arguments='{"a": 1, "b": 2}'),
                finish_reason="tool_calls",
            ),
            assistant(TextContent(text="结果是 3")),
        ]
    )
    agent = Agent(model, tools=[_add_tool(add)])

    events = _run(agent, "1 加 2 等于几")

    results = _results(events)
    assert len(results) == 1
    assert results[0].tool_call_id == "call-1"
    assert results[0].content == "3"
    assert results[0].success is True
    assert received[0].a == 1
    assert received[0].b == 2

    end = events[-1]
    assert isinstance(end, RunEndEvent)
    assert end.iterations == 2
    assert _text_of(end.final_message) == "结果是 3"
    assert [message.role for message in agent.history] == ["user", "assistant", "tool", "assistant"]

    # 第二次请求必须能看到工具结果与工具描述
    second_context = model.contexts[1]
    tool_message = second_context.messages[2]
    assert isinstance(tool_message, ToolResultMessage)
    assert tool_message.id == "call-1"
    assert tool_message.content[0].text == "3"
    assert second_context.tools is not None
    assert second_context.tools[0].name == "add"


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ("这不是 JSON", "工具参数不是合法 JSON"),
        ('{"a": "一", "b": 2}', "工具参数校验失败"),
    ],
)
def test_invalid_arguments_are_fed_back(arguments: str, expected: str) -> None:
    called: list[AddArgs] = []

    async def add(args: AddArgs) -> str:
        called.append(args)
        return "不该被执行"

    model = FakeModel(
        [
            assistant(
                ToolCall(id="call-1", name="add", arguments=arguments), finish_reason="tool_calls"
            ),
            assistant(TextContent(text="我换个参数再试")),
        ]
    )
    agent = Agent(model, tools=[_add_tool(add)])

    events = _run(agent, "算一下")

    results = _results(events)
    assert results[0].success is False
    assert expected in results[0].content
    # 校验失败时 handler 不被调用
    assert called == []
    assert isinstance(events[-1], RunEndEvent)


def test_unknown_tool_is_fed_back() -> None:
    model = FakeModel(
        [
            assistant(
                ToolCall(id="call-1", name="search", arguments="{}"), finish_reason="tool_calls"
            ),
            assistant(TextContent(text="那就用 add")),
        ]
    )
    agent = Agent(model, tools=[_add_tool()])

    result = _results(_run(agent, "随便查点东西"))[0]

    assert result.success is False
    assert "未知工具：search" in result.content
    assert "add" in result.content


def test_handler_exception_is_fed_back() -> None:
    async def boom(args: AddArgs) -> str:
        raise RuntimeError("磁盘炸了")

    model = FakeModel(
        [
            assistant(
                ToolCall(id="call-1", name="add", arguments='{"a": 1, "b": 2}'),
                finish_reason="tool_calls",
            ),
            assistant(TextContent(text="工具坏了")),
        ]
    )
    agent = Agent(model, tools=[_add_tool(boom)])

    result = _results(_run(agent, "算一下"))[0]

    assert result.success is False
    assert result.content == "工具执行失败：RuntimeError: 磁盘炸了"


def test_long_tool_result_is_truncated() -> None:
    async def verbose(args: AddArgs) -> str:
        return "x" * 50

    model = FakeModel(
        [
            assistant(
                ToolCall(id="call-1", name="add", arguments='{"a": 1, "b": 2}'),
                finish_reason="tool_calls",
            ),
            assistant(TextContent(text="读完了")),
        ]
    )
    agent = Agent(model, tools=[_add_tool(verbose)], max_tool_result_chars=10)

    events = _run(agent, "读点东西")

    result = _results(events)[0]
    assert result.content == "xxxxxxxxxx\n…（已截断，原始长度 50 字符）"
    # 历史与事件使用同一份截断内容，避免两处不一致
    tool_message = agent.history[2]
    assert isinstance(tool_message, ToolResultMessage)
    assert tool_message.content[0].text == result.content


def test_max_iterations_raises_without_run_end() -> None:
    turns = [
        assistant(
            ToolCall(id=f"call-{index}", name="add", arguments='{"a": 1, "b": 2}'),
            finish_reason="tool_calls",
        )
        for index in range(5)
    ]
    model = FakeModel(turns)
    agent = Agent(model, tools=[_add_tool()], max_iterations=3)

    events, error = _run_expecting_error(agent, "死循环")

    assert isinstance(error, MaxIterationsError)
    assert error.iterations == 3
    assert error.last_message is not None
    assert not any(isinstance(event, RunEndEvent) for event in events)
    assert len(model.contexts) == 3


def test_duplicate_tool_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="工具名重复"):
        Agent(FakeModel([]), tools=[_add_tool(), _add_tool()])


def test_history_is_read_only_and_accumulates_across_runs() -> None:
    model = FakeModel(
        [assistant(TextContent(text="第一次")), assistant(TextContent(text="第二次"))]
    )
    agent = Agent(model)

    _run(agent, "第一句")
    _run(agent, "第二句")

    assert isinstance(agent.history, tuple)
    assert [message.role for message in agent.history] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    with pytest.raises(AttributeError):
        agent.history.append(UserMessage(content="外部注入"))  # type: ignore[attr-defined]


def test_reset_clears_history() -> None:
    model = FakeModel(
        [assistant(TextContent(text="第一次")), assistant(TextContent(text="第二次"))]
    )
    agent = Agent(model)

    _run(agent, "第一句")
    assert len(agent.history) == 2

    agent.reset()
    assert agent.history == ()

    _run(agent, "第二句")
    assert len(agent.history) == 2
    assert len(model.contexts) == 2
    assert [message.role for message in model.contexts[1].messages] == ["user"]
