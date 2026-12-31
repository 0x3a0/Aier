import asyncio
from collections.abc import AsyncGenerator

from aier import (
    Agent,
    AgentEvent,
    AssistantMessage,
    RunEndEvent,
    TextContent,
    UserMessage,
)
from aier.ai import Context, Model, ModelOptions
from aier.ai.types import (
    AssistantMessageEvent,
    StreamEndEvent,
    StreamStartEvent,
    TextDeltaEvent,
    TextEndEvent,
    TextStartEvent,
)


class FakeModel(Model):
    def __init__(self, message: AssistantMessage) -> None:
        self._message = message
        self.contexts: list[Context] = []
        self.options: list[ModelOptions | None] = []

    @property
    def model_name(self) -> str:
        return self._message.model

    @property
    def provider(self) -> str:
        return self._message.provider or "fake"

    async def stream_invoke(
        self, context: Context, options: ModelOptions | None = None
    ) -> AsyncGenerator[AssistantMessageEvent]:
        self.contexts.append(context)
        self.options.append(options)
        yield StreamStartEvent()
        text = "".join(
            block.text for block in self._message.content if isinstance(block, TextContent)
        )
        if text:
            yield TextStartEvent()
            yield TextDeltaEvent(delta=text)
            yield TextEndEvent(content=text)
        yield StreamEndEvent(finish_reason="stop", message=self._message)

    async def close(self) -> None:
        pass


def test_agent_text_run_uses_stream_end_message() -> None:
    message = AssistantMessage(
        role="assistant",
        content=[TextContent(text="你好")],
        provider="openai-completions",
        model="fake-model",
        response_id="resp-1",
        create_timestamp=1,
        finish_reason="stop",
    )
    model = FakeModel(message)
    agent = Agent(model, system_prompt="你是助手")

    async def collect() -> list[AgentEvent]:
        return [event async for event in agent.run("你好")]

    events = asyncio.run(collect())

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
    assert end.final_message is message
    assert end.iterations == 1
    assert [type(item) for item in agent.history] == [UserMessage, AssistantMessage]
    assert model.contexts[0].system_prompt == "你是助手"
    assert model.options == [None]
