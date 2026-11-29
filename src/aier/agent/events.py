from typing import Literal

from pydantic import BaseModel

from ..ai.types import AssistantMessage, AssistantMessageEvent


class ToolResultEvent(BaseModel):
    """一次工具执行的结果。

    失败也被当作结果而不是运行失败：错误文本会回灌给模型，运行继续。
    """

    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    name: str
    content: str
    success: bool


class RunEndEvent(BaseModel):
    """整个运行结束。

    与之相对，`stream_end` 只表示一次模型响应结束；一次运行可能包含多轮模型响应。
    """

    type: Literal["run_end"] = "run_end"
    final_message: AssistantMessage
    iterations: int


#: Agent 运行时对调用方产出的事件：AI 层事件原样透传，另加两个运行层事件。
type AgentEvent = AssistantMessageEvent | ToolResultEvent | RunEndEvent
