# aier.ai

原生异步的模型调用层。负责上下文与接口消息的转换，并返回统一事件流。
消息历史、工具注册、工具执行及下一轮请求由调用方维护。

目前支持 OpenAI 兼容 Chat Completions、一个候选回答和 function 工具。
不提供同步模型调用或 complete()。

## 快速入门

~~~python
import asyncio
from os import getenv

from aier.ai import Context, UserMessage, get_model


async def main() -> None:
    async with get_model("your-model", getenv("AIER_API_KEY") or "") as model:
        context = Context(
            system_prompt="请简洁回答。",
            messages=[UserMessage(content="你好")],
        )
        async for event in model.stream_invoke(context):
            if event.type == "text_delta":
                print(event.delta, end="", flush=True)
            elif event.type == "stream_end":
                context.messages.append(event.portion)


if __name__ == "__main__":
    asyncio.run(main())
~~~

工厂只创建模型实例，网络请求在异步消费 stream_invoke() 时发起。
签名是 `get_model(model_name, api_key, *, base_url=None, format="openai")`：
模型名与密钥必填，`base_url` 缺省走官方地址，框架不读取环境变量。
模型实例可以在同一异步上下文内用于多次请求；退出上下文后客户端关闭。
也可以显式调用 await model.close()。

## 上下文与工具

Context 包含 system_prompt、messages 和可选的 tools。
AI 层不自动追加历史，也不执行工具。

工具直接使用 OpenAI Chat Completions 的 schema，无需继承工具类：

~~~python
from aier.ai import Context, ToolSchema, UserMessage

tool: ToolSchema = {
    "type": "function",
    "function": {
        "name": "add",
        "description": "计算两个整数之和",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    },
}
context = Context(messages=[UserMessage(content="计算 1 加 2")], tools=[tool])
~~~

schema 中的可选参数、嵌套字段和 strict 等设置原样传递，具体支持范围由所用接口决定。
不传工具时，请求中省略 tools；其他工具类型会抛出 ValueError。

模型返回的 ToolCall 包含 id、name 和原始 arguments 字符串。
调用方负责解析和校验参数、执行工具，再将完整模型消息及工具结果追加到上下文。
结果消息使用 aier.ai.types.ToolResultMessage，其 id 对应原始工具调用 ID。
Provider 会将其转换为接口所需的 tool_call_id，并转换模型消息中的 tool_calls。
文本、思考和消息结果类型均可从 aier.ai.types 导入。

## 事件约定

| 事件 | 标识 | 主要字段 |
| --- | --- | --- |
| 流开始 / 结束 | stream_start / stream_end | portion；结束事件另有 finish_reason |
| 思考开始 / 增量 / 结束 | thinking_start / thinking_delta / thinking_end | 增量有 delta，结束有 content |
| 文本开始 / 增量 / 结束 | text_start / text_delta / text_end | 增量有 delta，结束有 content |
| 工具开始 / 增量 / 结束 | tool_call_start / tool_call_delta / tool_call_end | index；增量有 delta，结束有完整 tool_call |

所有事件都有 portion，引用本次响应中持续更新的同一条 AssistantMessage。
保存早期事件不会保存当时的消息快照；需要快照时使用 event.portion.model_copy(deep=True)。
delta 仅表示本次增量，最终完整消息位于 StreamEndEvent.portion。
工具事件的 index 仅在本条响应内标识调用，允许不同工具的参数片段交错返回。

思考内容目前适配兼容接口的 reasoning_content 扩展字段。
生成中的 finish_reason 为 None，结束时保留实际的 stop、tool_calls、
length 或 content_filter。后两者表示响应被截断或过滤，仍会发出流结束事件。

## 额外参数与用量

stream_invoke() 可透传 temperature、timeout、stream_options、extra_body 等 SDK 参数。
model、messages、tools、stream 由框架管理，传入同名额外参数会抛出 ValueError，
包括通过 extra_body 覆盖。n 仅支持整数 1。

需要用量且接口支持时，可传入 stream_options={"include_usage": True}。
用量位于最终消息的 usage；没有返回时为 None，不能作为零用量统计。

## 失败、取消与提前停止

保留 SDK 默认重试，框架暂不增加自定义重试。
请求最终失败、流内错误和取消直接传播；没有收到结束原因时抛出 RuntimeError。
这些路径不补发 StreamEndEvent，已收到的部分内容不代表完整响应。

正常读取完成或读取异常时，本次响应流会关闭。提前 break 时，调用方应显式关闭流，
推荐用 aclosing，确保消费代码抛出异常时也能关闭：

~~~python
from contextlib import aclosing

async with aclosing(model.stream_invoke(context)) as stream:
    async for event in stream:
        if event.type == "text_delta":
            break
~~~

单独使用 async for ... break 不保证立即关闭异步生成器。
关闭本次流不会关闭模型客户端，可以继续发起其他请求。
