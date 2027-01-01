# Aier - Mini-Agent Framework

Aier 是一个从零实现的轻量级 Agent 框架，用于学习 Agent 底层机制，并逐步构建可复用、可评测的 Agent 系统。

> 当前处于早期开发阶段

## 快速开始

只需要配置 `.env`：把 [`examples/.env.example`](examples/.env.example) 复制为 `examples/.env`，
填写 `MODEL`、`API_KEY` 与 `BASE_URL` 三项，然后：

```bash
uv run python examples/base_dialogue.py    # 直接调用模型，历史由调用方维护
uv run python examples/tool_call_weather.py  # 注册工具，Agent 自己决定何时调用
uv run python examples/file_agent.py "这个仓库的结构是什么？"  # 只读文件助手
```

最小的 Agent 用法：

```python
import asyncio
from os import getenv

from pydantic import BaseModel, Field

from aier import Agent, AgentTool, ModelOptions, get_model


class AddArgs(BaseModel):
    a: int = Field(description="第一个整数")
    b: int = Field(description="第二个整数")


async def add(args: AddArgs) -> str:
    return str(args.a + args.b)


async def main() -> None:
    async with get_model(getenv("MODEL") or "", getenv("API_KEY") or "") as model:
        agent = Agent(
            model,
            tools=[
                AgentTool(
                    name="add",
                    description="计算两个整数之和",
                    args_model=AddArgs,
                    handler=add,
                )
            ],
            system_prompt="请简洁回答。",
            model_options=ModelOptions(temperature=0.7),
        )
        async for event in agent.run("1 加 2 等于几？"):
            if event.type == "text_delta":
                print(event.delta, end="", flush=True)
            elif event.type == "run_end":
                print()


asyncio.run(main())
```

`Agent` 持有对话历史，跨 `run` 累积，`agent.history` 只读查看，`agent.reset()` 清空。
可选的 `model_options`（**Model Options**）会在每轮请求底层 **Model** 时原样透传。
工具失败的错误文本会回灌给模型，运行不会中断；达到迭代上限时抛出 `MaxIterationsError`。

## 分层

| 层 | 职责 | 文档 |
| --- | --- | --- |
| `aier.ai` | 原生异步流式模型调用、事件解析、消息与线协议转换；不持有历史、不执行工具 | [AI 层文档](src/aier/ai/README.md) |
| `aier.agent` | ReAct 循环、工具注册与执行、失败回填、迭代上限；持有历史 | [术语表](GLOSSARY.md) |

## 文档

- [术语表](GLOSSARY.md)
- [ADR-0001：协议无关的 AI 层中间表示](docs/adr/0001-protocol-agnostic-ai-ir.md)
- [ADR-0002：流式中间事件不携带部分消息快照](docs/adr/0002-stream-events-omit-partial-message.md)

## License

MIT
