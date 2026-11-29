# Aier - Mini-Agent Framework

Aier 是一个从零实现的轻量级 Agent 框架，用于学习 Agent 底层机制，并逐步构建可复用、可评测的 Agent 系统。

> 当前处于早期开发阶段

## 快速开始

只需要配置密钥和模型名：把 [`examples/.env.example`](examples/.env.example) 复制为 `examples/.env`，填写
`AIER_MODEL` 与 `AIER_API_KEY`（`AIER_BASE_URL` 可选），然后：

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

from aier import Agent, AgentTool, get_model


class AddArgs(BaseModel):
    a: int = Field(description="第一个整数")
    b: int = Field(description="第二个整数")


async def add(args: AddArgs) -> str:
    return str(args.a + args.b)


async def main() -> None:
    async with get_model(getenv("AIER_MODEL") or "", getenv("AIER_API_KEY") or "") as model:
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
        )
        async for event in agent.run("1 加 2 等于几？"):
            if event.type == "text_delta":
                print(event.delta, end="", flush=True)
            elif event.type == "run_end":
                print()


asyncio.run(main())
```

`Agent` 持有对话历史，跨 `run` 累积，`agent.history` 只读查看，`agent.reset()` 清空。
工具失败的错误文本会回灌给模型，运行不会中断；达到迭代上限时抛出 `MaxIterationsError`。

## 分层

| 层 | 职责 | 文档 |
| --- | --- | --- |
| `aier.ai` | 原生异步流式模型调用、事件解析、消息与线协议转换；不持有历史、不执行工具 | [AI 层文档](src/aier/ai/README.md) |
| `aier.agent` | ReAct 循环、工具注册与执行、失败回填、迭代上限；持有历史 | [MVP 方案](docs/MVP.md) |

## 文档

- [术语表](GLOSSARY.md)
- [MVP 方案与验收清单](docs/MVP.md)
- [设计决策](docs/DECISIONS.md)
- [ADR：Agent 持有对话历史](docs/adr/0001-agent-holds-history.md)
- [AI 层规格](docs/SPEC.md)

## License

MIT
