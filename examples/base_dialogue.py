"""AI 层的最小用法：直接消费模型事件流，历史由调用方自己维护。"""

import asyncio
from os import getenv

from dotenv import load_dotenv

from aier.ai import Context, ModelOptions, UserMessage, get_model


async def main() -> None:
    # .env 优先于机器上的同名环境变量，示例的配置只认 .env
    _ = load_dotenv(override=True)
    async with get_model(
        getenv("MODEL") or "",
        getenv("API_KEY") or "",
        base_url=getenv("BASE_URL"),
    ) as model:
        context = Context(
            system_prompt="你的名字是0xAI", messages=[UserMessage(content="你叫什么")]
        )
        async for event in model.stream_invoke(context, ModelOptions(temperature=0.8)):
            if event.type == "text_delta":
                print(event.delta, end="", flush=True)
            elif event.type == "stream_end":
                context.messages.append(event.message)
        print()


if __name__ == "__main__":
    asyncio.run(main())
