"""Agent 层的最小用法：注册一个工具，让模型自己决定何时调用。

天气数据是写死的，示例不依赖外部 API。
"""

import asyncio
import json
from os import getenv

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from aier import Agent, AgentTool, ModelOptions, get_model

#: 写死的天气数据，避免示例依赖外部 API
_WEATHER_DATA: dict[str, dict[str, object]] = {
    "北京": {"condition": "晴", "temperature": 28, "humidity": 40, "wind": "3 级"},
    "上海": {"condition": "小雨", "temperature": 22, "humidity": 85, "wind": "4 级"},
}


class WeatherArgs(BaseModel):
    city: str = Field(description="城市名称，例如：北京")


async def get_weather(args: WeatherArgs) -> str:
    """查询城市天气，返回 JSON 字符串。数据为写死的假数据。"""
    weather = _WEATHER_DATA.get(args.city)
    if weather is None:
        return json.dumps({"error": f"暂不支持查询 {args.city} 的天气"}, ensure_ascii=False)
    return json.dumps({"city": args.city, **weather}, ensure_ascii=False)


TOOLS = [
    AgentTool(
        name="get_weather",
        description="查询指定城市的当前天气情况",
        args_model=WeatherArgs,
        handler=get_weather,
    )
]

QUESTIONS = ("帮我查一下北京现在的天气怎么样？", "那这样的天气适合出门吗?")


async def main() -> None:
    # .env 优先于机器上的同名环境变量，示例的配置只认 .env
    _ = load_dotenv(override=True)
    async with get_model(
        getenv("MODEL") or "",
        getenv("API_KEY") or "",
        base_url=getenv("BASE_URL"),
    ) as model:
        agent = Agent(
            model,
            tools=TOOLS,
            system_prompt="你是一个乐于助人的天气助手，回答时请使用中文。",
            # 天气问答偏闲聊，使用示例默认温度附近的取值
            model_options=ModelOptions(temperature=0.7),
        )
        for question in QUESTIONS:
            print(f"\n用户：{question}")
            print("助手：", end="", flush=True)
            async for event in agent.run(question):
                if event.type == "text_delta":
                    print(event.delta, end="", flush=True)
                elif event.type == "tool_call_end":
                    print(f"\n  → 调用 {event.tool_call.name}", flush=True)
                elif event.type == "tool_result":
                    print(f"  ← {event.name} 返回：{event.content}", flush=True)
                elif event.type == "run_end":
                    print()


if __name__ == "__main__":
    asyncio.run(main())
