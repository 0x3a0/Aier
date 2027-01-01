"""只读文件助手：MVP 的毕业示例。

三个工具共用同一个根目录作为沙箱，越界路径会被拒绝并作为工具结果回灌给模型。
模型只能读取内容，不能写入、不能执行命令。

运行：
    uv run python examples/file_agent.py "这个仓库的 AI 层有哪些文件？"
"""

import asyncio
import re
import sys
from os import getenv
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from aier import Agent, AgentTool, ModelOptions, get_model

#: 工具只能访问当前工作目录，避免越权读取
ROOT = Path.cwd().resolve()

MAX_LIST_ENTRIES = 200
MAX_GREP_MATCHES = 50
MAX_READ_BYTES = 200_000
MAX_SCANNED_BYTES = 200_000
IGNORED_DIRECTORIES = {"__pycache__"}

SYSTEM_PROMPT = (
    "你是一个只读的文件助手。只能通过工具查看文件内容，不要臆测路径；"
    "不确定时先用 list_files 看目录，再用 grep 定位，最后用 read_file 读具体文件。"
    "回答时请使用中文，并指出结论来自哪个文件。"
)


class ListArgs(BaseModel):
    directory: str = Field(default=".", description="相对根目录的目录路径，默认为根目录")


class ReadArgs(BaseModel):
    path: str = Field(description="相对根目录的文件路径")


class GrepArgs(BaseModel):
    pattern: str = Field(description="Python 正则表达式")
    directory: str = Field(default=".", description="相对根目录的目录路径")


def _resolve(relative: str) -> Path:
    """把工具传入的相对路径解析到根目录内，越界直接失败。"""
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"路径超出允许范围：{relative}")
    return path


async def list_files(args: ListArgs) -> str:
    directory = _resolve(args.directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"不是目录：{args.directory}")

    entries: list[str] = []
    for entry in sorted(directory.iterdir()):
        if entry.name in IGNORED_DIRECTORIES or entry.name.startswith("."):
            continue
        if entry.is_dir():
            entries.append(f"{entry.name}/")
        else:
            entries.append(f"{entry.name} （{entry.stat().st_size} 字节）")
        if len(entries) >= MAX_LIST_ENTRIES:
            entries.append(f"…已达 {MAX_LIST_ENTRIES} 条上限，请缩小目录范围")
            break
    return "\n".join(entries) or "目录为空"


async def read_file(args: ReadArgs) -> str:
    path = _resolve(args.path)
    if not path.is_file():
        raise FileNotFoundError(f"文件不存在：{args.path}")
    size = path.stat().st_size
    if size > MAX_READ_BYTES:
        raise ValueError(f"文件过大（{size} 字节），请用 grep 定位后再读")
    return path.read_text(encoding="utf-8", errors="replace")


async def grep(args: GrepArgs) -> str:
    directory = _resolve(args.directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"不是目录：{args.directory}")

    pattern = re.compile(args.pattern)
    matches: list[str] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        # 跳过隐藏目录与缓存目录，避免把 .git、.venv 的历史内容喂给模型
        if any(part.startswith(".") or part in IGNORED_DIRECTORIES for part in relative.parts):
            continue
        try:
            if path.stat().st_size > MAX_SCANNED_BYTES:
                continue
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for number, line in enumerate(lines, 1):
            if pattern.search(line):
                matches.append(f"{relative}:{number}: {line.strip()[:200]}")
                if len(matches) >= MAX_GREP_MATCHES:
                    matches.append(f"…已达 {MAX_GREP_MATCHES} 条上限，请收窄模式")
                    return "\n".join(matches)
    return "\n".join(matches) or "没有匹配"


TOOLS = [
    AgentTool(
        name="list_files",
        description="列出目录下的文件与子目录",
        args_model=ListArgs,
        handler=list_files,
    ),
    AgentTool(
        name="read_file",
        description="读取一个文本文件的全部内容",
        args_model=ReadArgs,
        handler=read_file,
    ),
    AgentTool(
        name="grep",
        description="用正则表达式在目录下的文件中搜索，返回文件、行号与该行内容",
        args_model=GrepArgs,
        handler=grep,
    ),
]


async def main() -> None:
    # .env 优先于机器上的同名环境变量，示例的配置只认 .env
    _ = load_dotenv(override=True)
    question = " ".join(sys.argv[1:]) or "这个项目里有哪些 Python 文件？各自负责什么？"
    print(f"根目录：{ROOT}")
    print(f"用户：{question}\n")

    async with get_model(
        getenv("MODEL") or "",
        getenv("API_KEY") or "",
        base_url=getenv("BASE_URL"),
    ) as model:
        agent = Agent(
            model,
            tools=TOOLS,
            system_prompt=SYSTEM_PROMPT,
            # 文件检索场景压低温度，让工具选择与结论更稳定
            model_options=ModelOptions(temperature=0.2),
        )
        async for event in agent.run(question):
            if event.type == "text_delta":
                print(event.delta, end="", flush=True)
            elif event.type == "tool_call_end":
                print(f"\n  → {event.tool_call.name} {event.tool_call.arguments}", flush=True)
            elif event.type == "tool_result":
                status = "成功" if event.success else "失败"
                brief = event.content.replace("\n", " ")[:120]
                print(f"  ← {event.name} {status}：{brief}", flush=True)
            elif event.type == "run_end":
                print(f"\n\n（共 {event.iterations} 次模型请求）")


if __name__ == "__main__":
    asyncio.run(main())
