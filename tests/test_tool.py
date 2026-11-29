import pytest
from pydantic import BaseModel, Field

from aier import AgentTool


class AddArgs(BaseModel):
    a: int = Field(description="第一个整数")
    b: int = Field(description="第二个整数")


async def add(args: AddArgs) -> str:
    return str(args.a + args.b)


def test_schema_is_derived_from_args_model() -> None:
    tool = AgentTool(name="add", description="计算两个整数之和", args_model=AddArgs, handler=add)

    schema = tool.to_schema()

    assert schema["type"] == "function"
    function = schema["function"]
    assert function["name"] == "add"
    assert function["description"] == "计算两个整数之和"
    assert function["parameters"]["properties"]["a"]["type"] == "integer"
    assert function["parameters"]["properties"]["b"]["description"] == "第二个整数"
    assert function["parameters"]["required"] == ["a", "b"]
    # 运行时字段不进入 schema
    assert "handler" not in function


def test_empty_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="name"):
        AgentTool(name="", description="计算两个整数之和", args_model=AddArgs, handler=add)


def test_empty_description_is_rejected() -> None:
    with pytest.raises(ValueError, match="description"):
        AgentTool(name="add", description="", args_model=AddArgs, handler=add)


def test_args_model_must_be_pydantic_model() -> None:
    with pytest.raises(TypeError, match="args_model"):
        AgentTool(name="add", description="计算两个整数之和", args_model=int, handler=add)  # type: ignore[arg-type]
