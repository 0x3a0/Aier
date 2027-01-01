import pytest
from pydantic import BaseModel, Field

from aier import AgentTool
from aier.ai import ToolDefinition


class AddArgs(BaseModel):
    a: int = Field(description="第一个整数")
    b: int = Field(description="第二个整数")


async def add(args: AddArgs) -> str:
    return str(args.a + args.b)


def test_definition_is_derived_from_args_model() -> None:
    tool = AgentTool(name="add", description="计算两个整数之和", args_model=AddArgs, handler=add)

    definition = tool.to_definition()

    assert isinstance(definition, ToolDefinition)
    assert definition.name == "add"
    assert definition.description == "计算两个整数之和"
    assert definition.parameters["properties"]["a"]["type"] == "integer"
    assert definition.parameters["properties"]["b"]["description"] == "第二个整数"
    assert definition.parameters["required"] == ["a", "b"]
    assert definition.strict is None
    # 运行时字段不进入 Tool Definition
    assert set(definition.model_dump()) == {"name", "description", "parameters", "strict"}
    assert not hasattr(definition, "handler")


@pytest.mark.parametrize("name", ["", "   "])
def test_empty_name_is_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="name"):
        AgentTool(name=name, description="计算两个整数之和", args_model=AddArgs, handler=add)


@pytest.mark.parametrize("description", ["", "   "])
def test_empty_description_is_rejected(description: str) -> None:
    with pytest.raises(ValueError, match="description"):
        AgentTool(name="add", description=description, args_model=AddArgs, handler=add)


def test_args_model_must_be_pydantic_model() -> None:
    with pytest.raises(TypeError, match="args_model"):
        AgentTool(name="add", description="计算两个整数之和", args_model=int, handler=add)  # type: ignore[arg-type]
