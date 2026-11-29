# AgentTool 设计决策

确认日期：2026-10-15。
状态：方案已确认，本文记录目标设计，尚未实现 AgentTool。

## 决策

Agent 层使用可执行的 AgentTool 表示工具。工具参数通过独立的 Pydantic 模型定义，
由框架生成标准 function tool schema，并在实际执行前使用同一参数模型验证输入。

参数模型是参数定义的唯一来源，不再要求调用方另外维护一份参数 JSON Schema。

## 层级边界

| 层级 | 工具输入 | 职责 |
| --- | --- | --- |
| AI 层 | 原生 OpenAI Chat Completions function tool schema | 发起模型请求，解析并返回工具调用请求 |
| Agent 层 | 参数模型、工具元数据和异步执行函数组成的 AgentTool | 生成 schema、管理工具、验证参数、执行工具并回填结果 |

Agent 层的封装不会改变 AI 层接受原生 schema 的接口。
直接使用 AI 层时，调用方仍可以自行提供 schema 并处理执行流程。

## 工具组成

| 字段 | 含义 |
| --- | --- |
| name | 工具名称，用于模型调用和注册表查找 |
| description | 工具用途说明 |
| args_model | 独立的 Pydantic BaseModel 子类，定义参数类型、描述和校验约束 |
| handler | 异步执行函数，接收经过验证的参数模型实例，返回字符串结果 |

AgentTool 外壳本身是否继承 BaseModel 不作为本决策的硬性要求。
生成参数 schema 时，只使用 args_model，不把 handler 等运行时字段包含进去。

## 目标用法

下面的 AgentTool 表示待实现的目标接口：

```python
from pydantic import BaseModel, Field


class AddArgs(BaseModel):
    a: int = Field(description="第一个整数")
    b: int = Field(description="第二个整数")


async def add(args: AddArgs) -> str:
    return str(args.a + args.b)


tool = AgentTool(
    name="add",
    description="计算两个整数之和",
    args_model=AddArgs,
    handler=add,
)
```

## schema 生成

框架调用 args_model.model_json_schema() 生成参数定义，并包装为完整的工具描述：

```python
{
    "type": "function",
    "function": {
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.args_model.model_json_schema(),
    },
}
```

生成结果交给 AI 层，AI 层继续按原生 schema 构建请求。

## 执行流程

1. 模型返回 ToolCall，包含工具名称、调用 ID 和原始 arguments JSON 字符串。
2. Agent 运行时根据工具名称，从注册表找到对应 AgentTool。
3. 使用 args_model.model_validate_json(arguments) 解析并验证参数。
4. 验证通过后，将参数模型实例传给 handler，异步执行并取得字符串结果。
5. Agent 运行时将结果关联原始调用 ID，写入上下文，再决定是否请求模型。

校验在执行前完成；参数校验失败时不调用 handler。
参数模型实例直接传给 handler，避免将已验证的结构再次拆成无类型的参数字典。

## 后续待定

- AgentTool、注册表和执行入口的具体类结构与公开方法名称。
- 参数校验失败或工具执行异常时，如何向调用方报告或回填模型。
- OpenAI strict 模式的 schema 适配策略。
- 装饰器等便捷注册方式。

这些问题不影响已经确认的分层：Agent 层负责定义、验证和执行，AI 层接收原生 schema。

## 参考

- [AI 层设计决策](./DECISIONS.md)
- [Pydantic JSON Schema](https://docs.pydantic.dev/latest/concepts/json_schema/)
- [Pydantic 模型与验证](https://docs.pydantic.dev/latest/concepts/models/)
