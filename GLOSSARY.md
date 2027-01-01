# Aier

Aier 是一个轻量级异步 Agent 框架，由无状态的模型调用层与有状态的代理运行层组成。

## Language

**Provider**:
一种大模型线协议的适配抽象，负责在 Aier 领域表示与特定接口协议（如 OpenAI Chat Completions）之间做双向转换；它对应“接口协议”而非某一家云厂商。
_Avoid_: Format, API 格式, Vendor

**Model**:
绑定了具体模型标识、底层传输连接与所属 **Provider** 的可调用运行句柄，供调用方或 Agent 发起流式推理请求。
_Avoid_: Client, LLMClient, Provider（指代已实例化模型时）

**Model Options**:
单次推理请求的调用选项，将跨 **Provider** 通用的生成参数与透传给特定线协议的额外参数相分离。
_Avoid_: kwargs, RequestParams

**Tool Definition**:
协议无关的工具声明，仅包含工具名称、描述与参数 JSON Schema，供 **Provider** 转换给大模型选择调用，不包含执行逻辑。
_Avoid_: ToolSchema, OpenAI Tool Dict

**Agent Tool**:
代理层的可执行工具，在 **Tool Definition** 之上绑定参数校验规则与实际处理逻辑。
_Avoid_: Tool, ToolSchema
