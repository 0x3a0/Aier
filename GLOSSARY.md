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
协议无关的工具声明，包含工具名称、描述、参数 JSON Schema 与可选的严格模式标记，供 **Provider** 转换给大模型选择调用，不包含执行逻辑。
_Avoid_: ToolSchema, OpenAI Tool Dict

**Agent Tool**:
代理层的可执行工具，在 **Tool Definition** 之上绑定参数校验规则与实际处理逻辑。
_Avoid_: Tool, ToolSchema

**线协议**:
特定接口协议在请求与响应中使用的消息格式与字段约定，例如 OpenAI Chat Completions 的请求 JSON 与流式分块。
_Avoid_: API 格式, 厂商

**事件**:
模型输出或 Agent 运行过程中发生的一项变化，例如文本增量、工具调用、工具结果或运行结束。
_Avoid_: 对话消息、上下文消息

**工具调用（Tool Call）**:
模型提出的一次工具执行请求，包含调用标识、工具名称与原始 JSON 参数。
_Avoid_: 工具执行结果

**工具结果（Tool Result）**:
与一次工具调用关联的执行结果，可包含成功内容或失败信息。
_Avoid_: 工具调用、异常

**Agent**:
持有 **Model**、**Agent Tool** 与对话历史的运行单元。模型负责选择工具；Agent 负责执行工具、回填结果并推进循环。
_Avoid_: 模型、框架

**ReAct 循环**:
模型思考 → 请求工具 → 执行工具 → 回填结果 → 再次请求模型，直到模型不再请求工具或达到迭代上限。
_Avoid_: 对话轮次

**运行（Run）**:
一次用户输入对应的完整处理过程，包含一次或多次模型请求与零次或多次工具执行。
_Avoid_: 会话、对话

**迭代（Iteration）**:
运行中的一次模型请求及其引发的工具执行。
_Avoid_: 轮次

**假模型（Fake Model）**:
不需要网络与密钥、按预设脚本产出模型响应的 **Model** 测试实现，仅用于测试，不是交付物。
_Avoid_: mock
