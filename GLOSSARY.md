# Aier

Aier 提供模型调用与 Agent 运行机制。以下术语依据现有 roadmap，用于区分模型输出、对话历史和运行过程。

## Language

**协议（Protocol）**：模型服务请求与响应遵循的公共通信约定，例如 Chat Completions、Responses 与 Messages。
_Avoid_: 厂商

**供应商（Provider）**：提供模型服务的一方。不同供应商可以使用同一协议，但对推理内容等信息的处理要求可能不同。
_Avoid_: 协议

**事件（Event）**：模型输出或 Agent 运行过程中发生的一项变化，例如文本增量、工具调用开始或运行结束。
_Avoid_: 对话消息

**上下文消息（Context Message）**：对话历史中的一项内容，供模型理解先前的交流与工具调用结果。
_Avoid_: 事件

**线协议消息（Wire Message）**：一次模型请求中，符合目标协议要求的对话信息。
_Avoid_: 内部消息对象

**工具调用（Tool Call）**：模型提出的一次工具执行请求，包含调用标识、工具名称与参数。
_Avoid_: 工具执行结果

**工具结果（Tool Result）**：与一次工具调用关联的执行结果，可包含成功内容或失败信息。
_Avoid_: 工具调用
