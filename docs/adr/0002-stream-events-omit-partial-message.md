# 流式中间事件不携带部分消息快照

我们决定移除所有流式中间事件（开始、增量、块结束事件）上的 `portion` 字段，仅在 `StreamEndEvent` 中提供最终组装完成的完整 `message: AssistantMessage`。流式过程中消费方直接按块事件增量渲染即可，完整消息统一在流正常结束后获取。

## Considered Options

- **在所有事件上共享同一个原地修改的 `AssistantMessage` 引用**：表面上省去了拷贝，但保存早期事件时拿到的是被后续 chunk 篡改后的状态，属于隐蔽的可变共享陷阱，且全仓实际没有任何调用方读取中间事件的该字段。
- **在每个增量事件上深拷贝 `AssistantMessage` 快照**：语义安全，但逐 token 深拷贝会带来不必要的内存与 CPU 开销，对轻量级框架得不偿失。

## Consequences

- 事件对象更轻量且天然不可变，调用方可以安全地缓存或转发中间事件而不必担心被后续流修改。
- 若消费方确实需要在流中途展示聚合状态，应自行维护本地缓冲或等待块结束事件（`TextEndEvent` / `ThinkingEndEvent` / `ToolCallEndEvent`）与最终的 `StreamEndEvent`。
