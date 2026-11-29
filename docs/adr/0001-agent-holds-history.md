# Agent 持有对话历史，AI 层不持有

Status: accepted (2026-11-29)

AI 层确立的规则是「上下文归调用方所有，AI 层不追加历史」。但 `Agent` 采用有状态设计：
`agent.run("…")` 只需一条用户输入，历史由 Agent 内部累积，跨 `run` 保留，`agent.history` 只读暴露，
`agent.reset()` 清空。分层的含义因此变成：**AI 层不碰历史，Agent 层持有历史**，而不是每个调用方各自维护。

代价是一个 `Agent` 实例只能服务一段对话，多会话需要多个实例；换来的是「开箱即用」——
若 Agent 也无状态，每一段多轮对话的示例都要重复十几行 `context.messages.append(...)`，
而 MVP 的交付标准正是他人 clone 后能直接跑通。

考虑过的替代方案：无状态 `agent.run(context)` 与 AI 层完全一致，但把历史维护成本推给每个使用者；
`Conversation` 包装层保留无状态内核，但为一个 MVP 阶段无人要求的扩展点增加了一个概念。
