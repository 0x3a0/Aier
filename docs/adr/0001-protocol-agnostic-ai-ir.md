# 协议无关的 AI 层中间表示

尽管 Aier 当前仅内置 OpenAI Chat Completions 一种 **Provider**，我们决定将 `aier.ai` 的核心类型（消息、**Tool Definition**、**Model Options**）与具体线协议彻底解耦，所有协议转换统一收口到各 **Provider** 的 Codec 边界，而不在领域层暴露 OpenAI dict 或无类型 `**kwargs`。这样后续接入 OpenAI Responses、Anthropic 等新 **Provider** 时，上层调用方与 **Agent Tool** 无需改动，且 **Model** 接口能够获得完整的静态类型检查。

## Considered Options

- **直接沿用 OpenAI 线协议与 `**kwargs`**：代码短期更少，但会把 OpenAI Chat Completions 的 JSON 结构反向泄漏到 `aier.ai` 与 `aier.agent`，新增其他协议时被迫先把 OpenAI dict 拆开再重拼，且 `base.py` 只能靠黑名单拦截非法参数。

## Consequences

- 每个 **Provider** 必须自行维护出站请求序列化与入站流解码，并在内部处理协议差异（如 OpenAI 兼容生态的方言配置）。
- 协议特有的非通用参数通过 **Model Options** 的 `extra` 逃生舱显式透传，由各 **Provider** 负责校验不得覆盖框架管理字段。
