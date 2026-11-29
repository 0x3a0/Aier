# Aier MVP 方案

本文件是 MVP 的一页纸方案：做到什么算完成、包含什么、不包含什么、对外接口长什么样。
决策依据见 [DECISIONS.md](./DECISIONS.md) 的 MVP-1 至 MVP-10，术语见 [GLOSSARY.md](../GLOSSARY.md)。

## 目标

一个**开箱即用**的轻量 Agent 框架：clone 仓库后，只需配置密钥与模型名，
一条命令跑通「模型调用工具、框架执行、结果回填、模型给出最终回答」的完整链路。

不以「自己读懂」为交付标准，以「他人能跑通」为交付标准。

## 对外接口

```python
async with get_model("your-model", api_key, base_url=None) as model:
    agent = Agent(model, tools=[tool], system_prompt="…")
    async for event in agent.run("帮我看看这个目录里有什么"):
        ...
```

- `Agent(model, *, tools=None, system_prompt=None, max_iterations=10, max_tool_result_chars=20000)`
- `agent.run(user_input)` → 异步事件流；最终回答从 `run_end` 事件取
- `agent.history` → 只读对话历史；`agent.reset()` → 清空历史
- `AgentTool(name, description, args_model, handler)`，参数模型是参数的唯一来源

## 事件契约

| 事件 | 来源 | 含义 |
| --- | --- | --- |
| `stream_start` / `text_*` / `thinking_*` / `tool_call_*` / `stream_end` | AI 层原样透传 | 一次模型响应 |
| `tool_result` | Agent 层新增 | 一次工具执行结束，含 `tool_call_id`、`name`、`content`、`success` |
| `run_end` | Agent 层新增 | 整个运行结束，含 `final_message`、`iterations` |

`stream_end` **不是**运行结束信号：一次运行可能包含多轮模型响应。

## 失败与终止

| 情况 | 表现 |
| --- | --- |
| 参数非法 / 校验失败 / 未知工具 / handler 异常 | 写回错误文本，继续运行，`tool_result.success = False` |
| 工具结果过长 | 截断到 20000 字符，附原始长度提示 |
| 达到迭代上限仍在请求工具 | 抛 `MaxIterationsError`，不发 `run_end` |
| 模型请求最终失败、取消 | 原样传播，不发 `run_end` |
| 结束原因为 `length` / `content_filter` | 正常结束，`run_end.final_message.finish_reason` 保留真实原因 |

## 范围

包含：

- 单 Agent 的 ReAct 循环
- AgentTool 与构造时注册、工具失败回灌
- 流式事件消费至终端
- 迭代上限、工具结果截断
- 只读文件工具示例（list / read / grep，限定根目录）

不包含：记忆与持久化、事件日志、MCP、多 Agent、多协议、CLI、上下文预算、框架级重试、评测框架、
内置工具集（写文件、执行 shell）。

## 验收清单

以下条目已由 `tests/` 或真实密钥端到端覆盖。

- [x] `import aier` 直接可用，公开面为 `Agent`、`AgentTool`、`get_model` 与消息/事件类型
- [x] 只配置 `examples/.env` 的 `MODEL`、`API_KEY`、`BASE_URL` 即可跑通 `examples/base_dialogue.py`；
      `BASE_URL` 留空时走官方地址。2026-11-30 用 `deepseek-flash` 验证，
      另跑通 `tool_call_weather.py`（工具闭环）与 `file_agent.py`（4 次工具调用、5 次模型请求）
- [x] `get_model` 在模型名为空、格式不支持时报错并指出该改哪个参数
- [x] 单轮对话：事件顺序为 `stream_start → text_* → stream_end → run_end`，`iterations == 1`
- [x] 工具调用：`tool_result` 正确回灌，第二次模型请求能看到工具结果，`iterations == 2`
- [x] 四类工具失败都回灌且 `success == False`，运行不中断
- [x] 参数校验失败时 handler 不被调用
- [x] 超过 20000 字符的工具结果被截断，历史与事件内容一致
- [x] 达到迭代上限抛 `MaxIterationsError`，事件流中没有 `run_end`
- [x] 工具重名在构造时报错
- [x] `agent.history` 跨 `run` 累积，`reset()` 清空
- [x] `pytest` 全绿，`ruff check` 与 `ruff format --check` 通过

## 实施顺序（TDD 切片）

1. `get_model` 签名与 `base_url` 缺陷修复（含测试）
2. `AgentTool`：schema 生成、构造校验（含测试）
3. `Agent` 单轮纯文本：事件透传、历史、`run_end`（含测试）
4. `Agent` 工具调用闭环：`tool_result`、回灌、第二次请求（含测试）
5. 四类工具失败与截断（含测试）
6. 迭代上限与 `MaxIterationsError`（含测试）
7. 示例：`base_dialogue`、`tool_call_weather`、`file_agent`；`README` 与 `.env.example`
