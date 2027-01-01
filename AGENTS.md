# AGENTS.md

## 项目概述

Aier 是一个从零实现的轻量级 Agent 框架

## 开发环境

使用 uv 管理依赖和运行项目:
- Python: 使用项目内已有的 Python 环境，开发版本最低支持 3.13
- 核心依赖: Pydantic, OpenAI SDK

## 项目结构

- `src\`: 项目程序代码
- `docs\`: 文档
- `examples\`: 使用案例

## 编码规范

- 遵循 PEP 8
- 优先使用 Python 3.13 支持的现代语法
- 新增函数时添加类型注解
- 使用 `x | None` 表示可选的类型

## 注意事项

- 不要无故升级或更新依赖
- 示例只通过 `examples/.env` 配置：`MODEL`、`API_KEY`、`BASE_URL` 三个字段，不新增其它环境变量
- 只提交 `examples/.env.example`；`.env` 已被 `.gitignore` 排除，禁止提交任何密钥

## Agent skills

### Issue tracker

本仓库的 Issue 与需求规格统一托管在 GitHub Issues（`0x3a0/Aier`），通过 `gh` CLI 操作。详见 `docs/agents/issue-tracker.md`。

### Domain docs

采用单上下文（single-context）布局：仓库根目录放置 `GLOSSARY.md`，架构决策记录位于 `docs/adr/`。详见 `docs/agents/domain.md`。
