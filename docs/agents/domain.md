# 领域文档（Domain Docs）

说明工程类 skill 在探索本仓库代码时应如何读取和遵循领域文档。

## 探索代码前先阅读以下文档

- 仓库根目录的 **`GLOSSARY.md`**，或
- 若根目录存在 **`GLOSSARY-MAP.md`**：它会指向各个上下文对应的 `GLOSSARY.md`，请阅读与当前主题相关的所有词汇表。
- **`docs/adr/`**：阅读涉及即将改动区域的架构决策记录（ADR）。在多上下文仓库中，还应检查 `src/<context>/docs/adr/` 下的上下文级决策记录。

如果上述任何文件不存在，请**静默继续**。不要提示文件缺失，也不要建议提前创建。`/domain-modeling` skill（可通过 `/grill-with-docs` 和 `/improve-codebase-architecture` 触发）会在真正明确术语或敲定决策时按需创建它们。

## 目录结构

单上下文仓库（绝大多数仓库，包括本仓库）：

```
/
├── GLOSSARY.md
├── docs/adr/
│   ├── 0001-event-sourced-orders.md
│   └── 0002-postgres-for-write-model.md
└── src/
```

多上下文仓库（根目录存在 `GLOSSARY-MAP.md` 时）：

```
/
├── GLOSSARY-MAP.md
├── docs/adr/                          ← 系统级架构决策
└── src/
    ├── ordering/
    │   ├── GLOSSARY.md
    │   └── docs/adr/                  ← 上下文级架构决策
    └── billing/
        ├── GLOSSARY.md
        └── docs/adr/
```

## 遵循词汇表中的术语

在输出中提及领域概念时（如 Issue 标题、重构方案、假设分析、测试命名），请使用 `GLOSSARY.md` 中定义的规范术语，不要随意换成词汇表明确避免使用的近义词。

如果所需的领域概念尚未收录进词汇表，这是一个信号：要么你在引入项目并不使用的自造术语（需要重新斟酌），要么词汇表确实存在缺口（可记录下来供 `/domain-modeling` 补充）。

## 显式标注 ADR 冲突

如果你的方案或输出与现有 ADR 存在冲突，请明确指出，不要默默覆盖：

> _与 ADR-0007（event-sourced orders）冲突，但值得重新讨论，因为……_
