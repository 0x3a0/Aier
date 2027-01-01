# Issue tracker: GitHub

本仓库的 Issue 和需求规格（spec）统一作为 GitHub Issues 管理。所有操作均使用 `gh` CLI 完成。

## 操作约定

- **创建 Issue**：`gh issue create --title "..." --body "..."`。多行正文请使用 heredoc。
- **读取 Issue**：`gh issue view <number> --json number,title,body,labels,comments`。
- **列出 Issue**：`gh issue list --state open --json number,title,body,labels,comments --jq '[.[] | {number, title, body, labels: [.labels[].name], comments: [.comments[].body]}]'`，按需配合 `--label` 和 `--state` 过滤。
- **将 Issue 设为父 Issue 的子 Issue**：使用 `gh issue create --parent <parent> ...`，或在创建后执行 `gh issue edit <parent> --add-sub-issue <child>`（需 `gh` 2.94+）。旧版 `gh` 可用：`gh api --method POST repos/<owner>/<repo>/issues/<parent>/sub_issues -F sub_issue_id=<child-db-id>`（数据库 ID，获取方式见下方**阻塞依赖**）。若仓库未启用 sub-issues，则在子 Issue 正文顶部写上 `Part of #<parent>`。
- **阻塞依赖（Blocking）**：使用 GitHub **原生 issue dependencies**（在界面可见的标准表示）。通过 `gh issue create --blocked-by <n>,<n> ...` 或 `gh issue edit <child> --add-blocked-by <blocker>` 添加依赖（需 `gh` 2.94+）。旧版 `gh` 可用：`gh api --method POST repos/<owner>/<repo>/issues/<child>/dependencies/blocked_by -F issue_id=<blocker-db-id>`，其中 `<blocker-db-id>` 为阻塞方的数字型**数据库 ID**（通过 `gh api repos/<owner>/<repo>/issues/<n> --jq .id` 获取，*不是* `#number` 或 `node_id`）。若原生依赖不可用，则退回在子 Issue 正文顶部写 `Blocked by: #<n>, #<n>`。当所有阻塞方均已关闭时，该工单即解除阻塞。
- **统计未关闭的阻塞项**：`gh api repos/<owner>/<repo>/issues/<n> --jq .issue_dependencies_summary.blocked_by`（仅统计未关闭的阻塞项；为 0 表示可以开工）。`gh issue view <n> --json blockedBy` 会包含已关闭的阻塞项，需加过滤：`--jq '[.blockedBy.nodes[] | select(.state == "OPEN")] | length'`。
- **评论 Issue**：`gh issue comment <number> --body "..."`
- **添加 / 移除标签**：`gh issue edit <number> --add-label "..."` / `--remove-label "..."`
- **关闭 Issue**：先用 `gh issue comment <number> --body "..."` 发表说明，再执行 `gh issue close <number>`。（对已关闭的 Issue 直接使用 `gh issue close --comment` 会丢弃评论但仍返回退出码 0。）

仓库地址从 `git remote -v` 自动推断；在本地克隆目录中运行 `gh` 时会自动识别。

仅向用户自己的仓库提交 Issue，绝不要向 `mattpocock/skills`（这些 skill 的来源仓库）提交 Issue（除非用户本人拥有该仓库）。在 fork 仓库中 `gh` 可能默认指向上游仓库，因此在每次会话首次执行 `gh issue create` 之前，先用 `gh repo view --json nameWithOwner` 检查目标仓库；若不是用户自己的仓库，需先向用户确认。

## 将 Pull Request 作为 Triage 入口

**PRs as a request surface: no.** _（若本仓库将外部 PR 视为功能请求，请将其改为 `yes`；`/triage` 会读取此标记。）_

当设置为 `yes` 时，PR 与 Issue 使用相同的标签和状态流转，对应命令改用 `gh pr`：

- **读取 PR**：先执行 `gh pr view <number>`，再执行 `gh pr view <number> --comments`（非 TTY 环境下 `--comments` 仅输出评论而不含正文），并用 `gh pr diff <number>` 查看 diff。
- **列出待 triage 的外部 PR**：`gh api --paginate 'repos/{owner}/{repo}/pulls?state=open' --jq '.[] | select(.author_association | IN("OWNER","MEMBER","COLLABORATOR") | not) | {number, title, author: .user.login, author_association, labels: [.labels[].name]}'`。
- **评论 / 打标签 / 关闭**：`gh pr comment`、`gh pr edit --add-label`/`--remove-label`、`gh pr close`。

GitHub 的 Issue 和 PR 共用同一套编号空间，因此单独出现的 `#42` 可能是其中任意一种：优先用 `gh pr view 42` 解析，失败再回退到 `gh issue view 42`。

## 当 skill 要求“发布到 issue tracker（publish to the issue tracker）”时

创建一个 GitHub Issue。

## 当 skill 要求“获取相关工单（fetch the relevant ticket）”时

按上方**读取 Issue** 的方式读取。

## Wayfinding 操作

供 `/wayfinder` 使用。**地图（map）**是一个主 Issue，**子工单（child）**作为其子 Issue。

- **地图（Map）**：带有 `wayfinder:map` 标签的单个 Issue，正文记录 Notes / Decisions-so-far / Fog。创建命令：`gh issue create --label wayfinder:map`。
- **子工单（Child ticket）**：以 GitHub sub-issue 形式关联到地图 Issue（见**将 Issue 设为父 Issue 的子 Issue**）。若未启用 sub-issues，则将子工单加入地图正文的任务列表，并在子工单正文顶部注明 `Part of #<map>`。标签格式为 `wayfinder:<type>`（`research`/`prototype`/`grilling`/`task`）。认领后将该工单分配给负责的开发者。
- **阻塞依赖（Blocking）**：见上方操作约定中的**阻塞依赖**。
- **前沿查询（Frontier query）**：按地图顺序筛选出未分配负责人且无未关闭阻塞项的开放子工单，取第一项：`gh api --paginate repos/{owner}/{repo}/issues/<map>/sub_issues --jq '.[] | select(.state == "open" and (.assignees | length) == 0 and .issue_dependencies_summary.blocked_by == 0) | "#\(.number) \(.title)"'`。若未启用 sub-issues，则改为读取地图任务列表中的子项，并排除已有负责人或 `Blocked by` 中仍有未关闭 Issue 的项。
- **认领（Claim）**：`gh issue edit <n> --add-assignee @me`，作为会话中的首次写操作。
- **完成（Resolve）**：先执行 `gh issue comment <n> --body "<answer>"`，再执行 `gh issue close <n>`，最后将上下文指针（要点摘要 + 链接）追加到地图的 Decisions-so-far 中。
