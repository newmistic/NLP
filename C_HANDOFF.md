# 给 C 的工具与沙箱交接

## 本轮联调

最新版已有写文件、搜索、运行和测试等工具。离线检查确认，课程三组的 12 个角色目前都是 `工具：无`。请 C 确认权限清单，并与角色配置维护者一起更新 `agents/<角色>/profile.md` 的 `工具：` 一行。D 按已配置的权限派发和执行。

| 角色 | 本轮需要的工具 |
| --- | --- |
| `dev` 软件开发 | `list_files`、`read_file`、`write_file`、`edit_file`、`run_python` |
| `qa` 测试工程师 | `list_files`、`read_file`、`run_tests` |
| `release` 发布经理 | `list_files`、`read_file`、`write_file` |
| `reporter` 记者、`fact_checker` 事实核查 | `search`、`fetch_url` |
| `editor` 编辑、`marketing` 市场专员 | `list_files`、`read_file`、`write_file`、`edit_file` |
| `research` 投研分析师 | `search`、`fetch_url` |
| `risk` 风险经理 | `list_files`、`read_file`。需要独立核验外部来源时配置 `search`、`fetch_url` |

`lead`、`chief_editor` 和 `fund_manager` 的协调工作可用会话完成。发布需要版本管理时按需配置 `git_commit`。若开放 `delete_file` 或 `git_push`，沿用当前逐次人工确认，推送使用团队批准的远端。

联调时让开发生成产物和测试，QA 从自己的 `handoff/` 运行测试，发布角色写说明。再验证新闻角色能取回来源、基金角色能写出 Markdown 或任务要求的 HTML。

## 工具结果和执行边界

- `run_python` 和 `run_tests` 目前只返回文字，C 已取得的进程退出码没有传给 D。请与公共接口维护者约定结构化结果，至少传 `ok`、`exit_code` 和输出，区分通过、测试失败、没有测试及超时。可以提供兼容入口，继续让旧调用方使用 `run(...)->str`。D 目前把无法确认的工具结果记为未知。
- 文件工具已有路径校验。`run_python` 和 `run_tests` 的子进程目前只设置了工作目录。面向不可信任务开放执行前，请 C 确认进程级隔离，并验证它只能访问授权文件。联调可先在可信的临时工作区进行。
