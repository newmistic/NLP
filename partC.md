# 任务 C：Tools + Sandbox —— 工作说明与交接文档

> 负责人：zqt。本文档给 Kimi Code 使用：前两节说明背景和已完成的工作，第三节是接下来要实现的任务。

## 1. 课程要求（Action Space / File Format Constraints）

### 2.3 Action Space (Tool Integration)

Agents must be equipped with tools to interact with the external world. Required capabilities:

- Internet search and data retrieval.
- File system operations (Read, Generate, Update, Delete).
- Writing, testing, and executing code (e.g., Python scripts).
- Version control operations (Committing and pushing code to GitHub).

### 2.4 File Format Constraints

Do NOT implement parsing or generation for complex proprietary formats (PDF, Word/DOCX, PowerPoint/PPT). All document-related tasks and outputs must strictly use plain-text formats: Markdown (.md) and Plain Text (.txt).

### 分工

任务 C：Tools + Sandbox，负责搜索、文件、代码执行、Git 工具和权限隔离。涉及文件：

- `src/tools.py` —— 工具实现与分发入口 `run(agent_id, name, args, approved=False)`
- `src/sandbox.py` —— 路径隔离：`resolve()` / `workspace()` / `set_agent_root()`
- `agents/<名字>/profile.md` —— 每个智能体的工具白名单（orchestrator 按此校验）
- `tests/` —— 测试（本任务的待完成部分）

## 2. 已完成的工作（2026-10-28，勿重复实现）

### 2.1 `src/tools.py` 新增 4 个工具

| 课程要求 | 工具 | 行为 |
|---|---|---|
| data retrieval | `fetch_url` | 参数 `url`。抓取网页，剥掉 script/style 和 HTML 标签，返回纯文本，截断 4000 字。非 http(s) 或空 URL 返回错误文案。只用标准库 |
| 文件 Update | `edit_file` | 参数 `path, old, new`。在文件内替换第一处 `old` 为 `new`；文件不存在 / 文本未找到 / `old` 为空时返回错误文案 |
| 文件 Update | `append_file` | 参数 `path, content`。追加写入，自动创建父目录 |
| testing | `run_tests` | 参数 `path`（可选）。在 agent 工作目录跑 `python -m pytest -q`，60 秒超时返回 "Tests stopped after 60 seconds"，输出截断 2000 字 |

### 2.2 文件格式约束（2.4）

`tools.py` 新增 `BLOCKED_EXTENSIONS = {.pdf, .doc, .docx, .ppt, .pptx, .xls, .xlsx}`，`_write` / `_append` 入口检查，命中返回 `Format <ext> is not allowed; use plain-text formats (.md or .txt)`。

### 2.3 工具白名单已同步

- Researcher：`search, fetch_url, write_file, append_file, edit_file, read_file, list_files`
- Coder：`read_file, write_file, append_file, edit_file, list_files, delete_file, run_python, run_tests, git_commit, git_push`
- Reviewer：`read_file, list_files, run_python, run_tests`
- Planner：无工具（保持不变）

### 2.4 README.md

已更新工具清单（12 个工具）和格式约束说明。

### 2.5 已验证

- 自建冒烟脚本 17/17 通过：文件闭环、格式拒绝、权限闸门、沙箱越界、`run_tests` 真实跑通 pytest
- 项目原有测试 `test_session.py` / `test_history.py` / `test_demo.py` 共 18 个全部通过，无回归
- `run()` 公共签名未改，orchestrator 零改动

## 3. 待完成工作（交给 Kimi Code）

### 3.1 必做：新增两个测试文件

新增 `tests/test_tools.py` 和 `tests/test_sandbox.py`。硬性约束：

- **不改任何公共接口签名**（`tools.run`、`sandbox.resolve/workspace/set_agent_root`）
- 每个测试模块开头用 `set_agent_root(tmp_path)` 把沙箱根目录指到临时目录，**绝不能碰真实的 `agents/` 目录**；测试结束不需要清理（tmp_path 由 pytest 管理）
- **不需要 API 密钥、不访问网络**（`search` / `fetch_url` 只测参数校验分支：空 query、空 url、非 http 开头）
- `run_tests` 的用例：在工作目录写一个被测模块和一个 `test_*.py`，断言输出含 `1 passed`；运行环境的 Python 需已装 pytest（项目 requirements 本来就有）
- `git_commit` 用真实 git 跑（`git init` 在临时目录无副作用）；`git_push` 只测未授权分支，不真推
- 完成后 `pytest` 全绿（包括项目原有测试）

`tests/test_sandbox.py` 用例清单：

1. 合法相对路径解析到 `agents/<名字>/workspace/` 之下
2. `..` 越界（如 `../reviewer/workspace/x.md`）抛 `SandboxError`
3. 绝对路径抛 `SandboxError`
4. 空路径 / 纯空白路径抛 `SandboxError`
5. 两个 agent 的工作目录互不可见：coder 写的文件，reviewer 用相对路径读不到（越界报错）
6. `workspace()` 会自动创建目录
7. `set_agent_root(None)` 恢复默认根（注意测试间隔离，避免影响其他用例）

`tests/test_tools.py` 用例清单：

1. 文件闭环：`write_file` → `append_file` → `edit_file` → `read_file` 验证内容 → `list_files` 列出 → `delete_file`（带 `approved=True`）
2. `edit_file`：文件不存在、目标文本不存在、`old` 为空三种错误分支
3. 格式约束：`write_file` 和 `append_file` 对 `.docx` / `.pdf` 返回 not allowed
4. `run_python`：内联 `code` 执行有输出；`path` 执行脚本文件；空 code 返回提示；超时分支可用 `time.sleep(15)` 验证返回 "Stopped after 10 seconds"（注意这会让测试真的等 10 秒，可接受；或 mock subprocess）
5. `run_tests`：含 `1 passed`；无测试文件时的输出不报错
6. 权限闸门：`delete_file` / `git_push` 不带 approved 返回 "Needs permission"；带 `approved=True` 正常执行
7. 沙箱越界经 `tools.run` 返回错误文案而非抛异常（`run` 内部捕获 `SandboxError`）
8. `fetch_url` / `search` 参数校验分支（见上面约束）
9. 未知工具名返回 `Unknown tool: <name>`

### 3.2 应做：小修复（顺带完成，不改接口）

1. **统一 `GATED` 定义**：`{"delete_file", "git_push"}` 目前在 `src/tools.py` 和 `src/orchestrator.py` 各写了一份。改为只在 `tools.py` 定义，`orchestrator.py` 导入使用（`from src.tools import GATED`，删除 orchestrator 本地的重复定义）
2. **修 `_delete`**：目标是不存在的文件时如实返回 `No such file: <path>`；目标是目录时返回错误文案而不是抛 `IsADirectoryError`
3. **`_list` 加上限**：文件列表最多返回 200 条，超出追加一行 `…and N more`
4. **`_git_push` 友好报错**：无 remote 或未配置上游时，把 git 原始 stderr 包装成一句可读的提示（保留关键信息）

以上每改一处，在 `tests/test_tools.py` 补对应用例。

### 3.3 不要做

- 不要改 `run()` 的返回类型（保持返回 str）；`models.ToolResult` 结构化改造暂缓，需团队对齐后再做
- 不要改 `sandbox.py` 的隔离逻辑本身，只补测试
- 不要给工具加新依赖（保持标准库 + 项目现有 requirements）
- 不要动 orchestrator 的群聊推进逻辑和 UI
- 文档类格式约束维持现状：只拦截 `BLOCKED_EXTENSIONS` 里的扩展名，`.py` 等代码文件不受影响

### 3.4 验收标准

1. `pytest` 全绿（新增测试 + 项目原有 18 个非 UI 测试；`test_ui.py` 需要 streamlit，本地环境装了就跑，没装可跳过）
2. 冒烟场景手动过一遍：coder 写 `hello.py` → `run_python` 输出 Hello → `run_tests` 通过 → `delete_file` 未授权被拦 → 授权后删除
3. `git diff` 里不出现对 `src/orchestrator.py` 群聊逻辑、`src/session/`、`src/ui/` 的改动
