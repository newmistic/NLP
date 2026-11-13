# 可进化多智能体协作系统

NLP 期末项目。四人一起做一套多智能体协作系统：人下达任务后，几个分工不同的智能体可以私聊、也可以在同一个群里把任务做完。它们各自查资料、改文件、跑代码，遇到没说清的地方或关键操作就停下来问人，并把做过的成败留成经验，下次同类任务接着用。

现在仓库里是一套能跑的演示，也是大家共用的接口。四个智能体是 Planner、Researcher、Coder、Reviewer。模型用 `.env` 里留下的那一套，HKGAI 或 DeepSeek，两套不要同时打开。消息、任务和工具返回的格式已经定在代码里，后面按这个一起开发和联调。

## 目录

```
├── agents/
│   ├── planner/profile.md       # 理解需求、拆分任务
│   ├── researcher/profile.md    # 查资料、找方案
│   ├── coder/profile.md         # 实现功能
│   └── reviewer/profile.md      # 验证结果，不通过则退回修改
├── src/
│   ├── models.py                # 消息、任务、工具返回
│   ├── session/                 # 房间、消息、暂停、历史
│   ├── orchestrator.py          # 单聊和群聊的推进
│   ├── context.py               # 组装提示词
│   ├── memory.py                # 经验读写
│   ├── tools.py                 # 搜索、文件、Python、Git
│   ├── sandbox.py               # 工作目录隔离
│   ├── llm.py                   # HKGAI 或 DeepSeek 调用
│   └── ui/                      # Streamlit 页面
└── tests/
    └── fixtures/                # 消息、任务、工具返回的示例
```

运行记录在 `data/rooms/<房间 id>/`，不提交。每个房间有 `room.json`、`messages.jsonl`、`tasks.jsonl`。

## 环境

用 `requirements.txt`：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

或用 `uv sync`：

```powershell
uv sync
copy .env.example .env
```

`.env` 里有 HKGAI 和 DeepSeek 两套。用哪一套就保留那一套，把另一套整段注释掉。仓库只提交 `.env.example`。

## 运行

```powershell
streamlit run src/ui/app.py
```

第一次打开中间是空白页。点左侧一个名字才进入那个房间，并开始一轮新对话。这个房间里还留着的上一轮会先收进历史。

侧边栏有五个房间：

- Direct: Planner
- Direct: Researcher
- Direct: Coder
- Direct: Reviewer
- Group: All agents

四个单聊和群聊的记录互不相通。

群任务通过 TaskDispatcher 保存父任务与三个子任务的状态。人工澄清或工具授权后继续原阶段，沿用任务 ID；终结时按角色写入经验。完整的 B/D 联调测试见 `tests/test_memory_dispatch.py`，真实模型的受控记忆读取验证可运行 `python -m scripts.verify_memory`，配置与结果说明见 [记忆接口文档](docs/memory-evolution.md)。

最小的群聊可以这样试：

1. 点 Group 里的 All agents。
2. 在底部输入框贴上这一句：`Write a file named hello.py that prints Hello.`
3. 等回复逐条流式出现。模型每写出一段，这条消息就跟着变长。这一轮还在进行时，输入框右侧的发送按钮会变成暂停。点它会停掉正在生成的这一段。
4. 出现 “Deliver this result?” 后，在输入框回复 `yes` 交付，或 `no` 停在这里。
5. 交付后，文件在 `agents/coder/workspace/hello.py`。Reviewer 不能打开 Coder 的目录；调度器把文件内容抄进评审说明。

点右上角的历史图标只列出可选记录。点其中一条，那次对话会一次全部显示，可以接着聊。历史记录一次显示。新一轮是流式输出，模型正在生成的内容会一边写一边出现。

## 测试

```powershell
pytest
```

测试不读取 API 密钥。

## 现在能做的

四个智能体可以分别单聊，也可以在全员群聊里协作。身份写在 `agents/<名字>/profile.md`。


| 智能体        | 文件                             | 做什么           |
| ---------- | ------------------------------ | ------------- |
| Planner    | `agents/planner/profile.md`    | 理解需求、拆分任务     |
| Researcher | `agents/researcher/profile.md` | 查资料、找方案       |
| Coder      | `agents/coder/profile.md`      | 实现功能          |
| Reviewer   | `agents/reviewer/profile.md`   | 验证结果，不通过则退回修改 |


群聊里丢一个任务后，按固定顺序推进：Planner 拆成给 Researcher 和 Coder 的两段并写下委派，Researcher 查资料，Coder 在自己的目录里实现，Reviewer 验证。每一步说什么、调用哪个工具，由模型当场决定。不通过会退回 Coder 改一次。最后停下来问是否交付。评审通过且人明确批准后才记为成功；评审未通过时不写成成功经验。各参与者的经验写进自己的 `agents/<名字>/memory/mem_*.md`，下次提示词只展示相关经验标题和引用，需要正文时再读取。私聊回复也会记录，但不等同于已验证完成任务。

单聊只和那一个智能体说话。信息不够时可以暂停提问。`delete_file` 和 `git push` 会先请求许可。一个房间同时只有一个暂停；已经暂停时再次暂停，原来的问题保持不变。暂停时只接受人的回答和一条状态消息。

模型两套都可调用。HKGAI 默认是 `https://api1.hkgai.net/v1` 和 `t2_hkgai-v3_fp8_1m_e7`。DeepSeek 默认是 `https://api.deepseek.com` 和 `deepseek-chat`。`.env` 里只留一套密钥。

## 前端已实现

页面在 `src/ui/`。界面文字是英文。

- 第一次打开是空白页。左侧列出四个单聊和全员群聊，带图标、名字和最近一句预览。点一个房间才进入，并开始新对话。这个房间里还留着的上一轮会先收进历史。左侧栏可以收起，也可以再拉开。
- 左上角是标志和 Evolving Agents。人在页面上显示为 Me，头像是 M。
- 右上角加号把当前这轮收进历史并清空。时钟图标只列出历史标题；再点一次时钟，列表收起。点开一条后，整段对话一次显示，可以接着聊。
- 新一轮对话是流式输出：模型每写出一段，页面上的这条消息就跟着变长，大约每 0.2 秒刷新一次。当前这条写完，下一条再出现。智能体消息旁边显示这一步用了几秒。这一轮还在进行时，记录底部有一行 Working…。
- 进行中时，输入框右侧的发送按钮变成暂停。点下去会停掉正在生成的这一段，页面不整页刷新。切换房间、新对话和打开历史同样留在当前页。
- 问是否交付或要不要许可时，问题写在对话里，并说明在输入框回复 yes 或 no。要交付时，输入框提示 Type yes to deliver, or no to stop。



## 一起开发

消息、任务、工具返回的字段在 `src/models.py`，示例在 `tests/fixtures/`。房间、消息、任务只通过 `src/session/api.py` 读写。前一个人还没做完时，按这些字段和示例继续写自己的部分，缺的实现用假返回值。系统集成和调试后面一起做。

字段若要改，同时改 `src/models.py` 和 `tests/fixtures/`。

## 共享数据格式

时间用带时区的 ISO 8601，例如 `2026-10-24T10:05:00+08:00`。id 是前缀加四个十六进制字符，例如 `msg_7f3a`。单条消息正文最长 4000 字，超出截断并在末尾加上 `…已截断`。

消息 `kind`：`chat`、`task`、`delegation`、`question`、`permission`、`answer`、`status`、`tool_result`。`answer` 只能由 `resume_room` 写入。智能体消息可以带 `elapsed_ms`，表示这一步用了多少毫秒；没有这个字段就不当作计时。

```json
{
  "id": "msg_7f3a",
  "room_id": "room_group",
  "sender": { "id": "agent:planner", "kind": "agent", "name": "Planner" },
  "kind": "delegation",
  "content": "请 Researcher 查实现方案，结论发回群里。",
  "reply_to": "msg_7f39",
  "task_id": "task_01",
  "created_at": "2026-10-24T10:05:00+08:00"
}
```

任务 `status`：`pending`、`running`、`blocked`、`done`、`failed`。`assignee` 是成员 id。

```json
{
  "id": "task_01",
  "room_id": "room_group",
  "parent_id": null,
  "title": "查出实现方案",
  "goal": "根据需求给出可执行的实现方案，写成 markdown",
  "assignee": "agent:researcher",
  "status": "running",
  "created_by": "agent:planner",
  "result": null,
  "created_at": "2026-10-24T10:05:00+08:00",
  "updated_at": "2026-10-24T10:05:00+08:00"
}
```

工具返回的约定字段如下。当前 `src/tools.py` 的 `run` 返回一段短文本；要给人看时，再发一条 `kind` 为 `tool_result` 的消息。

```json
{
  "id": "tool_01",
  "task_id": "task_01",
  "agent": "agent:researcher",
  "tool": "search",
  "ok": true,
  "output": "检索到 3 条与实现方案相关的摘要。",
  "error": null,
  "artifacts": ["notes/pricing.md"],
  "started_at": "2026-10-24T10:06:00+08:00",
  "finished_at": "2026-10-24T10:06:02+08:00"
}
```

房间暂停时 `pause` 为：

```json
{
  "reason": "permission",
  "question": "coder 要删除 workspace 里的 draft.md，是否允许？",
  "asked_by": "agent:coder",
  "task_id": "task_09",
  "pending_action": { "tool": "delete_file", "path": "draft.md" },
  "created_at": "2026-10-24T10:20:00+08:00"
}
```

`reason` 只有 `clarify` 和 `permission`。人回答后，`resume_room` 返回这条 `answer`、原来的 `task_id` 和 `pending_action`。

## 调用接口

B 模块的上下文预算、记忆检索、按需披露、经验版本更新和与 D 的接入方法见 [记忆与进化说明](docs/memory-evolution.md)。`build(agent_id, room_id, instruction)` 原有调用方式保留；新增 `observations` 参数用于可裁剪的工具/材料返回，避免它们挤掉当前任务。

都在 `src/session/api.py`。写失败时抛出 `RoomNotFound`、`NotMember`、`RoomPaused`、`InvalidRoom`。


| 函数                                         | 作用                                     |
| ------------------------------------------ | -------------------------------------- |
| `ensure_default_rooms(human)`              | 保证四个单聊和全员群聊存在                          |
| `create_room(kind, title, members, scene)` | 新建单聊或群聊                                |
| `get_room(room_id)`                        | 读取房间，含暂停状态                             |
| `post_message(...)`                        | 追加一条消息                                 |
| `list_messages(room_id)`                   | 按时间返回这个房间的全部发言                         |
| `list_recent(room_id, n)`                  | 最近 n 条，只来自这个房间                         |
| `pause_room(...)`                          | 写入问题并把房间改为 `paused`                    |
| `resume_room(room_id, human_id, content)`  | 写入回答并恢复为 `active`                      |
| `set_status(room_id, status, note)`        | 写入 `active`、`done` 或 `stopped`，并追加状态消息 |
| `upsert_task(task)`                        | 新建或更新任务                                |
| `list_tasks(room_id, status=None)`         | 列出这个房间的任务                              |


页面在保存人的发言后，在后台调用 `handle_turn(room_id)`，好让回复一条一条出现。单聊只让该房间的那一个智能体发言。群聊按上面的固定顺序推进。

已有工具：`search`、`fetch_url`、`read_file`、`write_file`、`append_file`、`edit_file`、`list_files`、`delete_file`、`run_python`、`run_tests`、`git_commit`、`git_push`。文档类产出只用 `.md` 和 `.txt`，`write_file` 和 `append_file` 会拒绝 `.pdf`、`.docx`、`.pptx` 等专有格式。每个智能体只能碰自己的 `agents/<名字>/workspace/`。评审时由调度器读取 Coder 工作目录里的文件内容，再交给 Reviewer，Reviewer 自己的工具仍然进不了那个目录。
