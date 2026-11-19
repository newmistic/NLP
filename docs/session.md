# 会话、消息和页面

环境、启动和四个场景见 [README](../README.md)。这里是房间里实际会发生什么，以及页面和共用接口。记忆的读取和经验写入见 [记忆与进化](memory-evolution.md)。字段示例在 `tests/fixtures/`。

## 房间

现在有四轮场景，每轮四个单聊和一个群，记录互不相通。身份写在 `agents/<名字>/profile.md`。单聊只和那一个智能体说话。

每一轮先在群里发任务 1，完成后再把任务 2 发到同一个群，让他们带着已有的上下文继续。前三轮没有 Planner，四个人按房间里的顺序各说各的，不替别人发言。项目组这一轮按固定顺序推进：Planner 拆成给 Researcher 和 Coder 的两段并写下委派，Researcher 查资料，Coder 在自己的目录里实现，Reviewer 验证。每一步说什么、调用哪个工具，由模型当场决定。不通过会退回 Coder 改一次，然后再评审。最后停下来问是否交付。评审通过且人明确批准后才记为成功。

信息不够时可以暂停提问。`delete_file` 和 `git push` 会先请求许可。一个房间同时只有一个暂停；已经暂停时再次暂停，原来的问题保持不变。暂停时只接受人的回答和一条状态消息。人回答后房间回到 `active`，原来的待办动作一并交回。

各参与者的经验写进自己的 `agents/<名字>/memory/mem_*.md`。私聊回复也会留下记录，但不算已验证完成的任务。文档只用 `.md` 和 `.txt`。每个智能体只能碰自己的 `agents/<名字>/workspace/`。评审时由调度器读取 Coder 工作目录里的文件，再交给 Reviewer，Reviewer 自己的工具进不了那个目录。

模型用 `.env` 里的 HKGAI 或 DeepSeek，只留一套密钥。

## 四轮怎么试

侧边栏从上到下就是这四轮。点进该轮的群，在底部输入任务。回复逐条出现时，发送按钮会变成暂停。这一轮的任务 2 发在同一个群里，不要另开一组。

| 轮次 | 群 | 任务 1 | 任务 2 |
| --- | --- | --- | --- |
| 软件开发 | Software team | 会议室预订系统 | 房间使用情况仪表盘 |
| 新闻编辑室 | Newsroom | 初始新闻报道 | 事实核查：AI 写作检测器 |
| 证券投资基金 | Fund team | 模拟投资方案 | 半导体行业分析幻灯片 |
| 项目组 | All agents | 人在群里下达 | 同一群里接着做 |

项目组如果出现 “Deliver this result?”，回复 `yes` 交付，或 `no` 停在这里。让 Coder 写 `hello.py` 时，文件在 `agents/coder/workspace/hello.py`。

## 页面

页面在 `src/ui/`，界面文字是英文，标题是 Evolving Agents。人显示为 Me。头像是同一套会动的脸，同一个人每次都一样；群的头像是这四个人的脸拼在一起。

第一次打开是空白页，中间写着 Select an agent to start a new chat。左侧按 Software、Newsroom、Fund、Project 分组，组可以展开或收起。每一行有头像、名字和最近一句。点进一个还没打开的房间，会把上一轮收进历史，再开始新的一轮。左侧栏可以收起。

对话标题下面，单聊是这个角色做什么，群聊是四个人的名字。右上角加号把当前这轮收进历史并清空。时钟只列出历史标题和时间；再点一次，列表收起。点开一条后，整段对话一次显示，可以接着聊。没有更早的记录时显示 No earlier chats。

群聊顶部有任务条，状态是 Pending、Running、Waiting、Done、Failed，旁边是任务名和负责人。人的发言在右边，智能体在左边。任务、委派、状态和工具结果会标出 Task、Delegation、Status、Tool。智能体消息旁边显示这一步用了几秒。

新一轮是流式输出，大约每 0.2 秒刷新一次。当前这条写完，下一条再出现。进行中时，记录底部有一行 Working…，发送按钮变成暂停。切换房间、新对话和打开历史留在当前页，不整页刷新。

问是否交付时，问题写在对话里，输入框是 Type yes to deliver, or no to stop。问许可时是 Type yes to allow, or no to refuse。普通提问时是 Type your answer。

## 字段

时间用带时区的 ISO 8601，例如 `2026-10-24T10:05:00+08:00`。id 是前缀加四个十六进制字符，例如 `msg_7f3a`。单条正文最长 4000 字，超出截断并在末尾加上 `…已截断`。

消息 `kind`：`chat`、`task`、`delegation`、`question`、`permission`、`answer`、`status`、`tool_result`。`answer` 只能由 `resume_room` 写入。智能体消息可以带 `elapsed_ms`，表示这一步用了多少毫秒。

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

任务 `status`：`pending`、`running`、`blocked`、`done`、`failed`。`assignee` 是成员 id，子任务用 `parent_id` 挂到总任务上。

暂停 `reason` 只有 `clarify` 和 `permission`，对应消息种类是 `question` 或 `permission`。`pending_action` 原样保存。人回答后，`resume_room` 返回这条 `answer`、原来的 `task_id` 和 `pending_action`。

工具要给人看时，再发一条 `kind` 为 `tool_result` 的短消息。完整输出留在工具返回里，聊天里只放短摘要。

## 接口

都在 `src/session/api.py`，形状在 `src/models.py`。改字段时，这两处和 `tests/fixtures/` 一起改。写失败时抛出 `RoomNotFound`、`NotMember`、`RoomPaused`、`InvalidRoom`。

| 函数 | 作用 |
| --- | --- |
| `ensure_default_rooms(human)` | 保证四个场景的单聊和群聊存在 |
| `create_room(kind, title, members, scene)` | 新建单聊或群聊 |
| `get_room(room_id)` | 读取房间，含暂停状态 |
| `post_message(...)` | 追加一条消息 |
| `list_messages(room_id)` | 按时间返回这个房间的全部发言 |
| `list_recent(room_id, n)` | 最近 n 条，只来自这个房间 |
| `pause_room(...)` | 写入问题并把房间改为 `paused` |
| `resume_room(room_id, human_id, content)` | 写入回答并恢复为 `active` |
| `set_status(room_id, status, note)` | 写入 `active`、`done` 或 `stopped`，并追加状态消息 |
| `upsert_task(task)` | 新建或更新任务 |
| `list_tasks(room_id, status=None)` | 列出这个房间的任务 |

页面在保存人的发言后调用 `handle_turn(room_id)`，回复一条一条出现。单聊只让该房间的那一个智能体发言。

已有工具：`search`、`fetch_url`、`read_file`、`write_file`、`append_file`、`edit_file`、`list_files`、`delete_file`、`run_python`、`run_tests`、`git_commit`、`git_push`。`write_file` 和 `append_file` 会拒绝 `.pdf`、`.docx`、`.pptx`。

角色只能调用自己 `profile.md` 中列出的工具。跨阶段产物通过接收角色工作区的 `handoff/` 快照传递，不开放其他角色的工作目录。

`run_python` 和 `run_tests` 可通过 `run_execution()` 返回含 `ok`、`exit_code`、`output`、`status` 的结构化结果；原 `run()` 仍返回文本。子进程只以对应工作区为当前目录并设置超时，这不是操作系统级进程隔离，只能用于可信代码和可信临时工作区，不能据此执行不可信任务。
