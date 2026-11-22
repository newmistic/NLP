# 角色 A  — 开场与介绍（Session + Communication）

> 定位：整组展示的开头。老师要的三件事（方法 / 结果 / 反思）里，这一部分属于「方法」的场景铺垫，不是重点，所以只交代清楚产品是什么、我这一层做了什么，然后把重点交回给后面和现场跑出来的结果。 讲的时候可以直接让群任务先跑起来，讲到「暂停恢复」时它大概率已经跑到评审或问是否交付，正好用来翻页。

---

## 1. 这是什么产品

We built a multi-agent collaboration system. A task goes into a room, and four agents with different roles work on it together, with the conversation open the whole way — it is not a box where a request goes in and a file comes out at the end.

There are sixteen agents across four scenes: a software team, a newsroom, a fund team, and a project group. Each one is a folder with a `profile.md` — a name, one line of what it does, the tools it is allowed to call, and the role text that goes into its prompt. The tool list is a real boundary: if an agent asks for a tool that is not on its list, the call is refused and it is told what it may use instead.

我们做了一个多智能体协作系统。任务输入到房间里，四个分工不同的智能体一起做，整个过程对话一直开着——不是把需求丢进一个盒子、最后等它交一个文件出来。

系统里有十六个智能体，分四个场景：软件开发团队、新闻编辑室、证券投资基金团队，还有一个项目组。每个智能体就是一个文件夹加一份 `profile.md`——名字、一句话说明它做什么、它被允许调用哪些工具，还有会写进提示词的角色正文。工具清单是真实存在的边界：申请一个不在清单里的工具，调用会被直接拒绝。

---



## 2. 房间：二十个互不相通的记录

Every scene gets five rooms: four private chats, one per agent, and one group. That is twenty rooms. The records never mix. Each room keeps its own `room.json`, `messages.jsonl` and `tasks.jsonl` on disk, so a question asked privately to the fact-checker never reaches the newsroom group.

每个场景有五个房间：四个单聊，每个智能体一个，再加一个群。一共二十个房间。记录互不相通：每个房间在磁盘上各有一套 `room.json`、`messages.jsonl` 和 `tasks.jsonl`。所以在单聊里问核查员的话，新闻编辑室的群里是看不到的。

---



## 3. 消息

One message format is shared by everything: who sent it, which room, which kind, the content, what it replies to, which task it belongs to, and how long that step took. The kind field is what makes the room readable — chat, task, delegation, question, permission, answer, status, tool result. Only the resume path is allowed to write an answer, so a human reply always comes in through the same door. Content is capped at four thousand characters and marked when it is cut.

所有东西共用一个消息格式：谁发的、哪个房间、什么种类、正文、回复的是哪一条、属于哪个任务、这一步花了多少毫秒。种类这个字段是房间能读懂的关键——chat、task、delegation、question、permission、answer、status、tool result。回答只能由恢复的那条路径写入，所以人的回复永远从同一个门进来。正文最长四千字，超了会截断并做标记。

---



## 4. 单聊与群聊

Single chat is the ordinary case: one person, one agent, and only that agent replies. In a group, several agents share the same room, each with its own role. The task bar at the top shows the states and who owns each one, so it is clear at a glance whether the room is working or waiting.

单聊是常规用法：一个人对一个智能体，只有它会回复。群聊里，几个智能体待在同一个房间里，各管各的角色。顶部的任务条显示各种状态和每个任务的负责人，所以一眼就能看出房间是在干活，还是在等。

---



## 5. 暂停与恢复

Two things stop a room: the agent does not have enough information, or it wants to do something that needs permission — deleting a file, pushing code. The room goes to paused, the question shows up in the conversation, and the input box states what to reply. There is only one pause per room, and while it is paused the only things accepted are an answer and a status line. Once the answer arrives, the room returns to active and carries the pending action and the task id with it, so the work continues from that step, not from the beginning.

有两种情况会让房间停下来：智能体信息不够，或者它想做需要授权的事——删文件、推代码。房间进入 paused，问题出现在对话里，输入框会说明该回复什么。一个房间同时只有一个暂停，暂停期间只接受回答和一条状态消息。这条回答一到，房间就回到 active，并把待办动作和任务 id 一起带回去，所以工作是从停下的那一步接着做，不是从头再来。

---



## 6. 页面

The page is Streamlit. On the left are the four scenes, collapsible, each row with a face, a name, and the last line of that chat. Twenty rooms, and switching between them does not reload the page. As an agent writes, its reply appears while it is being written, then the next one starts; while a turn is running the send button turns into a pause button, so a running turn can be stopped. The plus sign starts a new chat and files the current one away, the clock lists the old ones, and opening one restores the whole conversation.

页面是 Streamlit 写的。左边是四个场景，可以收起展开，每一行有头像、名字和这个房间最近一句话。二十个房间，来回切换不会整页刷新。智能体写的时候，回复是边写边出现的，写完一条才开始下一条；这一轮在跑的时候，发送按钮会变成暂停按钮，可以把正在跑的这一轮按停。加号开一段新对话并把当前这段收起来，时钟图标列出旧的对话，点开就把整段恢复回来。

---



## 现场提示

- 上台前：`streamlit run src/ui/app.py` 先起来，点进 All agents，把群任务的题目粘进去回车，再开始讲第 1 段。讲到第 5 段时它通常已经停在「Deliver this result?」或者正在评审，正好现场输入 `yes` 演示恢复。
- 想演示「暂停恢复不从头来」：让 Coder 写文件时被 `delete_file` 或 `git_push` 拦一次，回答 `yes` 之后它从原来那一步继续，任务条上任务 id 不变。
- 时间紧就砍第 2、3 段（房间数、字段细节），保留 1、4、5、6 段。

---



## 附：分工说明


| 人   | 模块                                 | 一句话                       |
| --- | ---------------------------------- | ------------------------- |
| A   | Session + Communication            | 智能体身份、房间、消息、单聊、群聊、暂停恢复、页面 |
| B   | Context + Memory + Evolution       | 上下文组装、长短期记忆、经验写入与更新       |
| C   | Tools + Sandbox                    | 搜索、文件、代码执行、Git、工作目录隔离     |
| D   | Orchestrator + Skills + Evaluation | 任务拆分与调度、场景配置、性能评测         |


