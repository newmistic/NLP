# B 模块：上下文、记忆与经验更新

上下文、记忆和经验更新模块沿用现有消息、任务模型及文件沙箱。调度器已接入 TaskDispatcher，并使用任务 ID 关联进度、执行证据和长期经验。

## 运行与验证

```powershell
python -m pytest -q
# 单独演示：第一次失败经验，在第二个同类任务中被模型按需读取
python -m pytest -q tests/test_evolution.py::test_model_reads_previous_experience_in_second_task
```

测试使用临时目录和模拟模型，不需要 API 密钥。实际运行使用现有 Streamlit 入口及模型配置。

## 1. 上下文

`src/context.py` 的兼容入口：

```python
build(agent_id, room_id, instruction,
      task_id=None, window=12, max_chars=16000, memory_limit=3,
      observations="", observation_limit=8000)
```

返回值仍是 `list[dict[str, str]]`。新增项为仅限关键字参数。

- 构造前检查 agent 是否是房间成员。宿主提供 agent_id 与 room_id，不接受模型替换它们。
- 固定部分包括身份、允许工具、当前任务，以及最新人的消息；最新消息是澄清/授权回答时，还保留原始任务。
- 注入一行实时任务进度，默认最多 3 条相关记忆标题/引用和最近 12 条消息。
- 默认不注入记忆正文。历史材料放在 user 内容中，系统说明要求把它们视为数据。
- 失败总结只采用当前子任务的发言和工具输出，并附上本计划的审核结论；同房间其他任务的旧输出不会混入这次失败证据。
- 同一阶段反复请求未变化的进度或已读记忆时，调度器会要求先完成实际操作。正文被裁剪或版本改变时仍可重新读取；限制用于打断无进展循环，不关闭记忆能力。
- `observations` 放工具和材料返回，保留最近最多 8000 字符，并受剩余总预算限制；旧工具结果可以裁剪，当前任务不静默裁剪。
- 文件工作阶段使用 48000 字符总预算和最多 36000 字符工具材料预算；审核使用 64000/48000，以便对照多文件、来源和修改要求。普通对话保留原默认值。`observation_limit=0` 可关闭工具材料注入，调整上限仍受总预算约束。审核按依赖文件的实际分页数分配 16 到 40 个动作，澄清或工具许可后恢复审核时也使用同一规则。
- 总预算是两个消息 content 的字符数，不是精确 token 数；单条历史消息最多展示 1500 字符。目录、历史和工具结果均遵守剩余预算。
- 如果身份与当前请求本身已经超过预算，明确抛出 ValueError；D 可在边界捕获后报告请求过长或提高配置，不能悄悄删除用户要求。

使用者可将 `memory_limit=0` 关闭记忆目录，用于对照实验。若要完全关闭记忆，需要 D 同时禁用 context 动作的 memory 引用和任务结束后的写入，而不能只隐藏目录。

## 2. 渐进式披露

所有角色（包括没有外部工具的 Planner）可输出：

```json
{"type":"context","ref":"memory:mem_实际ID"}
```

支持的引用：

| 引用 | 返回 |
| --- | --- |
| `memory:mem_...` | 当前 agent 的指定经验，最新版本 |
| `progress` | 当前房间任务完整进度 |
| `message:msg_...` | 当前房间指定的一条发言，包括窗口外的发言 |
| `history:conv_...` | 当前房间指定归档对话的消息引用目录 |
| `history:conv_...:msg_...` | 指定归档对话中的一条消息 |

`read_material(agent_id, room_id, ref, max_chars=4000)` 一次只读取一个引用；正文默认最多 4000 字符，截断时有标记。记忆正文优先展示结果与下次策略，再展示任务及证据节选，避免长任务或工具输出把策略挤出预算；磁盘上的完整版本不受影响。上下文提供少量旧消息和归档对话引用，可先读目录，再点名正文。归档 ID 严格校验，不接受任意磁盘路径。

context 是宿主提供的只读能力，不经过普通 workspace 文件工具。`_model_action` 必须将 context 和 tool/pause 一样直接返回，不能把它转成 plan/review 的兜底回复；`_run_agent` 执行它并占用现有步骤预算。这保证权限不依赖提示词，也避免无上限地读取材料。

## 3. 长期记忆

本轮读取状态、缓存失效规则及实测见 [记忆读取复用说明](memory-read-cache.md)。同版本正文已经在当前提示词中时复用；正文被裁剪或文档更新后重新获取。读取状态随任务检查点恢复。

目录为 `agents/<角色>/memory/mem_<哈希>.md`。每份文档包含 JSON 格式的元数据代码块和可读正文；文件扩展名是 Markdown。

```python
save_memory(agent_id, title=..., task=..., outcome=..., next_time=...,
            evidence=[...], event_id=..., room_id=..., task_id=...,
            tags=(...), topic=None)
search_memories(agent_id, query, limit=3)
read_memory(agent_id, memory_id, version=None)
restore_memory(agent_id, memory_id, version, event_id="restore:...")
memory_changes(agent_id)
```

行为：

- ID 由 agent 与主题生成；模型不能传路径，也不能通过引用指定其他角色。
- 中英文关键词匹配。中文采用双字片段；英文过滤常见停用词，按标题、标签、任务和策略加权，时间用于辅助排序。原始证据保留供审计与显式读取，不参与关键词打分，防止长网页和工具日志中的偶然词汇污染检索。
- 不相关经验不强行填满目录；空 query 才返回最近候选。它是轻量关键词检索，不是语义向量检索。
- 同一 agent 的相同 event_id 重复提交不写入。相同规范化任务或相同显式 topic 新事件会增加版本。
- 相似但措辞不同的任务可以互相检索；若希望合并为一条经验，需要宿主提供一致 topic。没有启用自动语义去重，以免错误合并不同任务。
- 所有版本和事件 ID 在同一文件中原子替换。线程锁防止同一应用进程并发覆盖；当前不支持多个独立进程同时写同一份记忆。
- 最新版本作为有效正文。恢复旧版本会新增一版，旧的错误版本仍能审计。
- 检索跳过损坏文档并记录日志；不会用新记录覆盖已经损坏的同 ID 文档。直接读取损坏正文会失败，调度接入会返回材料不可用。
- 目录、文件及 agent home 检查解析后的位置，拒绝越界链接。普通文件工具仍无法写 memory。

兼容入口 `add_lesson`、`recent`、`format_lessons` 保留，但新任务不要再用角色简介充当经验。旧 `lessons.jsonl` 使用 `migrate_legacy(agent_id)` 显式迁移：可重复运行、跳过坏行、保留原文件作为备份；迁移前旧 JSONL 不参与新的检索。索引无独立文件，每次从当前文档生成。

## 4. 经验更新

`src/evolution.py` 提供供 D 调用的结构化入口：

```python
from src.evolution import TaskTrace, update_memory

trace = TaskTrace(
    room_id="room_group", task_id="实际任务ID",
    goal="处理 CSV 缺失值", status="failed",
    evidence=("run_python: ValueError missing values",),
    topic="csv-input-validation", tags=("CSV", "缺失值"),
)
change = update_memory("agent:coder", trace)
```

TaskTrace 是宿主接口，不直接暴露给模型。D 负责保证任务状态、参与者和证据真实，并提供适当的角色执行轨迹。B 检查房间成员、终态和非空证据。

允许状态：`done`、`failed`、`stopped`、`replied`。pending/running/blocked 等状态拒绝写成经验。`replied` 明确表示回复已记录，未独立验证任务完成。

默认按实际证据生成规则摘要：超时、缺失输入、失败复核、执行/测试复用等；没有足够证据时使用保守策略，不声称已经找出根因。可传入 `next_time`，或提供 `summarizer(trace) -> str` 接入 D 的统一模型；总结器失败会记录日志并保留事实兜底。默认不额外调用模型、不增加 API 费用。

失败或停止记录中还识别动作格式、空模型输出、连接故障、限流、检索无结果、来源不可访问、未收集到测试和缺失值等通用信号。标题标注观察到的问题，标签参与后续检索，下次策略给出对应检查步骤。识别信号不等于已经证明根因；成功记录中曾被修复的中间错误不会因此生成失败标题。宿主或总结器提供的非空策略仍优先保留。

默认事件 ID 为 room/task/status；任务失败后重试成功能生成新版本，同一终态重复回调不会重复写入。显式 event_id 可支持 D 的运行/重试编号。

## 5. 当前演示中的自动接入

- 私聊最终回复：记录当前角色自己的输出与工具结果，状态为 replied。
- 私聊等待澄清或授权：不写完成经验；恢复后仍归属原始请求。
- 群任务：只有评审通过且人明确批准交付才记录 done；只写实际发言参与者。
- 评审失败后即使人批准交付，也不会写成成功经验。
- 评审必须是布尔值 `true`；字符串、数字或普通文本不能推断为通过。授权采用完整词匹配。
- 各角色保留自己的轨迹；群聊公开的评审结论同时作为验收证据，帮助下次改进。
- 模型调用异常会记录失败，包括在首次输出之前发生的异常；普通失败回调只对已有参与者写经验。
- 总结、记忆写入或进度视图落盘失败会记日志，不改写原任务结果。若需要评测严格记录写入失败次数，D 应使用返回值及日志统计。

## 6. 进度与生命周期

`render_progress(agent_id, room_id, task_id=None, full=False)` 实时查询 A 的 Task；B 不维护另一套任务调度状态。`sync_progress(room_id)` 在当前调度器每轮结束时保存：

- `data/rooms/<room_id>/progress.md`：本房间完整任务视图。
- `data/rooms/<room_id>/progress_archive/<任务哈希>.md`：终态任务快照。
- `agents/<角色>/workspace/progress/<room_id>.md`：个人任务视图。

个人进度按房间分文件，避免固定 `workspace/progress.md` 被两个房间覆盖。运行时提示词始终读实时 Task，因此新会话清空 Tasks 后不会继承旧进度文件；旧归档可保留审计。A/D 必须在任务状态变化后调用 sync_progress，特别是未经过当前 handle_turn 的其他入口。上述运行数据均在现有忽略规则范围内。

## 7. 调度接入与验证

调度器通过 build 的 task_id 和 observations 参数传入当前任务与可裁剪的工具结果。人工暂停时，任务 ID、当前指令、剩余步骤和 observations 随检查点保存，恢复后继续原阶段。

`record_plan(room_id, parent_id)` 根据父任务终态和对应子任务生成经验：

- 父任务 done：各实际参与者保存成功记录。
- 父任务 failed：在失败发生时保存；未启动的下游角色不写经验，后续交付回答不重复保存。
- 人明确拒绝交付：保存 stopped，不能记为成功。
- 等待人工澄清、工具授权或正常交付确认：父任务未终结，不保存完成经验。

每条经验关联对应角色的子任务目标、task_id、阶段结果及公开评审结论。事件 ID 包含父任务、子任务与终态，防止不同计划串写。相同事件重复回调不新增版本。

`record_tool_result` 保存 C 工具返回的完整字符串到房间 `tool_trace.jsonl`，按 task_id 和 agent_id 关联；聊天预览仍为前 500 字符。群任务的普通工具与获准工具都记录。执行类工具通过 `run_execution()` 提供真实 `ok` 和 `exit_code`，调度事件同步保存；其他工具仍保留原始返回字符串，不额外猜测成功状态。

真实模块联调测试：

```powershell
python -m pytest -q tests/test_memory_dispatch.py
```

它使用真实 Session、TaskDispatcher、Context 和 Memory，只替换模型和外部工具，覆盖任务归属、暂停恢复、终态、幂等、完整证据和未参与角色隔离。原 D 测试继续负责调度状态机；其 mock 边界已适配新增接口。

真实模型受控验证：先在忽略提交的 `.env` 中只启用一套课程模型配置，然后运行：

```powershell
python -m scripts.verify_memory
```

脚本在临时目录中运行首次 CSV 均值任务，按标准答案记录成败并保存经验；随后用另一组输入分别运行关闭记忆与开启记忆的版本。是否按需读取由共用上下文规则引导，任务本身不另加读取指定记忆的指令。记录实际读取引用、数值正确性、调用次数及耗时。原始结果保存在 `data/results/memory_check_*.json`，不包含 API 密钥。退出码 0 表示三次计算均正确且实际读取过记忆；1 表示结果或读取未通过；2 表示模型配置或连接不可用。

这是已知验收条件下的受控冒烟测试，能够验证读取链路，不能证明自主学习或普遍性能提升，也不能替代 D 的群聊 harness。运行记录应标明模拟模型或真实模型；未配置密钥时不产生真实验证结论。

进一步检查“失败经验 → 后续读取 → 实际执行”的完整链路：

```powershell
python -m scripts.verify_recovery
```

它先运行一个会把数值缺失标记误计入均值的真实 Python 程序，确认断言失败后保存执行证据及数据约定；后续在同一角色的新私聊中处理另一份 CSV，不携带原房间消息。缺失标记随机生成，只在前一条记忆的任务详情中说明。检查必须同时满足：实际读取经验正文、Python 工具以 0 退出且输出正确、最终答案与当前输入及约定一致。打印正确答案但随后异常退出不能通过。报告写入 `data/results/memory_recovery_*.json`。

这个受控检查验证跨会话经验读取与采用，不代表老师三场景整体通过，也不单独证明普遍性能提升。
