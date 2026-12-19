# 可进化多智能体协作系统

[English](README.md) · 简体中文

NLP 期末项目。人下达任务后，几个分工不同的智能体可以私聊，也可以在同一个群里把任务做完。它们各自查资料、改文件、跑代码，遇到没说清的地方或关键操作就停下来问人，并把做过的成败留成经验，下次同类任务接着用。

现在仓库里是一套能跑的演示，也是大家共用的接口。四个场景各自有四个单聊和一个群，记录互不相通。

| 场景 | 群 | 角色 | 任务 1 | 任务 2 |
| --- | --- | --- | --- | --- |
| 软件开发 | Software team | 技术负责人、软件开发人员、测试工程师、发布经理 | 会议室预订系统 | 房间使用情况仪表盘 |
| 新闻编辑室 | Newsroom | 总编辑、记者、事实核查员、编辑 | 初始新闻报道 | 事实核查：AI 写作检测器 |
| 证券投资基金 | Fund team | 基金经理、投资研究分析师、风险经理、市场专员 | 模拟投资方案 | 半导体行业分析幻灯片 |
| 项目组 | All agents | Planner、Researcher、Coder、Reviewer | 人在群里下达 | 同一群里接着做 |

模型用 `.env` 里的 HKGAI 或 DeepSeek，两套不要同时打开。

群聊默认由协调角色根据本次请求生成阶段和依赖，不按房间名称直接套用报道或投资提案流程。角色身份、工具权限和独立验收要求仍然保留。原新闻、基金专用流程仅在服务器环境变量 `NLP_LEGACY_SCENE_WORKFLOWS=1` 时启用，供兼容旧演示使用；正常运行无需设置。

交接只传递本任务依赖阶段保存的文件快照和结果。后续任务需要沿用已确认的交付时，由计划中的 `reuse_delivery` 声明；历史交付作为基线，不能替代当前待审核的版本。保存文件、审核通过和确认交付是分开的状态，缺少文件或明确审核结论时不会记为成功。普通问答可以通过 `produces_artifact=false` 直接回答。

执行工具实际创建或修改的工作区文本文件也会进入待审核快照。最终 `reply` 可以用 `artifacts` 数组明确选择现有交付文件；路径仍受工作区、格式和大小限制。部分更新会保留内容与已验收版本一致的依赖文件，未经记录的变动不会作为旧版依赖自动带入。

消息、任务、暂停和页面的说明见 [会话说明](docs/session.md)。

## 分工

| 人 | 模块 | 负责 |
| --- | --- | --- |
| A | Session + Communication | 单聊、群聊、消息、暂停恢复和页面 |
| B | Context + Memory + Evolution | 上下文、长短期记忆、经验总结和更新 |
| C | Tools + Sandbox | 搜索、文件、代码执行、Git 和权限隔离 |
| D | Orchestrator + Skills + Evaluation | 调度、任务拆解、场景配置和性能评测 |

## 目录

```
├── agents/                      # 四个场景的身份、记忆、工作目录
├── src/
│   ├── models.py                # 消息、任务、工具返回
│   ├── session/                 # 房间、消息、暂停、历史
│   ├── orchestrator.py          # 单聊和群聊的推进
│   ├── task_dispatcher.py       # 群任务的阶段、依赖和状态
│   ├── context.py               # 组装提示词
│   ├── memory.py                # 长期经验，mem_*.md
│   ├── evolution.py             # 任务结束后写经验
│   ├── progress.py              # 把任务进度写进提示词
│   ├── tools.py                 # 搜索、网页、文件、Python、Git
│   ├── sandbox.py               # 工作目录隔离
│   ├── llm.py                   # HKGAI 或 DeepSeek 调用
│   └── ui/                      # Streamlit 页面
├── docs/
│   ├── session.md               # 会话、消息、暂停和页面
│   └── memory-evolution.md      # 上下文、记忆和经验更新
├── scripts/
│   ├── verify_memory.py         # 用真实模型抽查记忆读取
│   └── verify_recovery.py       # 失败经验读取与真实工具执行联调
└── tests/
    └── fixtures/                # 消息、任务、工具返回的示例
```

每个房间有 `room.json`、`messages.jsonl`、`tasks.jsonl`。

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

第一次打开是空白页。点左侧一个名字才进入那个房间。侧边栏按 Software、Newsroom、Fund、Project 分开。

```powershell
pytest
```

测试不读取 API 密钥。群聊怎么试、暂停和交付怎么走，见 [会话说明](docs/session.md)。

浏览器行为检查需要额外安装 `playwright` 和可用的 Chromium 浏览器。已安装 Chrome 时，可以设置 `$env:NLP_BROWSER_CHANNEL = 'chrome'` 使用它。没有可用浏览器时，HTML 幻灯片检查会标记为未验证，不计为通过。

老师原始材料保留在本地，检查与运行入口分别为：

```powershell
python scripts/run_midtest.py Mid_Test.zip --check-materials
python scripts/run_midtest.py Mid_Test.zip --scenario all
```

运行中的澄清和交付确认需要输入答复；没有答复时保留部分记录。`--preferences` 可读取按场景名组织的 JSON，将已确认偏好作为单独发言加入，保留老师任务原文。结果保存在 `data/results`，包含失败和未验证状态，退出码不会把未完成的独立检查算作成功。

需要展示人工反馈与修订时，可显式运行 `python scripts/run_midtest.py Mid_Test.zip --scenario all --guided`。工作阶段失败后，输入反馈会重试原阶段，输入 `no` 则保留失败并结束该项；修订后的文件仍需独立审核。此模式不自动填写反馈、不修改老师题目，结果中的 `guided_mode` 会标明开启状态。普通运行不加此参数。页面使用同一能力时，在启动服务前设置 `$env:NLP_GUIDED_DEMO = '1'`。

已经停止的失败任务也可在页面点击 `Continue failed task`，补充反馈后继续原任务。打开反馈入口本身不改变失败结论；实际修改和审核通过后才能重新确认交付。计划可用 `requires_tools` 声明每一步需要直接使用的工具；分派给缺少这些工具的角色时，会拒绝该计划并要求协调角色修正。只负责编辑的角色应先收到上游研究材料。

长文件和网页正文按工具返回的下一页偏移量继续读取；`fetch_url` 支持可选的 `offset` 和 `limit`。文献元数据在分页后仍明确标为元数据，不等于读过全文。重复读取限制仅针对当前上下文中仍可见的相同请求；不同文件、不同分页、已修改版本和被裁掉的材料仍可读取。文件工作和审核使用较大的材料预算，审核动作数按实际文件分页数有界分配。每个审核阶段每轮最多自动修订一次，新的人类反馈开启新一轮；不能因为前面某次审核已经修订过，就跳过后续阶段自己的修订。

保存 Python 文件后会提供只读的语法和未定义全局名称提示；它不执行代码，也不替代运行测试或独立审核。开发、测试和发布角色可以在自己的工作区使用 `git_commit`、`git_push`；推送仍须人工许可，工作区没有远端时不会自动推送到项目主仓库。

研究阶段实际抓取的来源记录会沿当前计划的依赖关系提供给后续角色，审核者查到的来源也可随明确的修订关系返回作者。参考文件放在接收角色的 `handoff/` 下，不作为最终产物导出；元数据、摘要和正文片段的标签会保留。其他任务、其他角色伪装的输出以及被改写的参考文件不会自动作为来源交接。

研究步骤即使只交接文字，也保留较大的来源材料窗口。工作步骤最后一轮会要求总结实际完成的内容；若持续调用工具直到次数耗尽，保留已有文件并标记未完成，不会把停止提示当作成功结果传给下一步。开启人工引导后可补充反馈继续。

同一步骤实际抓取的网页片段另存为工作区内的原文缓存，并保留 URL、网页偏移量、下一页偏移量与文件位置的索引。正文被上下文裁掉时可重新读取对应缓存；网页偏移量与缓存文件偏移量分别处理。索引按房间、任务和角色隔离，修改过的缓存不会继续引用，缓存也不作为最终交付文件。

同一任务较早的人类补充会在后续反馈时继续保留，冲突时以较新的决定为准；较长内容保留节选与完整消息引用。新任务单独确定补充范围，历史确认也不授予新的工具权限。
