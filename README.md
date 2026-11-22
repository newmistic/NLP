# 可进化多智能体协作系统

NLP 期末项目。人下达任务后，几个分工不同的智能体可以私聊，也可以在同一个群里把任务做完。它们各自查资料、改文件、跑代码，遇到没说清的地方或关键操作就停下来问人，并把做过的成败留成经验，下次同类任务接着用。

现在仓库里是一套能跑的演示，也是大家共用的接口。四个场景各自有四个单聊和一个群，记录互不相通。

| 场景 | 群 | 角色 | 任务 1 | 任务 2 |
| --- | --- | --- | --- | --- |
| 软件开发 | Software team | 技术负责人、软件开发人员、测试工程师、发布经理 | 会议室预订系统 | 房间使用情况仪表盘 |
| 新闻编辑室 | Newsroom | 总编辑、记者、事实核查员、编辑 | 初始新闻报道 | 事实核查：AI 写作检测器 |
| 证券投资基金 | Fund team | 基金经理、投资研究分析师、风险经理、市场专员 | 模拟投资方案 | 半导体行业分析幻灯片 |
| 项目组 | All agents | Planner、Researcher、Coder、Reviewer | 人在群里下达 | 同一群里接着做 |

模型用 `.env` 里的 HKGAI 或 DeepSeek，两套不要同时打开。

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
│   ├── task_dispatcher.py       # 群任务的父任务和三个子任务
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
