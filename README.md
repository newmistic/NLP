# Evolving Multi-Agent Collaboration System

English · [简体中文](README.zh-CN.md)

This NLP final project lets agents with distinct roles collaborate on tasks assigned by a human in private chats or a shared group chat. Agents can research, edit files, and run code within their assigned workspaces. They pause when they need clarification or approval for a key operation, and record what worked and what failed so they can draw on that experience in later tasks.

The repository provides a runnable demo and a shared interface for the project team. Each scenario has four private chats and one group chat, with separate records for each room.

| Scenario | Group chat | Roles | Task 1 | Task 2 |
| --- | --- | --- | --- | --- |
| Software development | Software team | Technical Lead, Software Developer, Test Engineer, Release Manager | Meeting room booking system | Room usage dashboard |
| Newsroom | Newsroom | Editor-in-Chief, Reporter, Fact-Checker, Editor | News report | Fact-check AI-writing detectors |
| Securities investment fund | Fund team | Fund Manager, Investment Research Analyst, Risk Manager, Marketing Specialist | Simulated investment proposal | HTML slide deck on the future of the semiconductor industry |
| Project team | All agents | Planner, Researcher, Coder, Reviewer | Assign a task in the group chat | Continue in the same group chat |

## Setup

Use Python 3.11 or later. From the repository root in PowerShell, set up the environment with pip.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

If you use uv, run the following commands.

```powershell
uv sync
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
```

Configure either HKGAI or DeepSeek in `.env` and comment out the entire block for the unused provider. The repository tracks the template at [`.env.example`](.env.example).

## Run the app and tests

```powershell
streamlit run src/ui/app.py
```

The main pane is blank when the app first opens. Select a room from the sidebar under Software, Newsroom, Fund, or Project. See the [session guide (Chinese)](docs/session.md) for group chat, messages, pauses, and delivery confirmation.

```powershell
pytest
```

The test suite runs without API keys. Browser behavior checks require Playwright and an available Chromium browser. If Chrome is already installed, set `$env:NLP_BROWSER_CHANNEL = 'chrome'` to use it. When no browser is available, the runner marks HTML slide checks as unverified.

## Run the classroom examples

Pass the instructor's local ZIP archive or the extracted materials directory to the runner. The first command checks the materials offline. The second runs all classroom scenarios.

```powershell
python scripts/run_midtest.py Mid_Test.zip --check-materials
python scripts/run_midtest.py Mid_Test.zip --scenario all
```

Respond to prompts for clarification and delivery confirmation during the run. If the session ends while awaiting a reply, the runner retains the partial records. Use `--preferences` with a JSON file keyed by scenario ID to add confirmed preferences as separate messages and preserve the instructor's original prompts. The default output directory is `data/results/midtest/`. Results record failures and unverified checks, and the command exits successfully only when workflows and independent checks pass.

To demonstrate human feedback and revision, use guided mode.

```powershell
python scripts/run_midtest.py Mid_Test.zip --scenario all --guided
```

After a failed work stage, enter feedback to retry the same stage or enter `no` to record the failure and end that item. Revised files still require independent review. Guided mode uses the feedback you enter, keeps the instructor's original prompt, and records the setting in `guided_mode`. For the same behavior in the app, set `$env:NLP_GUIDED_DEMO = '1'` before starting Streamlit.

In the app, select **Continue failed task** to resume an existing failed task with feedback. The task retains its failed status when the feedback form opens. Confirm delivery again after the changes pass review.

## How group tasks work

### Planning, handoffs, and delivery

The coordinating agent plans stages and dependencies from the current request. The plan respects role identities, tool permissions, and independent review requirements. Set the server environment variable `NLP_LEGACY_SCENE_WORKFLOWS=1` only when running an older demo that needs the dedicated newsroom or fund workflows.

A plan can use `requires_tools` to declare which tools an assignee must use directly at a stage. If the assignee lacks any required tool, the dispatcher rejects the plan and asks the coordinator to revise it. Roles assigned to editing should receive research materials from upstream stages.

Handoffs carry saved file snapshots and results from the current task's dependency stages. When a later task needs approved files, its plan declares `reuse_delivery`. The approved files provide the baseline, and reviewers assess the current version independently. Saving files, passing review, and confirming delivery are separate states. A successful delivery requires the expected files and an explicit review verdict. For ordinary questions, set `produces_artifact=false` to answer directly.

Workspace text files created or changed by execution tools also enter the review snapshot. The final `reply` can use an `artifacts` array to select existing deliverables subject to workspace, format, and size limits. Partial updates keep dependency files whose contents still match the approved versions. Unrecorded edits are excluded from automatic reuse.

Each review stage can trigger one automatic revision per round. New human feedback opens a new round, and each later review stage can still trigger its own revision. Earlier human clarifications remain available during later feedback on the same task, with newer decisions taking precedence when they conflict. Longer clarifications retain excerpts and references to the full messages. Each new task establishes which clarifications apply and uses its own tool authorizations.

### Research sources and tool use

Read long files and webpages using the next offset reported by the tool. `fetch_url` accepts optional `offset` and `limit` arguments. Bibliographic metadata stays labeled as metadata across pages. Duplicate-read limits apply only to identical requests whose results are still visible in context. Other files, other pages, updated versions, and trimmed material can be read as needed. File work and reviews have a larger material budget. Each review stage gets a bounded action budget based on how many file pages it needs to read.

Sources fetched during research follow the current plan's dependencies. Sources found by a reviewer can reach the author through an explicit revision link. Reference files are placed in the receiving role's `handoff/` directory and excluded from delivery exports. Metadata, abstracts, and body excerpts keep their labels. Automatic source handoffs accept material from the current task, verify its originating role, and reject modified reference files.

Fetched webpage excerpts are also cached in the workspace for the stage that retrieved them. The index records the URL, webpage offset, next webpage offset, and file location so an agent can reread excerpts trimmed from context. Webpage offsets and cache file offsets are tracked separately. The index is scoped by room, task, and role. Modified cache files are excluded from lookups, and cached files are excluded from delivery exports.

Research stages retain a larger source window even when they hand off only text. On the last turn of a work stage, the agent is asked to summarize what it actually finished. If the agent uses all remaining turns on tool calls, the system keeps the saved files and marks the stage incomplete. Downstream stages receive results only from completed work. Guided mode allows a person to add feedback and continue.

Saving a Python file triggers read-only checks for syntax errors and undefined global names. Running tests and obtaining independent review are separate steps. Development, QA, and release roles can use `git_commit` and `git_push` in their own workspaces. Pushing requires human approval and a configured remote in that workspace.

## Team responsibilities

| Member | Module | Responsibilities |
| --- | --- | --- |
| A | Session + Communication | Private and group chats, messages, pause and resume, UI |
| B | Context + Memory + Evolution | Context, short- and long-term memory, lessons learned and memory updates |
| C | Tools + Sandbox | Search, file operations, code execution, Git, permission isolation |
| D | Orchestrator + Skills + Evaluation | Scheduling, task decomposition, scenario configuration, performance evaluation |

## Repository layout

```text
├── agents/                      # Role profiles, memory, and workspaces for the four scenarios
├── src/
│   ├── models.py                # Messages, tasks, and tool results
│   ├── session/                 # Rooms, messages, pauses, and history
│   ├── orchestrator.py          # Private and group chat workflows
│   ├── task_dispatcher.py       # Group task stages, dependencies, and state
│   ├── context.py               # Prompt assembly
│   ├── memory.py                # Long-term experience in mem_*.md
│   ├── evolution.py             # Experience recorded after tasks
│   ├── progress.py              # Task progress included in prompts
│   ├── tools.py                 # Search, web, files, Python, and Git
│   ├── sandbox.py               # Workspace isolation
│   ├── llm.py                   # HKGAI and DeepSeek calls
│   └── ui/                      # Streamlit UI
├── docs/
│   ├── session.md               # Sessions, messages, pauses, and UI
│   └── memory-evolution.md      # Context, memory, and experience updates
├── scripts/
│   ├── verify_memory.py         # Checks memory retrieval with a live model
│   └── verify_recovery.py       # Checks failure recall and recovery with live tool runs
└── tests/
    └── fixtures/                # Example messages, tasks, and tool results
```

Each room has a `room.json`, a `messages.jsonl`, and a `tasks.jsonl` file.
