# D 提交说明

本轮修复基于第 5 版 `main`（`553427c`）。

| 代码 | 作用 |
| --- | --- |
| `src/orchestrator.py`、`src/task_dispatcher.py` | 按组员和依赖派发阶段，处理澄清、授权、续接、返工和交付 |
| `src/qa_feedback.py` | 按房间、请求人和 Skill 保存对 QA 时机的偏好 |
| `src/stage_handoffs.py` | 在各自工作区交接上游产物及上一轮已批准的快照 |
| `src/scenario_skills.py`、`skills/`、`src/slide_validation.py` | 加载可选规则，检查实际产物及 HTML 幻灯片 |
| `src/evaluation.py` | 记录任务状态、完成率、耗时和工具证据 |
| `scripts/run_midtest.py` | 运行老师提供的案例，按题导出对话和交付物 |

运行 `python -m streamlit run src/ui/app.py`。场景群普通消息按角色回复，用 `/plan <任务>` 启动调度。同组后续任务也用 `/plan` 提交。Skills 与评测用法见 [Skills](README_SKILLS.md) 和 [Evaluation](README_EVALUATION.md)。

计划和工具动作格式不合规时，系统会把具体错误交给模型重新生成。重复读取会触发实际写入或测试。需要交付代码的阶段会检查新增或改动的文件及 Python 语法，再进入 QA。续作可以读取同一会话中上一次已批准的产物快照。长消息以纯文本显示，保留代码缩进。需要权限或确认交付时，系统仍会等待用户回答。

明确了实现阶段与独立 QA 的代码任务结束后，可发 `/feedback qa early` 或 `/feedback qa standard`。有多数偏好时，同组、同请求人、同 Skill 的适用任务会采用这个选择。单次比较可用 `/plan --qa=early <任务>` 或 `/plan --qa=standard <任务>`。前置 QA 先给开发验收清单，随后仍有最终审核。

用 `python -m pytest -q` 跑回归测试。用脚本模型在 Chromium 可验证反馈对下一轮派发顺序的影响。实际质量提升仍需真实模型对照实验。

真实模型可通过 `.env` 配置 HKGAI 或 DeepSeek。文件、检索和运行工具按各角色的配置授权。
