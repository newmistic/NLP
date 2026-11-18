# Skills

`src/scenario_skills.py` 读取 `skills/*.json`。房间可通过 Skill 的 `aliases` 选择默认规则。计划可明确指定任一已登记的 `skill`，未匹配的房间使用 `general`。当前计划保存规则快照，续接沿用同一份。

新增规则填写 `version: 1`、`id`、`name`、`description` 和 `acceptance_criteria`，按需配置 `instructions`、`aliases` 与 `artifact_kind`。文件验收检查本轮实际生成或修改的非空 UTF-8 文件。可交接快照的单文件上限为 128 KiB。工具权限来自 Agent 配置。

`html_slides` 用于需要 HTML 演示的任务。交付自包含的 UTF-8 HTML，至少两页用 `data-slide` 标记，前后按钮分别用 `data-slide-prev`、`data-slide-next` 标记。可选 Playwright/Chromium 另查实际翻页。
