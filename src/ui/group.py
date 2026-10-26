"""群聊里的任务条。"""

from __future__ import annotations

import html

from src.agents import FOLDERS, load_profile
from src.models import Task

STATUS_LABELS = {
    "pending": "Pending",
    "running": "Running",
    "blocked": "Waiting",
    "done": "Done",
    "failed": "Failed",
}


def _assignee(value: str | None) -> str:
    if not value:
        return "Unassigned"
    if value in FOLDERS:
        return load_profile(value).name
    return value


def tasks_html(tasks: list[Task]) -> str:
    if not tasks:
        return ""
    rows = []
    for task in tasks:
        status = STATUS_LABELS.get(task.status, task.status)
        title = html.escape(task.title)
        assignee = html.escape(_assignee(task.assignee))
        rows.append(
            f'<div class="task"><b>{html.escape(status)}</b><span>{title}</span><span>{assignee}</span></div>'
        )
    return f'<div class="tasks">{"".join(rows)}</div>'