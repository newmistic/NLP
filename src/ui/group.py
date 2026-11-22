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


def _row(task: Task) -> str:
    status = STATUS_LABELS.get(task.status, task.status)
    title = html.escape(task.title)
    assignee = html.escape(_assignee(task.assignee))
    return (
        f'<div class="task"><b>{html.escape(status)}</b>'
        f'<span class="task-title">{title}</span><span>{assignee}</span></div>'
    )


def tasks_html(tasks: list[Task]) -> str:
    if not tasks:
        return ""
    current = next((task for task in tasks if task.status == "running"), None)
    if current is None:
        current = next((task for task in tasks if task.status == "blocked"), None)
    if current is None:
        current = tasks[-1]
    rest = [task for task in tasks if task.id != current.id]
    if not rest:
        return f'<div class="tasks">{_row(current)}</div>'
    label = "1 earlier step" if len(rest) == 1 else f"{len(rest)} earlier steps"
    folded = "".join(_row(task) for task in rest)
    return (
        '<div class="tasks">'
        f'{_row(current)}'
        f'<details class="task-fold" data-fold="tasks"><summary>{label}</summary>{folded}</details>'
        "</div>"
    )