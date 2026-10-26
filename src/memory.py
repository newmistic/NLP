"""每个智能体自己的经验。下次组提示词时会带上最近几条。"""

from __future__ import annotations

import json

from src.models import now_iso
from src.sandbox import agent_home


def _path(agent_id: str):
    directory = agent_home(agent_id) / "memory"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / "lessons.jsonl"


def add_lesson(agent_id: str, task: str, outcome: str, next_time: str) -> None:
    row = {
        "task": task,
        "outcome": outcome,
        "next_time": next_time,
        "created_at": now_iso(),
    }
    with _path(agent_id).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def recent(agent_id: str, n: int = 3) -> list[dict]:
    path = _path(agent_id)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if n <= 0:
        return []
    return rows[-n:]


def format_lessons(agent_id: str) -> str:
    rows = recent(agent_id)
    if not rows:
        return "还没有"
    lines = []
    for row in rows:
        lines.append(f"- 任务：{row['task']}。结果：{row['outcome']}。下次：{row['next_time']}")
    return "\n".join(lines)
