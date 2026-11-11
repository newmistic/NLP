"""Render task state owned by Session/Orchestrator, never a second scheduler."""
from __future__ import annotations

import threading
import hashlib
from pathlib import Path
from uuid import uuid4

from src.models import NotMember
from src.sandbox import SandboxError, agent_home
from src.session import store
from src.session.api import get_room, list_tasks

_lock = threading.RLock()


def require_member(agent_id: str, room_id: str):
    room = get_room(room_id)
    member = room.member_by_id(agent_id)
    if member is None or member.kind != "agent":
        raise NotMember(agent_id)
    return room


def render_progress(agent_id: str, room_id: str, task_id: str | None = None,
                    full: bool = False) -> str:
    room = require_member(agent_id, room_id)
    tasks = list_tasks(room_id)
    if task_id is not None:
        selected = next((t for t in tasks if t.id == task_id), None)
        if selected is None:
            raise ValueError("Task does not belong to this room")
        tasks = [selected]
    if not tasks:
        return f"房间状态={room.status}；暂无任务记录"
    if not full:
        own = [t for t in tasks if t.assignee == agent_id]
        current = next((t for t in reversed(own) if t.status in {"running", "blocked", "pending"}),
                       own[-1] if own else tasks[-1])
        title = " ".join(current.title.split())[:120]
        return f"房间状态={room.status}；{current.id} [{current.status}] {title}"
    return "\n".join(f"- {t.id} [{t.status}] {t.assignee}: {t.goal}\n  结果：{t.result or '待完成'}"
                     for t in tasks)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def sync_progress(room_id: str) -> None:
    """Persist views after a turn. Prompts always read live Tasks, not these files.

    Room/task IDs are validated by Session and filenames are generated, not read
    from model output. Per-room personal views avoid clobbering parallel rooms.
    """
    room = get_room(room_id)
    tasks = list_tasks(room_id)
    with _lock:
        directory = store.room_dir(room_id)
        for member in room.members:
            if member.kind != "agent" or member.id.startswith("system:"):
                continue
            home = agent_home(member.id)
            target = home / "workspace" / "progress" / f"{room_id}.md"
            if (not target.resolve().is_relative_to(home.resolve())
                    or home.resolve() != home.parent.resolve() / home.name):
                raise SandboxError("Progress path escapes its agent")
            own = [t for t in tasks if t.assignee == member.id]
            text = f"# {room.title}\n\n" + "\n".join(f"- {t.id} [{t.status}] {t.goal}" for t in own)
            _write(target, text + "\n")
        if room.members:
            agent = next(m.id for m in room.members if m.kind == "agent")
            _write(directory / "progress.md", f"# {room.title}\n\n" + render_progress(agent, room_id, full=True) + "\n")
        for task in tasks:
            if task.status in {"done", "failed"}:
                # IDs can originate at the API; never use arbitrary IDs as paths.
                filename = hashlib.sha256(task.id.encode()).hexdigest()[:24] + ".md"
                _write(directory / "progress_archive" / filename,
                       f"# {task.title}\n\nID: {task.id}\n状态: {task.status}\n\n{task.result or ''}\n")
