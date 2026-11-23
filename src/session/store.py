"""房间目录的读写。房间文件只从这里写入。"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from src.models import Message, Room, Task

_root: Path | None = None
_guard = threading.Lock()
_room_locks: dict[str, threading.Lock] = {}


def _replace(temporary: Path, destination: Path) -> None:
    for attempt in range(8):
        try:
            temporary.replace(destination)
            return
        except PermissionError as exc:
            # Windows readers and indexers can briefly hold the destination open.
            if getattr(exc, "winerror", None) not in {5, 32, 33} or attempt == 7:
                raise
            time.sleep(0.02 * 2 ** attempt)


def set_data_root(path: Path | None) -> None:
    global _root
    _root = path


def data_root() -> Path:
    if _root is not None:
        return _root
    override = os.environ.get("SESSION_DATA_ROOT")
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / "data" / "rooms"


def room_dir(room_id: str) -> Path:
    return data_root() / room_id


@contextmanager
def room_lock(room_id: str) -> Iterator[None]:
    with _guard:
        lock = _room_locks.setdefault(room_id, threading.Lock())
    with lock:
        yield


def load_room(room_id: str) -> Room | None:
    path = room_dir(room_id) / "room.json"
    if not path.exists():
        return None
    return Room.from_dict(json.loads(path.read_text(encoding="utf-8")))


def save_room(room: Room) -> None:
    directory = room_dir(room.id)
    directory.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(room.to_dict(), ensure_ascii=False, indent=2)
    temporary = directory / "room.json.tmp"
    temporary.write_text(payload, encoding="utf-8")
    _replace(temporary, directory / "room.json")


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def messages_path(room_id: str) -> Path:
    return room_dir(room_id) / "messages.jsonl"


def tasks_path(room_id: str) -> Path:
    return room_dir(room_id) / "tasks.jsonl"


def load_messages(room_id: str) -> list[Message]:
    return [Message.from_dict(row) for row in read_jsonl(messages_path(room_id))]


def append_message(message: Message) -> None:
    append_jsonl(messages_path(message.room_id), message.to_dict())


def save_messages(room_id: str, messages: list[Message]) -> None:
    path = messages_path(room_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(message.to_dict(), ensure_ascii=False) + "\n" for message in messages)
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text(payload, encoding="utf-8")
    _replace(temporary, path)


def load_tasks(room_id: str) -> list[Task]:
    return [Task.from_dict(row) for row in read_jsonl(tasks_path(room_id))]


def save_tasks(room_id: str, tasks: list[Task]) -> None:
    path = tasks_path(room_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(task.to_dict(), ensure_ascii=False) + "\n" for task in tasks
    )
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text(payload, encoding="utf-8")
    _replace(temporary, path)
