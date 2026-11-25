"""把当前对话收进历史，或把某一次历史恢复成当前对话。"""

from __future__ import annotations

import json

from src.models import Message, RoomNotFound, new_id, now_iso
from src.session import store


def list_history(room_id: str) -> list[dict[str, str]]:
    path = _index_path(room_id)
    if not path.exists():
        return []
    rows = json.loads(path.read_text(encoding="utf-8"))
    return list(reversed(rows))


def load_history(room_id: str, conv_id: str) -> list[Message]:
    path = _file(room_id, conv_id)
    return [Message.from_dict(row) for row in store.read_jsonl(path)]


def start_new_chat(room_id: str) -> bool:
    with store.room_lock(room_id):
        room = store.load_room(room_id)
        if room is None:
            raise RoomNotFound(room_id)
        messages = store.load_messages(room_id)
        archived = bool(messages)
        if archived:
            _archive(room_id, messages)
        store.save_messages(room_id, [])
        store.save_tasks(room_id, [])
        (store.room_dir(room_id) / "dispatch.json").unlink(missing_ok=True)
        room.pause = None
        room.status = "active"
        room.updated_at = now_iso()
        store.save_room(room)
        pending = store.data_root().parent / "resume" / f"{room_id}.json"
        if pending.exists():
            pending.unlink()
        return archived


def open_history(room_id: str, conv_id: str) -> bool:
    with store.room_lock(room_id):
        room = store.load_room(room_id)
        if room is None:
            raise RoomNotFound(room_id)
        path = _file(room_id, conv_id)
        if not path.exists():
            return False
        saved = [Message.from_dict(row) for row in store.read_jsonl(path)]
        current = store.load_messages(room_id)
        if current:
            _archive(room_id, current)
        store.save_messages(room_id, saved)
        path.unlink()
        _forget(room_id, conv_id)
        store.save_tasks(room_id, [])
        (store.room_dir(room_id) / "dispatch.json").unlink(missing_ok=True)
        room.pause = None
        room.status = "active"
        room.updated_at = now_iso()
        store.save_room(room)
        pending = store.data_root().parent / "resume" / f"{room_id}.json"
        if pending.exists():
            pending.unlink()
        return True


def _archive(room_id: str, messages: list[Message]) -> None:
    conv_id = new_id("conv")
    path = _file(room_id, conv_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(message.to_dict(), ensure_ascii=False) + "\n" for message in messages)
    path.write_text(payload, encoding="utf-8")
    index = _index_path(room_id)
    rows = json.loads(index.read_text(encoding="utf-8")) if index.exists() else []
    rows.append(
        {
            "id": conv_id,
            "title": _title(messages),
            "created_at": messages[0].created_at,
            "updated_at": messages[-1].created_at,
        }
    )
    temporary = index.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(index)


def _forget(room_id: str, conv_id: str) -> None:
    index = _index_path(room_id)
    if not index.exists():
        return
    rows = [row for row in json.loads(index.read_text(encoding="utf-8")) if row.get("id") != conv_id]
    temporary = index.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(index)


def _title(messages: list[Message]) -> str:
    source = next((message.content for message in messages if message.sender.kind == "human"), messages[0].content)
    text = " ".join(source.split())
    if len(text) > 36:
        return text[:36] + "…"
    return text or "Chat"


def _index_path(room_id: str):
    return store.room_dir(room_id) / "history" / "index.json"


def _file(room_id: str, conv_id: str):
    return store.room_dir(room_id) / "history" / f"{conv_id}.jsonl"
