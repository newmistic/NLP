"""Agent-owned Markdown memories with atomic revisions and keyword retrieval.

The host supplies agent_id; models supply IDs, never owners or disk paths.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from src.models import now_iso
from src.sandbox import SandboxError, agent_home

_lock = threading.RLock()  # Single process, concurrent worker threads.
log = logging.getLogger(__name__)
_ID = re.compile(r"mem_[0-9a-f]{24}\Z")
_catalog_cache: OrderedDict[tuple[str, str], tuple[str, dict]] = OrderedDict()
_STOP_WORDS = frozenset("a an and are as at be been by for from in is it of on or "
                        "that the this to was were will with you your task please".split())


def tokens(text: str) -> set[str]:
    words = set(re.findall(r"[a-z0-9_]+", text.casefold())) - _STOP_WORDS
    for part in re.findall(r"[\u4e00-\u9fff]+", text):
        words.update(part[i:i + 2] for i in range(max(1, len(part) - 1)))
    return words


def _directory(agent_id: str) -> Path:
    home = agent_home(agent_id)
    directory = home / "memory"
    if (home.resolve() != home.parent.resolve() / home.name
            or not directory.resolve().is_relative_to(home.resolve())):
        raise SandboxError("Memory directory is outside the agent home")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _target(agent_id: str, memory_id: str) -> Path:
    if not _ID.fullmatch(memory_id):
        raise ValueError("Invalid memory ID")
    directory = _directory(agent_id).resolve()
    target = directory / f"{memory_id}.md"
    if not target.resolve().is_relative_to(directory) or target.is_symlink():
        raise SandboxError("Memory reference escapes its owner")
    return target


def _decode(path: Path, agent_id: str) -> dict:
    text = path.read_text(encoding="utf-8")
    row = json.loads(text.split("```json\n", 1)[1].split("\n```", 1)[0])
    if (row["agent_id"] != agent_id or row["id"] != path.stem
            or not isinstance(row["revisions"], list) or not row["revisions"]):
        raise ValueError("Invalid memory ownership or revisions")
    for revision in row["revisions"]:
        for key in ("title", "task", "outcome", "next_time", "created_at", "event_id"):
            if not isinstance(revision[key], str):
                raise ValueError("Invalid memory revision")
        for key in ("evidence", "tags"):
            if (not isinstance(revision[key], list)
                    or not all(isinstance(item, str) for item in revision[key])):
                raise ValueError("Invalid evidence or tags")
    return row


def _documents(agent_id: str) -> list[dict]:
    rows = []
    for path in sorted(_directory(agent_id).glob("mem_*.md")):
        try:
            target = _target(agent_id, path.stem)
            stamp = memory_stamp(agent_id, path.stem)
            key = (str(target), agent_id)
            cached = _catalog_cache.get(key)
            if cached is not None and cached[0] == stamp:
                row = cached[1]
                _catalog_cache.move_to_end(key)
            else:
                row = _decode(target, agent_id)
                if memory_stamp(agent_id, path.stem) == stamp:
                    _catalog_cache[key] = (stamp, row)
                    _catalog_cache.move_to_end(key)
                    while len(_catalog_cache) > 128:
                        _catalog_cache.popitem(last=False)
            rows.append(deepcopy(row))
        except (OSError, ValueError, KeyError, IndexError, TypeError, SandboxError):
            log.warning("Skipped damaged memory: %s", path.name)
    return rows


def _render(row: dict) -> str:
    latest = row["revisions"][-1]
    return ("```json\n"
            + json.dumps(row, ensure_ascii=False, indent=2)
            + f"\n```\n\n# {latest['title']}\n\n## 适用任务\n{latest['task']}\n\n## 结果\n{latest['outcome']}"
            + "\n\n## 证据\n" + "\n".join(f"- {item}" for item in latest["evidence"])
            + f"\n\n## 下次策略\n{latest['next_time']}\n")


def save_memory(agent_id: str, *, title: str, task: str, outcome: str,
                next_time: str, evidence: list[str], event_id: str,
                room_id: str = "", task_id: str = "", tags: tuple[str, ...] = (),
                topic: str | None = None) -> dict:
    """Idempotent event; same explicit topic creates a new version.

    All versions and event IDs are committed together in one atomic file.
    """
    if not all(isinstance(v, str) and v.strip()
               for v in (title, task, outcome, next_time, event_id)) or not evidence:
        raise ValueError("Memory requires task, outcome, strategy, event and evidence")
    if not all(isinstance(item, str) and item.strip() for item in evidence):
        raise ValueError("Evidence must be nonempty text")
    if not all(isinstance(item, str) for item in tags):
        raise ValueError("Tags must be text")
    key = " ".join((topic or task).casefold().split())
    memory_id = "mem_" + hashlib.sha256(f"{agent_id}\0{key}".encode()).hexdigest()[:24]
    with _lock:
        for existing in _documents(agent_id):
            if any(r["event_id"] == event_id for r in existing["revisions"]):
                return {"id": existing["id"], "version": len(existing["revisions"]), "change": "unchanged"}
        path = _target(agent_id, memory_id)
        row = _decode(path, agent_id) if path.exists() else {
            "id": memory_id, "agent_id": agent_id, "topic": key, "revisions": []}
        row["revisions"].append({
            "title": title[:120], "task": task, "outcome": outcome,
            "next_time": next_time, "evidence": evidence, "event_id": event_id,
            "room_id": room_id, "task_id": task_id, "tags": list(tags),
            "created_at": now_iso(),
        })
        temporary = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            temporary.write_text(_render(row), encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return {"id": memory_id, "version": len(row["revisions"]),
                "change": "created" if len(row["revisions"]) == 1 else "updated"}


def memory_stamp(agent_id: str, memory_id: str) -> str:
    """Detect replacement/deletion without loading the document body."""
    with _lock:
        stat = _target(agent_id, memory_id).stat()
        return f"{stat.st_mtime_ns}:{stat.st_ctime_ns}:{stat.st_size}:{stat.st_ino}"


def read_memory(agent_id: str, memory_id: str, version: int | None = None) -> dict:
    with _lock:
        try:
            row = _decode(_target(agent_id, memory_id), agent_id)
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Damaged memory document") from exc
        number = len(row["revisions"]) if version is None else version
        if not 1 <= number <= len(row["revisions"]):
            raise ValueError("Unknown memory version")
        return {"id": memory_id, "version": number, **row["revisions"][number - 1]}


def restore_memory(agent_id: str, memory_id: str, version: int, *, event_id: str) -> dict:
    """Restore as a new revision, retaining the mistaken revision for audit."""
    with _lock:
        row = _decode(_target(agent_id, memory_id), agent_id)
        old = read_memory(agent_id, memory_id, version)
        return save_memory(agent_id, title=old["title"], task=old["task"],
                           outcome=old["outcome"], next_time=old["next_time"],
                           evidence=old["evidence"], event_id=event_id,
                           room_id=old.get("room_id", ""), task_id=old.get("task_id", ""),
                           tags=tuple(old["tags"]), topic=row.get("topic", row["revisions"][0]["task"]))


def search_memories(agent_id: str, query: str, limit: int = 3) -> list[dict]:
    if limit <= 0:
        return []
    terms = tokens(query)
    with _lock:
        candidates = []
        for row in _documents(agent_id):
            latest = row["revisions"][-1]
            score = (6 * len(terms & tokens(latest["title"]))
                     + 4 * len(terms & tokens(" ".join(latest["tags"])))
                     + 2 * len(terms & tokens(latest["task"]))
                     + len(terms & tokens(latest["next_time"])))
            # Long scraped pages/tool logs are evidence, not a retrieval index:
            # their incidental words must not displace a focused lesson.
            if query.strip() and score == 0:
                continue
            candidates.append({"id": row["id"], "title": latest["title"],
                               "ref": f"memory:{row['id']}", "score": score,
                               "version": len(row["revisions"]), "updated_at": latest["created_at"]})
    return sorted(candidates, key=lambda r: (r["score"], r["updated_at"], r["id"]), reverse=True)[:limit]


def migrate_legacy(agent_id: str) -> int:
    """Explicit repeatable import; retain original JSONL as a backup."""
    directory = _directory(agent_id)
    path = directory / "lessons.jsonl"
    if not path.resolve().is_relative_to(directory.resolve()) or path.is_symlink():
        raise SandboxError("Legacy memory escapes its owner")
    if not path.exists():
        return 0
    count = 0
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            old = json.loads(line)
            result = save_memory(agent_id, title=old["task"][:120], task=old["task"],
                                 outcome=old["outcome"], next_time=old["next_time"],
                                 evidence=[f"Legacy record: {old['outcome']}"],
                                 event_id=f"legacy:{index}:" + hashlib.sha256(line.encode()).hexdigest())
            count += result["change"] != "unchanged"
        except (ValueError, KeyError, TypeError):
            log.warning("Skipped damaged legacy memory line %s", index + 1)
    return count


def add_lesson(agent_id: str, task: str, outcome: str, next_time: str) -> None:
    """Compatibility entry point; new callers should supply actual evidence."""
    event = hashlib.sha256(json.dumps([task, outcome, next_time], ensure_ascii=False).encode()).hexdigest()
    save_memory(agent_id, title=task, task=task, outcome=outcome, next_time=next_time,
                evidence=[outcome], event_id=f"compat:{event}")


def recent(agent_id: str, n: int = 3) -> list[dict]:
    if n <= 0:
        return []
    with _lock:
        rows = [dict(row["revisions"][-1], id=row["id"], version=len(row["revisions"]))
                for row in _documents(agent_id)]
    return sorted(rows, key=lambda r: (r["created_at"], r["id"]))[-n:]


def memory_changes(agent_id: str) -> list[dict]:
    """Audit export for D's evaluation reports; no extra log can fall out of sync."""
    with _lock:
        changes = [{"id": row["id"], "version": index + 1,
                    "change": "created" if index == 0 else "updated",
                    "event_id": revision["event_id"], "task_id": revision.get("task_id", ""),
                    "room_id": revision.get("room_id", ""), "outcome": revision["outcome"],
                    "created_at": revision["created_at"]}
                   for row in _documents(agent_id)
                   for index, revision in enumerate(row["revisions"])]
    return sorted(changes, key=lambda r: (r["created_at"], r["id"], r["version"]))


def format_lessons(agent_id: str) -> str:
    return "\n".join(f"- 任务：{r['task']}。结果：{r['outcome']}。下次：{r['next_time']}"
                     for r in recent(agent_id)) or "还没有"
