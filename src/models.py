"""房间、消息、任务和工具返回的共享数据结构。"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

SHANGHAI = ZoneInfo("Asia/Shanghai")
CONTENT_LIMIT = 4000
TRUNCATE_SUFFIX = "…已截断"

MESSAGE_KINDS = (
    "chat",
    "task",
    "delegation",
    "question",
    "permission",
    "answer",
    "status",
    "tool_result",
)
ROOM_KINDS = ("private", "group")
ROOM_STATUSES = ("active", "paused", "done", "stopped")
PAUSE_REASONS = ("clarify", "permission")
TASK_STATUSES = ("pending", "running", "blocked", "done", "failed")

AGENTS = (
    {"id": "agent:planner", "kind": "agent", "name": "Planner"},
    {"id": "agent:researcher", "kind": "agent", "name": "Researcher"},
    {"id": "agent:coder", "kind": "agent", "name": "Coder"},
    {"id": "agent:reviewer", "kind": "agent", "name": "Reviewer"},
    {"id": "agent:lead", "kind": "agent", "name": "Technical Lead"},
    {"id": "agent:dev", "kind": "agent", "name": "Software Developer"},
    {"id": "agent:qa", "kind": "agent", "name": "Test Engineer"},
    {"id": "agent:release", "kind": "agent", "name": "Release Manager"},
    {"id": "agent:chief_editor", "kind": "agent", "name": "Editor-in-Chief"},
    {"id": "agent:reporter", "kind": "agent", "name": "Reporter"},
    {"id": "agent:fact_checker", "kind": "agent", "name": "Fact-Checker"},
    {"id": "agent:editor", "kind": "agent", "name": "Editor"},
    {"id": "agent:fund_manager", "kind": "agent", "name": "Fund Manager"},
    {"id": "agent:research", "kind": "agent", "name": "Investment Research Analyst"},
    {"id": "agent:risk", "kind": "agent", "name": "Risk Manager"},
    {"id": "agent:marketing", "kind": "agent", "name": "Marketing Specialist"},
)
AGENT_IDS = {agent["id"] for agent in AGENTS}


class RoomNotFound(Exception):
    pass


class NotMember(Exception):
    pass


class RoomPaused(Exception):
    pass


class InvalidRoom(Exception):
    pass


def now_iso() -> str:
    return datetime.now(SHANGHAI).isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(2)}"


def truncate_content(content: str) -> str:
    if len(content) <= CONTENT_LIMIT:
        return content
    return content[:CONTENT_LIMIT] + TRUNCATE_SUFFIX


@dataclass
class Member:
    id: str
    kind: str
    name: str

    def to_dict(self) -> dict[str, str]:
        return {"id": self.id, "kind": self.kind, "name": self.name}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Member:
        return cls(id=data["id"], kind=data["kind"], name=data["name"])


@dataclass
class PauseState:
    reason: str
    question: str
    asked_by: str
    task_id: str | None
    pending_action: dict[str, Any] | None
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "question": self.question,
            "asked_by": self.asked_by,
            "task_id": self.task_id,
            "pending_action": self.pending_action,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PauseState:
        return cls(
            reason=data["reason"],
            question=data["question"],
            asked_by=data["asked_by"],
            task_id=data.get("task_id"),
            pending_action=data.get("pending_action"),
            created_at=data["created_at"],
        )


@dataclass
class Message:
    id: str
    room_id: str
    sender: Member
    kind: str
    content: str
    reply_to: str | None
    task_id: str | None
    created_at: str
    elapsed_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "room_id": self.room_id,
            "sender": self.sender.to_dict(),
            "kind": self.kind,
            "content": self.content,
            "reply_to": self.reply_to,
            "task_id": self.task_id,
            "created_at": self.created_at,
            "elapsed_ms": self.elapsed_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        return cls(
            id=data["id"],
            room_id=data["room_id"],
            sender=Member.from_dict(data["sender"]),
            kind=data["kind"],
            content=data["content"],
            reply_to=data.get("reply_to"),
            task_id=data.get("task_id"),
            created_at=data["created_at"],
            elapsed_ms=data.get("elapsed_ms"),
        )


@dataclass
class Room:
    id: str
    kind: str
    title: str
    scene: str
    members: list[Member]
    status: str
    pause: PauseState | None
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "scene": self.scene,
            "members": [member.to_dict() for member in self.members],
            "status": self.status,
            "pause": None if self.pause is None else self.pause.to_dict(),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Room:
        pause = data.get("pause")
        return cls(
            id=data["id"],
            kind=data["kind"],
            title=data["title"],
            scene=data["scene"],
            members=[Member.from_dict(item) for item in data["members"]],
            status=data["status"],
            pause=None if pause is None else PauseState.from_dict(pause),
            created_at=data["created_at"],
            updated_at=data["updated_at"],
        )

    def member_by_id(self, member_id: str) -> Member | None:
        for member in self.members:
            if member.id == member_id:
                return member
        return None

    def human(self) -> Member | None:
        for member in self.members:
            if member.kind == "human":
                return member
        return None


@dataclass
class Task:
    id: str
    room_id: str
    parent_id: str | None
    title: str
    goal: str
    assignee: str | None
    status: str
    created_by: str
    result: str | None
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "room_id": self.room_id,
            "parent_id": self.parent_id,
            "title": self.title,
            "goal": self.goal,
            "assignee": self.assignee,
            "status": self.status,
            "created_by": self.created_by,
            "result": self.result,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Task:
        return cls(
            id=data["id"],
            room_id=data["room_id"],
            parent_id=data.get("parent_id"),
            title=data["title"],
            goal=data["goal"],
            assignee=data.get("assignee"),
            status=data["status"],
            created_by=data["created_by"],
            result=data.get("result"),
            created_at=data["created_at"],
            updated_at=data["updated_at"],
        )


@dataclass
class ToolResult:
    id: str
    task_id: str
    agent: str
    tool: str
    ok: bool
    output: str
    error: str | None
    artifacts: list[str]
    started_at: str
    finished_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "task_id": self.task_id,
            "agent": self.agent,
            "tool": self.tool,
            "ok": self.ok,
            "output": self.output,
            "error": self.error,
            "artifacts": list(self.artifacts),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolResult:
        return cls(
            id=data["id"],
            task_id=data["task_id"],
            agent=data["agent"],
            tool=data["tool"],
            ok=data["ok"],
            output=data["output"],
            error=data.get("error"),
            artifacts=list(data.get("artifacts") or []),
            started_at=data["started_at"],
            finished_at=data["finished_at"],
        )


@dataclass
class Resume:
    message: Message
    task_id: str | None
    pending_action: dict[str, Any] | None
