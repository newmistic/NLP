"""D 的调度还没接上时，用固定回复把页面跑起来。"""

from __future__ import annotations

from src.models import Member
from src.session.api import get_room, list_messages, pause_room, post_message


def handle_turn(room_id: str) -> None:
    room = get_room(room_id)
    if room.pause is not None:
        return
    messages = list_messages(room_id)
    if not messages:
        return
    last = messages[-1]
    if last.sender.kind != "human":
        return
    if last.kind != "answer" and _needs_permission(last.content):
        _pause_for_permission(room_id, room.kind, last.content, room.members)
        return
    speaker = _speaker(room.kind, room.members)
    post_message(room_id, speaker, "chat", "收到")


def _needs_permission(content: str) -> bool:
    lowered = content.lower()
    return "删除" in content or "git push" in lowered or "交付" in content


def _speaker(kind: str, members: list[Member]) -> Member:
    if kind == "private":
        for member in members:
            if member.kind == "agent":
                return member
    for member in members:
        if member.id == "agent:planner":
            return member
    raise RuntimeError("房间里没有可以回复的智能体")


def _pause_for_permission(
    room_id: str,
    kind: str,
    content: str,
    members: list[Member],
) -> None:
    lowered = content.lower()
    if "删除" in content:
        question = "是否允许删除 workspace 里的 draft.md？"
        pending = {"tool": "delete_file", "path": "draft.md"}
        asked_by = _agent_id(kind, members, "agent:coder")
    elif "git push" in lowered:
        question = "是否允许 git push？"
        pending = {"tool": "git_push"}
        asked_by = _agent_id(kind, members, "agent:coder")
    else:
        question = "是否交付？"
        pending = {"action": "deliver"}
        asked_by = _agent_id(kind, members, "agent:reviewer")
    pause_room(
        room_id,
        reason="permission",
        question=question,
        asked_by=asked_by,
        task_id=None,
        pending_action=pending,
    )


def _agent_id(kind: str, members: list[Member], preferred: str) -> str:
    if kind == "private":
        for member in members:
            if member.kind == "agent":
                return member.id
    return preferred
