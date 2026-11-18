"""单聊、群聊、消息、任务和暂停恢复。B、C、D 只从这里调用。"""

from __future__ import annotations

from typing import Any

from src.models import (
    AGENT_IDS,
    AGENTS,
    MESSAGE_KINDS,
    PAUSE_REASONS,
    ROOM_STATUSES,
    TASK_STATUSES,
    InvalidRoom,
    Member,
    Message,
    NotMember,
    PauseState,
    Resume,
    Room,
    RoomNotFound,
    RoomPaused,
    Task,
    new_id,
    now_iso,
    truncate_content,
)
from src.session import store

DEFAULT_HUMAN_ID = "human:yan"
SCENE = "build_team"

SOFTWARE = ("agent:lead", "agent:dev", "agent:qa", "agent:release")
NEWSROOM = ("agent:chief_editor", "agent:reporter", "agent:fact_checker", "agent:editor")
FUND = ("agent:fund_manager", "agent:research", "agent:risk", "agent:marketing")
PROJECT = ("agent:planner", "agent:researcher", "agent:coder", "agent:reviewer")

DEFAULT_ROOMS = (
    ("room_private_lead", "private", "Technical Lead", ("agent:lead",), "software"),
    ("room_private_dev", "private", "Software Developer", ("agent:dev",), "software"),
    ("room_private_qa", "private", "Test Engineer", ("agent:qa",), "software"),
    ("room_private_release", "private", "Release Manager", ("agent:release",), "software"),
    ("room_group_software", "group", "Software team", SOFTWARE, "software"),
    ("room_private_chief_editor", "private", "Editor-in-Chief", ("agent:chief_editor",), "newsroom"),
    ("room_private_reporter", "private", "Reporter", ("agent:reporter",), "newsroom"),
    ("room_private_fact_checker", "private", "Fact-Checker", ("agent:fact_checker",), "newsroom"),
    ("room_private_editor", "private", "Editor", ("agent:editor",), "newsroom"),
    ("room_group_newsroom", "group", "Newsroom", NEWSROOM, "newsroom"),
    ("room_private_fund_manager", "private", "Fund Manager", ("agent:fund_manager",), "fund"),
    ("room_private_research", "private", "Investment Research Analyst", ("agent:research",), "fund"),
    ("room_private_risk", "private", "Risk Manager", ("agent:risk",), "fund"),
    ("room_private_marketing", "private", "Marketing Specialist", ("agent:marketing",), "fund"),
    ("room_group_fund", "group", "Fund team", FUND, "fund"),
    ("room_private_planner", "private", "单聊 Planner", ("agent:planner",), "build_team"),
    ("room_private_researcher", "private", "单聊 Researcher", ("agent:researcher",), "build_team"),
    ("room_private_coder", "private", "单聊 Coder", ("agent:coder",), "build_team"),
    ("room_private_reviewer", "private", "单聊 Reviewer", ("agent:reviewer",), "build_team"),
    ("room_group", "group", "全员群聊", PROJECT, "build_team"),
)

STATUS_SENDER = Member(id="system:status", kind="agent", name="status")


def _agent(agent_id: str) -> Member:
    for raw in AGENTS:
        if raw["id"] == agent_id:
            return Member(id=raw["id"], kind=raw["kind"], name=raw["name"])
    raise InvalidRoom(f"Unknown agent {agent_id}")


def _check_room_id(room_id: str) -> str:
    if not room_id or any(token in room_id for token in ("/", "\\", "..")):
        raise InvalidRoom("Invalid room id")
    return room_id


def _require_room(room_id: str) -> Room:
    room = store.load_room(_check_room_id(room_id))
    if room is None:
        raise RoomNotFound(room_id)
    return room


def _validate_members(kind: str, members: list[Member]) -> None:
    if kind not in ("private", "group"):
        raise InvalidRoom("Invalid room type")
    humans = [member for member in members if member.kind == "human"]
    agents = [member for member in members if member.kind == "agent"]
    if len(humans) + len(agents) != len(members):
        raise InvalidRoom("Invalid member type")
    if kind == "private":
        if len(humans) != 1 or len(agents) != 1 or agents[0].id not in AGENT_IDS:
            raise InvalidRoom("A direct room needs one person and one agent")
        return
    agent_ids = {member.id for member in agents}
    if len(humans) != 1 or len(agents) < 2 or len(agent_ids) != len(agents):
        raise InvalidRoom("A group room needs one person and at least two different agents")
    if any(member.id not in AGENT_IDS for member in agents):
        raise InvalidRoom("Unknown agent in this group")


def _require_member(room: Room, sender: Member) -> Member:
    found = room.member_by_id(sender.id)
    if found is None:
        raise NotMember(sender.id)
    return found


def create_room(kind: str, title: str, members: list[Member], scene: str) -> Room:
    return _create_room(new_id("room"), kind, title, members, scene)


def _create_room(
    room_id: str,
    kind: str,
    title: str,
    members: list[Member],
    scene: str,
) -> Room:
    _check_room_id(room_id)
    _validate_members(kind, members)
    now = now_iso()
    room = Room(
        id=room_id,
        kind=kind,
        title=title,
        scene=scene,
        members=list(members),
        status="active",
        pause=None,
        created_at=now,
        updated_at=now,
    )
    with store.room_lock(room_id):
        if store.load_room(room_id) is not None:
            raise InvalidRoom(f"Room already exists {room_id}")
        store.save_room(room)
    return room


def ensure_default_rooms(human: Member) -> list[Room]:
    if human.kind != "human" or not human.id:
        raise InvalidRoom("A person is required to create the default rooms")
    rooms: list[Room] = []
    for room_id, kind, title, agent_ids, scene in DEFAULT_ROOMS:
        members = [human, *(_agent(agent_id) for agent_id in agent_ids)]
        with store.room_lock(room_id):
            existing = store.load_room(room_id)
            if existing is None:
                now = now_iso()
                existing = Room(
                    id=room_id,
                    kind=kind,
                    title=title,
                    scene=scene,
                    members=members,
                    status="active",
                    pause=None,
                    created_at=now,
                    updated_at=now,
                )
                store.save_room(existing)
            else:
                changed = False
                for member in existing.members:
                    if member.id == human.id and member.name != human.name:
                        member.name = human.name
                        changed = True
                    if member.kind == "agent":
                        current = _agent(member.id)
                        if member.name != current.name:
                            member.name = current.name
                            changed = True
                if changed:
                    existing.updated_at = now_iso()
                    store.save_room(existing)
        rooms.append(existing)
    return rooms


def get_room(room_id: str) -> Room:
    with store.room_lock(room_id):
        return _require_room(room_id)


def post_message(
    room_id: str,
    sender: Member,
    kind: str,
    content: str,
    reply_to: str | None = None,
    task_id: str | None = None,
    elapsed_ms: int | None = None,
) -> Message:
    if kind not in MESSAGE_KINDS:
        raise InvalidRoom(f"Unknown message kind {kind}")
    if kind == "answer":
        raise InvalidRoom("Answers must be written with resume_room")
    with store.room_lock(room_id):
        room = _require_room(room_id)
        _require_member(room, sender)
        if room.pause is not None and kind != "status":
            raise RoomPaused(room.pause.question)
        message = Message(
            id=new_id("msg"),
            room_id=room.id,
            sender=sender,
            kind=kind,
            content=truncate_content(content),
            reply_to=reply_to,
            task_id=task_id,
            created_at=now_iso(),
            elapsed_ms=elapsed_ms,
        )
        store.append_message(message)
        room.updated_at = message.created_at
        store.save_room(room)
        return message


def update_message(
    room_id: str,
    message_id: str,
    content: str | None = None,
    task_id: str | None = None,
    elapsed_ms: int | None = None,
) -> None:
    with store.room_lock(room_id):
        room = _require_room(room_id)
        if room.pause is not None:
            return
        messages = store.load_messages(room_id)
        for message in messages:
            if message.id != message_id:
                continue
            if content is not None:
                message.content = truncate_content(content)
            if task_id is not None:
                message.task_id = task_id
            if elapsed_ms is not None:
                message.elapsed_ms = elapsed_ms
            break
        store.save_messages(room_id, messages)


def delete_message(room_id: str, message_id: str) -> None:
    with store.room_lock(room_id):
        _require_room(room_id)
        messages = [message for message in store.load_messages(room_id) if message.id != message_id]
        store.save_messages(room_id, messages)


def list_messages(room_id: str) -> list[Message]:
    with store.room_lock(room_id):
        _require_room(room_id)
        return store.load_messages(room_id)


def list_recent(room_id: str, n: int) -> list[Message]:
    messages = list_messages(room_id)
    if n <= 0:
        return []
    return messages[-n:]


def pause_room(
    room_id: str,
    reason: str,
    question: str,
    asked_by: str,
    task_id: str | None,
    pending_action: dict[str, Any] | None,
    elapsed_ms: int | None = None,
) -> Room:
    if reason not in PAUSE_REASONS:
        raise InvalidRoom("Invalid pause reason")
    if not question:
        raise InvalidRoom("A pause needs a question")
    with store.room_lock(room_id):
        room = _require_room(room_id)
        if room.pause is not None:
            return room
        asker = room.member_by_id(asked_by)
        if asker is None:
            raise NotMember(asked_by)
        created_at = now_iso()
        room.pause = PauseState(
            reason=reason,
            question=question,
            asked_by=asked_by,
            task_id=task_id,
            pending_action=pending_action,
            created_at=created_at,
        )
        room.status = "paused"
        room.updated_at = created_at
        message = Message(
            id=new_id("msg"),
            room_id=room.id,
            sender=asker,
            kind="question" if reason == "clarify" else "permission",
            content=question,
            reply_to=None,
            task_id=task_id,
            created_at=created_at,
            elapsed_ms=elapsed_ms,
        )
        store.append_message(message)
        store.save_room(room)
        return room


def resume_room(room_id: str, human_id: str, content: str) -> Resume:
    with store.room_lock(room_id):
        room = _require_room(room_id)
        if room.pause is None:
            raise InvalidRoom("The room is not paused")
        human = room.human()
        if human is None or human.id != human_id:
            raise NotMember(human_id)
        pause = room.pause
        created_at = now_iso()
        reply_to = _latest_pause_message_id(room.id)
        message = Message(
            id=new_id("msg"),
            room_id=room.id,
            sender=human,
            kind="answer",
            content=truncate_content(content),
            reply_to=reply_to,
            task_id=pause.task_id,
            created_at=created_at,
        )
        store.append_message(message)
        pending_action = pause.pending_action
        task_id = pause.task_id
        room.pause = None
        room.status = "active"
        room.updated_at = created_at
        store.save_room(room)
        return Resume(message=message, task_id=task_id, pending_action=pending_action)


def _latest_pause_message_id(room_id: str) -> str | None:
    for message in reversed(store.load_messages(room_id)):
        if message.kind in ("question", "permission"):
            return message.id
    return None


def set_status(room_id: str, status: str, note: str) -> Room:
    if status not in ROOM_STATUSES or status == "paused":
        raise InvalidRoom("Invalid status")
    with store.room_lock(room_id):
        room = _require_room(room_id)
        created_at = now_iso()
        room.status = status
        room.updated_at = created_at
        message = Message(
            id=new_id("msg"),
            room_id=room.id,
            sender=STATUS_SENDER,
            kind="status",
            content=truncate_content(note),
            reply_to=None,
            task_id=None,
            created_at=created_at,
        )
        store.append_message(message)
        store.save_room(room)
        return room


def upsert_task(task: Task) -> Task:
    if task.status not in TASK_STATUSES:
        raise InvalidRoom("Invalid task status")
    with store.room_lock(task.room_id):
        _require_room(task.room_id)
        tasks = store.load_tasks(task.room_id)
        now = now_iso()
        if not task.id:
            task.id = new_id("task")
        for index, existing in enumerate(tasks):
            if existing.id == task.id:
                task.created_at = existing.created_at
                task.updated_at = now
                tasks[index] = task
                store.save_tasks(task.room_id, tasks)
                return task
        if not task.created_at:
            task.created_at = now
        task.updated_at = now
        tasks.append(task)
        store.save_tasks(task.room_id, tasks)
        return task


def list_tasks(room_id: str, status: str | None = None) -> list[Task]:
    with store.room_lock(room_id):
        _require_room(room_id)
        tasks = store.load_tasks(room_id)
    if status is None:
        return tasks
    return [task for task in tasks if task.status == status]
