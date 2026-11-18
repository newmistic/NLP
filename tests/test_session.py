import json
from pathlib import Path

import pytest

from src.models import (
    InvalidRoom,
    Member,
    Message,
    NotMember,
    PauseState,
    Room,
    RoomNotFound,
    RoomPaused,
    Task,
    ToolResult,
)
from src.session.api import (
    DEFAULT_ROOMS,
    create_room,
    ensure_default_rooms,
    get_room,
    list_messages,
    list_recent,
    list_tasks,
    pause_room,
    post_message,
    resume_room,
    set_status,
    upsert_task,
)
from src.session import store
from stubs.orchestrator import handle_turn

FIXTURES = Path(__file__).parent / "fixtures"
ROOM_IDS = [
    "room_private_planner",
    "room_private_researcher",
    "room_private_coder",
    "room_private_reviewer",
    "room_group",
]


@pytest.fixture
def rooms_root(tmp_path: Path):
    root = tmp_path / "rooms"
    root.mkdir()
    store.set_data_root(root)
    yield root
    store.set_data_root(None)


def human(name: str = "yan") -> Member:
    return Member(id="human:yan", kind="human", name=name)


def agent(agent_id: str, name: str) -> Member:
    return Member(id=agent_id, kind="agent", name=name)


def test_fixtures_match_models():
    Member.from_dict(json.loads((FIXTURES / "member.json").read_text(encoding="utf-8")))
    Room.from_dict(json.loads((FIXTURES / "room.json").read_text(encoding="utf-8")))
    Message.from_dict(json.loads((FIXTURES / "message.json").read_text(encoding="utf-8")))
    PauseState.from_dict(json.loads((FIXTURES / "pause.json").read_text(encoding="utf-8")))
    Task.from_dict(json.loads((FIXTURES / "task.json").read_text(encoding="utf-8")))
    ToolResult.from_dict(json.loads((FIXTURES / "tool_result.json").read_text(encoding="utf-8")))


def test_five_rooms_are_isolated(rooms_root: Path):
    rooms = ensure_default_rooms(human())
    assert [room.id for room in rooms] == [item[0] for item in DEFAULT_ROOMS]
    assert set(ROOM_IDS) <= {room.id for room in rooms}
    post_message("room_private_planner", human(), "chat", "只在 planner")
    assert list_messages("room_private_researcher") == []
    assert list_messages("room_private_coder") == []
    assert list_messages("room_private_reviewer") == []
    assert list_messages("room_group") == []
    assert list_messages("room_private_planner")[0].content == "只在 planner"
    assert list_recent("room_private_planner", 2)[0].room_id == "room_private_planner"


def test_group_stores_split_and_delegation(rooms_root: Path):
    ensure_default_rooms(human())
    planner = agent("agent:planner", "Planner")
    reviewer = agent("agent:reviewer", "Reviewer")
    post_message("room_group", human(), "task", "做一个功能")
    post_message("room_group", planner, "task", "拆成查方案和实现")
    post_message(
        "room_group",
        planner,
        "delegation",
        "请 Researcher 查实现方案",
        task_id="task_01",
    )
    post_message(
        "room_group",
        planner,
        "delegation",
        "请 Coder 实现功能",
        task_id="task_02",
    )
    post_message(
        "room_group",
        reviewer,
        "delegation",
        "验证不通过，退回 Coder 修改",
        task_id="task_02",
    )
    kinds = [message.kind for message in list_messages("room_group")]
    assert kinds == ["task", "task", "delegation", "delegation", "delegation"]


def test_pause_blocks_agents_and_resume_returns_action(rooms_root: Path):
    ensure_default_rooms(human())
    pending = {"tool": "delete_file", "path": "draft.md"}
    paused = pause_room(
        "room_group",
        reason="permission",
        question="是否允许删除 draft.md？",
        asked_by="agent:coder",
        task_id="task_09",
        pending_action=pending,
    )
    assert paused.status == "paused"
    coder = agent("agent:coder", "Coder")
    with pytest.raises(RoomPaused):
        post_message("room_group", coder, "chat", "我再删一次")
    with pytest.raises(RoomPaused):
        post_message("room_group", human(), "chat", "等一下")
    kept = pause_room(
        "room_group",
        reason="clarify",
        question="另一个问题",
        asked_by="agent:planner",
        task_id="task_other",
        pending_action={"action": "other"},
    )
    assert kept.pause is not None
    assert kept.pause.question == "是否允许删除 draft.md？"
    assert kept.pause.pending_action == pending
    resumed = resume_room("room_group", "human:yan", "允许")
    assert resumed.task_id == "task_09"
    assert resumed.pending_action == pending
    assert resumed.message.kind == "answer"
    assert resumed.message.content == "允许"
    room = get_room("room_group")
    assert room.status == "active"
    assert room.pause is None


def test_state_survives_reload(rooms_root: Path):
    ensure_default_rooms(human())
    post_message("room_group", human(), "task", "高层任务")
    pause_room(
        "room_group",
        reason="permission",
        question="是否交付？",
        asked_by="agent:reviewer",
        task_id="task_09",
        pending_action={"action": "deliver"},
    )
    upsert_task(
        Task(
            id="task_09",
            room_id="room_group",
            parent_id=None,
            title="交付",
            goal="等人确认",
            assignee="agent:reviewer",
            status="blocked",
            created_by="agent:planner",
            result=None,
            created_at="",
            updated_at="",
        )
    )
    saved = json.loads((rooms_root / "room_group" / "room.json").read_text(encoding="utf-8"))
    assert saved["pause"]["question"] == "是否交付？"
    assert saved["status"] == "paused"
    lines = (rooms_root / "room_group" / "messages.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    reloaded = get_room("room_group")
    assert reloaded.pause is not None
    assert reloaded.pause.question == "是否交付？"
    assert list_tasks("room_group")[0].title == "交付"
    assert list_messages("room_group")[0].content == "高层任务"


def test_rename_keeps_history(rooms_root: Path):
    ensure_default_rooms(human())
    post_message("room_private_coder", human(), "chat", "记住这句")
    ensure_default_rooms(human("小研"))
    room = get_room("room_private_coder")
    assert room.members[0].name == "小研"
    assert list_messages("room_private_coder")[0].content == "记住这句"
    assert len(list(rooms_root.iterdir())) == len(DEFAULT_ROOMS)


def test_truncates_long_content_and_rejects_outsiders(rooms_root: Path):
    ensure_default_rooms(human())
    message = post_message("room_private_planner", human(), "chat", "a" * 4001)
    assert message.content == ("a" * 4000) + "…已截断"
    outsider = Member(id="human:other", kind="human", name="other")
    with pytest.raises(NotMember):
        post_message("room_private_planner", outsider, "chat", "hi")
    with pytest.raises(RoomNotFound):
        get_room("missing")
    with pytest.raises(InvalidRoom):
        create_room("group", "不完整", [human()], "build_team")


def test_recent_messages_and_tool_result(rooms_root: Path):
    ensure_default_rooms(human())
    for index in range(3):
        post_message("room_private_researcher", human(), "chat", f"第{index}句")
    recent = list_recent("room_private_researcher", 2)
    assert [message.content for message in recent] == ["第1句", "第2句"]
    researcher = agent("agent:researcher", "Researcher")
    posted = post_message(
        "room_private_researcher",
        researcher,
        "tool_result",
        "检索到 3 条摘要",
    )
    assert posted.kind == "tool_result"
    assert list_recent("room_group", 5) == []


def test_set_status_while_paused(rooms_root: Path):
    ensure_default_rooms(human())
    pause_room(
        "room_group",
        reason="clarify",
        question="需求里的用户是谁？",
        asked_by="agent:planner",
        task_id=None,
        pending_action=None,
    )
    room = set_status("room_group", "stopped", "评测停住")
    assert room.status == "stopped"
    assert room.pause is not None
    assert list_messages("room_group")[-1].kind == "status"
    assert list_messages("room_group")[-1].content == "评测停住"


def test_stub_replies_and_pauses(rooms_root: Path):
    ensure_default_rooms(human())
    post_message("room_private_planner", human(), "chat", "你好")
    handle_turn("room_private_planner")
    reply = list_messages("room_private_planner")[-1]
    assert reply.sender.id == "agent:planner"
    assert reply.content == "收到"
    before = len(list_messages("room_private_planner"))
    handle_turn("room_private_planner")
    assert len(list_messages("room_private_planner")) == before

    post_message("room_group", human(), "task", "做完就交付")
    handle_turn("room_group")
    room = get_room("room_group")
    assert room.status == "paused"
    assert room.pause is not None
    assert room.pause.question == "是否交付？"
    assert room.pause.asked_by == "agent:reviewer"
    paused_len = len(list_messages("room_group"))
    handle_turn("room_group")
    assert len(list_messages("room_group")) == paused_len
    resume_room("room_group", "human:yan", "允许")
    handle_turn("room_group")
    assert list_messages("room_group")[-1].content == "收到"


def test_concurrent_appends(rooms_root: Path):
    from threading import Thread

    ensure_default_rooms(human())

    def send(index: int) -> None:
        post_message("room_private_reviewer", human(), "chat", f"n{index}")

    threads = [Thread(target=send, args=(index,)) for index in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    contents = {message.content for message in list_messages("room_private_reviewer")}
    assert contents == {f"n{index}" for index in range(20)}
