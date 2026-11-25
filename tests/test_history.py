from pathlib import Path

from src.models import Member
from src.session import store
from src.session.api import ensure_default_rooms, get_room, list_messages, pause_room, post_message
from src.session.history import list_history, load_history, open_history, start_new_chat


def test_new_chat_archives_messages_and_clears_pause(tmp_path: Path):
    store.set_data_root(tmp_path)
    try:
        human = Member(id="human:yan", kind="human", name="Me")
        ensure_default_rooms(human)
        post_message("room_private_planner", human, "chat", "记住这个方案")
        pause_room(
            "room_private_planner",
            reason="clarify",
            question="Need a detail?",
            asked_by="agent:planner",
            task_id=None,
            pending_action={"action": "clarify"},
        )
        dispatch = store.room_dir("room_private_planner") / "dispatch.json"
        dispatch.write_text('{"parent_id": "task_missing"}', encoding="utf-8")
        assert start_new_chat("room_private_planner")
        assert list_messages("room_private_planner") == []
        assert get_room("room_private_planner").pause is None
        assert not dispatch.exists()
        saved = list_history("room_private_planner")
        assert len(saved) == 1
        assert saved[0]["title"] == "记住这个方案"
        restored = load_history("room_private_planner", saved[0]["id"])
        assert restored[0].content == "记住这个方案"
        assert start_new_chat("room_private_planner") is False
        assert len(list_history("room_private_planner")) == 1
        post_message("room_private_planner", human, "chat", "这是新的一轮")
        dispatch.write_text('{"parent_id": "task_missing"}', encoding="utf-8")
        assert open_history("room_private_planner", saved[0]["id"])
        restored_live = list_messages("room_private_planner")
        assert restored_live[0].content == "记住这个方案"
        assert get_room("room_private_planner").pause is None
        assert not dispatch.exists()
        titles = [item["title"] for item in list_history("room_private_planner")]
        assert "记住这个方案" not in titles
        assert "这是新的一轮" in titles
    finally:
        store.set_data_root(None)
