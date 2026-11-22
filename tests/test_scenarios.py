from pathlib import Path

from src.agents import load_profile
from src.models import Member
from src.orchestrator import handle_turn
from src.sandbox import set_agent_root
from src.session import store
from src.session.api import SOFTWARE, NEWSROOM, FUND, PROJECT, ensure_default_rooms, get_room, list_messages, post_message


def _ids(room_id: str) -> set[str]:
    room = get_room(room_id)
    return {member.id for member in room.members if member.kind == "agent"}


def test_each_scenario_has_its_own_group(tmp_path: Path):
    store.set_data_root(tmp_path / "rooms")
    human = Member(id="human:yan", kind="human", name="yan")
    ensure_default_rooms(human)
    assert _ids("room_group_software") == set(SOFTWARE)
    assert _ids("room_group_newsroom") == set(NEWSROOM)
    assert _ids("room_group_fund") == set(FUND)
    assert _ids("room_group") == set(PROJECT)
    assert _ids("room_group_software").isdisjoint(_ids("room_group_newsroom"))
    assert _ids("room_group_newsroom").isdisjoint(_ids("room_group_fund"))
    assert _ids("room_group_fund").isdisjoint(_ids("room_group"))
    direct = get_room("room_private_lead")
    assert [member.id for member in direct.members] == ["human:yan", "agent:lead"]
    store.set_data_root(None)


def test_course_scenario_tool_permissions():
    expected = {
        "lead": (),
        "dev": ("list_files", "read_file", "write_file", "edit_file", "run_python"),
        "qa": ("list_files", "read_file", "run_tests"),
        "release": ("list_files", "read_file", "write_file"),
        "chief_editor": (),
        "reporter": ("search", "fetch_url"),
        "fact_checker": ("search", "fetch_url"),
        "editor": ("list_files", "read_file", "write_file", "edit_file"),
        "fund_manager": (),
        "research": ("search", "fetch_url"),
        "risk": ("list_files", "read_file"),
        "marketing": ("list_files", "read_file", "write_file", "edit_file"),
    }
    assert {role: load_profile(f"agent:{role}").tools for role in expected} == expected


def test_scenario_group_replies_in_member_order(tmp_path: Path, monkeypatch):
    store.set_data_root(tmp_path / "rooms")
    set_agent_root(tmp_path / "agents")
    human = Member(id="human:yan", kind="human", name="yan")
    ensure_default_rooms(human)

    def fake(_messages):
        return '{"type":"reply","content":"Got it"}'

    monkeypatch.setattr("src.orchestrator.iter_content",
                        lambda messages, stop=None, json_response=False: iter([fake(messages)]))
    post_message("room_group_software", human, "task", "Build a booking system")
    handle_turn("room_group_software")
    speakers = [message.sender.id for message in list_messages("room_group_software") if message.sender.kind == "agent"]
    assert speakers == ["agent:lead", "agent:dev", "agent:qa", "agent:release"]
    assert get_room("room_group_software").pause is None
    set_agent_root(None)
    store.set_data_root(None)
