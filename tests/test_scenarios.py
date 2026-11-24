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
        "lead": ("list_files", "read_file"),
        "dev": ("list_files", "read_file", "write_file", "append_file", "edit_file", "delete_file", "run_python", "git_commit", "git_push"),
        "qa": ("list_files", "read_file", "write_file", "edit_file", "run_python", "run_tests", "git_commit", "git_push"),
        "release": ("list_files", "read_file", "write_file", "edit_file", "git_commit", "git_push"),
        "chief_editor": ("list_files", "read_file"),
        "reporter": ("search", "fetch_url", "list_files", "read_file", "write_file", "append_file", "edit_file"),
        "fact_checker": ("search", "fetch_url", "list_files", "read_file", "write_file"),
        "editor": ("list_files", "read_file", "write_file", "edit_file"),
        "fund_manager": ("list_files", "read_file"),
        "research": ("search", "fetch_url", "list_files", "read_file", "write_file", "append_file", "edit_file"),
        "risk": ("fetch_url", "list_files", "read_file", "write_file", "edit_file", "run_python"),
        "marketing": ("list_files", "read_file", "write_file", "edit_file"),
    }
    assert {role: load_profile(f"agent:{role}").tools for role in expected} == expected


def test_course_group_assigns_work_by_role(tmp_path: Path, monkeypatch):
    store.set_data_root(tmp_path / "rooms")
    set_agent_root(tmp_path / "agents")
    human = Member(id="human:yan", kind="human", name="yan")
    ensure_default_rooms(human)

    def fake(messages, stop=None, json_response=False):
        user = messages[1]["content"]
        if "output plan" in user:
            return iter([
                '{"type":"plan","summary":"Build the booking system","stages":['
                '{"id":"build","assignee":"agent:dev","goal":"Implement booking","kind":"work","depends_on":[]},'
                '{"id":"check","assignee":"agent:qa","goal":"Test booking","kind":"review","depends_on":["build"],"revises":"build"},'
                '{"id":"ship","assignee":"agent:release","goal":"Write the release notes","kind":"work","depends_on":["check"]}]}'
            ])
        if "output review" in user:
            return iter(['{"type":"review","passed":true,"content":"Booking works"}'])
        return iter(['{"type":"reply","content":"Done"}'])

    monkeypatch.setattr("src.orchestrator.iter_content", fake)
    post_message("room_group_software", human, "task", "Build a booking system")
    handle_turn("room_group_software")
    speakers = [message.sender.id for message in list_messages("room_group_software") if message.sender.kind == "agent"]
    assert speakers[0] == "agent:lead"
    assert "agent:dev" in speakers
    assert "agent:qa" in speakers
    assert "agent:release" in speakers
    assert "Deliver this result?" in [message.content for message in list_messages("room_group_software")]
    set_agent_root(None)
    store.set_data_root(None)
