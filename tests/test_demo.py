import json
from pathlib import Path

import pytest

from src.agents import all_profiles, load_profile
from src.context import build
from src.llm import set_complete
from src.memory import add_lesson, format_lessons
from src.models import Member
from src.orchestrator import _visible_so_far, handle_turn, request_stop
from src.sandbox import SandboxError, resolve, set_agent_root
from src.session import store
from src.session.api import ensure_default_rooms, get_room, list_messages, post_message, resume_room


def fake_model(messages: list[dict[str, str]]) -> str:
    user = messages[1]["content"]
    if "output plan" in user:
        return json.dumps(
            {
                "type": "plan",
                "summary": "拆成查方案和实现",
                "research": "查实现方案",
                "code": "写成 main.py",
            },
            ensure_ascii=False,
        )
    if "output review" in user:
        return json.dumps(
            {"type": "review", "passed": True, "content": "可以通过"},
            ensure_ascii=False,
        )
    return json.dumps({"type": "reply", "content": "Got it"}, ensure_ascii=False)


@pytest.fixture
def isolated(tmp_path: Path):
    store.set_data_root(tmp_path / "rooms")
    set_agent_root(tmp_path / "agents")
    set_complete(fake_model)
    yield
    set_complete(None)
    set_agent_root(None)
    store.set_data_root(None)


def test_sse_reader_yields_each_token():
    from src.llm import _read_stream

    class Fake:
        def __iter__(self):
            yield b'data: {"choices":[{"delta":{"content":"He"}}]}\n'
            yield b'\n'
            yield b'data: {"choices":[{"delta":{"content":"llo"}}]}\n'
            yield b"data: [DONE]\n"

    assert list(_read_stream(Fake(), None)) == ["He", "llo"]


def test_visible_text_follows_the_model_stream():
    assert _visible_so_far('{"type":"reply","content":"Hel', "reply") == "Hel"
    assert _visible_so_far('{"type":"reply","content":"Hello"}', "reply") == "Hello"
    assert _visible_so_far('{"type":"tool","name":"write_file","args":{}}', "reply") == ""
    assert _visible_so_far('{"type":"plan","summary":"Split', "plan") == "Split"


def test_profiles_define_four_roles():
    profiles = {item.id: item for item in all_profiles()}
    assert [profiles[agent_id].name for agent_id in (
        "agent:planner", "agent:researcher", "agent:coder", "agent:reviewer",
    )] == [
        "Planner",
        "Researcher",
        "Coder",
        "Reviewer",
    ]
    assert load_profile("agent:planner").summary == "理解需求、拆分任务。"
    assert load_profile("agent:researcher").summary == "查资料、找方案。"
    assert load_profile("agent:coder").summary == "实现功能。"
    assert "run_python" in load_profile("agent:coder").tools
    assert load_profile("agent:planner").tools == ()
    assert load_profile("agent:reviewer").summary == "验证结果，不通过则退回修改。"


def test_pause_stops_before_the_next_agent(isolated: None):
    human = Member(id="human:yan", kind="human", name="yan")
    ensure_default_rooms(human)
    calls = {"n": 0}

    def stopping(messages: list[dict[str, str]]) -> str:
        calls["n"] += 1
        request_stop("room_group")
        return fake_model(messages)

    set_complete(stopping)
    post_message("room_group", human, "task", "做一个小功能")
    handle_turn("room_group")
    contents = [message.content for message in list_messages("room_group")]
    assert "Paused." in contents
    assert not any("Deliver" in content for content in contents)
    assert calls["n"] == 1


def test_sandbox_blocks_other_workspaces(isolated: None):
    with pytest.raises(SandboxError):
        resolve("agent:coder", "../researcher/notes.md")
    saved = resolve("agent:coder", "main.py")
    assert saved.name == "main.py"


def test_group_demo_delegates_and_asks_to_deliver(isolated: None):
    human = Member(id="human:yan", kind="human", name="yan")
    ensure_default_rooms(human)
    post_message("room_group", human, "task", "做一个小功能")
    handle_turn("room_group")
    kinds = [message.kind for message in list_messages("room_group")]
    assert "delegation" in kinds
    contents = [message.content for message in list_messages("room_group")]
    assert any("Researcher" in content for content in contents)
    assert any("Coder" in content for content in contents)
    assert contents.count("拆成查方案和实现") == 1
    assert contents.count("Got it") == 2
    assert contents.count("可以通过") == 1
    room = get_room("room_group")
    assert room.status == "paused"
    assert room.pause is not None
    assert "Deliver" in room.pause.question

    resume_room("room_group", human.id, "yes")
    handle_turn("room_group")
    assert get_room("room_group").status == "done"
    assert "Delivery confirmed" in format_lessons("agent:coder")
    prompt = build("agent:coder", "room_group", "写成 main.py", window=0)
    # Only titles/references are disclosed until the agent asks for a body.
    assert "Delivery confirmed" not in str(prompt)
    assert "memory:mem_" in prompt[1]["content"]
