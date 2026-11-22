import json
from contextlib import nullcontext

import pytest

from src import llm
from src.orchestrator import _run_agent
from src.sandbox import workspace
from src.scenario_skills import SkillCatalog
from src.session import api
from test_real_runtime import REPLY, REVIEW, runtime, send


ROOM = "room_private_dev"
SOFTWARE_ROOM = "room_group_software"


def tool(name, **args):
    return {"type": "tool", "name": name, "args": args}


@pytest.mark.parametrize(("base", "structured", "expected"), [
    ("https://api.deepseek.com", True, True),
    ("https://api.deepseek.com", False, False),
    ("http://127.0.0.1:8501/v1", True, False),
])
def test_official_deepseek_structured_requests_use_json_mode(monkeypatch, base, structured, expected):
    monkeypatch.setattr(llm, "_active", lambda: ("DeepSeek", "local-test-key", base, "deepseek-chat"))

    def fake_open(request, *, timeout):
        params = json.loads(request.data)
        assert (params.get("response_format") == {"type": "json_object"}) is expected
        return nullcontext([b'data: {"choices":[{"delta":{"content":"{}"}}]}\n', b'data: [DONE]\n'])

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_open)
    assert list(llm.iter_content([{"role": "system", "content": "Return a JSON object."}],
                                 json_response=structured)) == ["{}"]


@pytest.mark.parametrize("malformation", ["extra_brace", "two_actions", "duplicate_args"])
def test_action_repair_runs_only_the_corrected_write(runtime, malformation):
    provider, human, _ = runtime
    attempted = json.dumps(tool("write_file", path="unapproved.txt", content="discard this"))
    malformed = {
        "extra_brace": attempted + "}",
        "two_actions": attempted + "\n" + attempted,
        "duplicate_args": attempted[:-1] + ', "args": {"path": "unapproved.txt", "content": "also discard"}}',
    }[malformation]
    corrected = json.dumps(tool("write_file", path="approved.txt", content="corrected action"))
    provider.queue("dev", malformed, f"```json\n{corrected}\n```", REPLY)

    send(human, "Write the expected probe file", room=ROOM)

    assert not (workspace("agent:dev") / "unapproved.txt").exists()
    assert (workspace("agent:dev") / "approved.txt").read_text() == "corrected action"
    assert "Action format error:" in provider.prompts[1][1][0]["content"]
    assert [message.content for message in api.list_messages(ROOM) if message.kind == "tool_result"] == [
        "write_file: Wrote approved.txt"
    ]


def test_repeated_workspace_read_gives_correction_and_recovers_after_write(runtime):
    provider, human, _ = runtime
    provider.queue(
        "dev", tool("list_files"), tool("list_files"),
        tool("write_file", path="probe.txt", content="written"), tool("list_files"), REPLY,
    )

    send(human, "Write the expected probe file and check it", room=ROOM)

    assert "Repeated list_files returned the same data" in provider.prompts[2][1][-1]["content"]
    effects = [message.content for message in api.list_messages(ROOM) if message.kind == "tool_result"]
    assert len(effects) == 3
    assert effects[1] == "write_file: Wrote probe.txt"
    assert "probe.txt" in effects[2]


def test_repeated_workspace_read_stops_after_corrections(runtime):
    provider, human, _ = runtime
    provider.queue("dev", *(tool("list_files") for _ in range(4)))

    send(human, "Work on the requested task", room=ROOM)

    messages = api.list_messages(ROOM)
    assert sum(message.kind == "tool_result" for message in messages) == 1
    assert any("repeatedly requested an unchanged workspace read" in message.content for message in messages)


def test_file_pages_expose_the_page_end_and_next_offset_to_the_model(runtime):
    provider, human, _ = runtime
    file = workspace("agent:dev") / "long.txt"
    file.write_text("x" * 3990 + "FIRST_PAGE" + "SECOND_PAGE", encoding="utf-8")

    def read_second_page(messages):
        assert "FIRST_PAGE" in messages[-1]["content"]
        assert "offset=4000" in messages[-1]["content"]
        return tool("read_file", path="long.txt", offset=4000)

    def finish(messages):
        assert "SECOND_PAGE" in messages[-1]["content"]
        return REPLY

    provider.queue("dev", tool("read_file", path="long.txt"), read_second_page, finish)
    send(human, "Read both pages of long.txt", room=ROOM)

    messages = api.list_messages(ROOM)
    assert sum(message.kind == "tool_result" for message in messages) == 2
    assert messages[-1].content == REPLY["content"]


def test_artifact_stage_keeps_distinct_pages_and_moves_to_output_after_repeated_reads(runtime):
    provider, human, _ = runtime
    dev = workspace("agent:dev")
    (dev / "input.txt").write_text("x" * 3990 + "FIRST_PAGE" + "SECOND_PAGE", encoding="utf-8")

    def try_one_more_read(messages):
        assert "- write_file:" in messages[0]["content"]
        assert "- read_file:" not in messages[0]["content"]
        assert messages[-1]["content"].count("FIRST_PAGE") == 1
        assert "SECOND_PAGE" in messages[-1]["content"]
        return tool("list_files")

    def write_output(messages):
        assert "Choose an output tool now" in messages[0]["content"]
        return tool("run_python", code="from pathlib import Path; Path('output.py').write_text('print(42)\\n')")

    def finish_after_output(messages):
        assert "- read_file:" in messages[0]["content"]
        return REPLY

    provider.queue(
        "dev", tool("read_file", path="input.txt"), tool("read_file", path="input.txt", offset=4000),
        tool("read_file", path="./input.txt"), tool("read_file", path="input.txt"),
        tool("run_python", code="print('Inspected files')"), try_one_more_read, write_output, finish_after_output,
    )
    api.post_message(ROOM, human, "task", "Create output.py from input.txt")
    skill = SkillCatalog.from_directory().select("software_delivery")
    action = _run_agent(ROOM, "agent:dev", "Produce the requested file", max_steps=8,
                        requires_output=True, output_skill=skill)

    assert action["content"] == REPLY["content"]
    assert (dev / "output.py").read_text() == "print(42)\n"
    assert not any(message.content.startswith("list_files:") for message in api.list_messages(ROOM))


def test_artifact_stage_stops_trying_different_missing_paths(runtime):
    provider, human, _ = runtime

    def use_remaining_tools(messages):
        assert "- read_file:" not in messages[0]["content"]
        assert "No such file: missing-b.txt" in messages[-1]["content"]
        return tool("write_file", path="output.txt", content="built")

    provider.queue(
        "dev", tool("read_file", path="missing-a.txt"), tool("read_file", path="missing-b.txt"),
        use_remaining_tools, REPLY,
    )
    api.post_message(ROOM, human, "task", "Create output.txt")
    action = _run_agent(ROOM, "agent:dev", "Produce the requested file", max_steps=8, requires_output=True)

    assert action["type"] == "reply"
    assert (workspace("agent:dev") / "output.txt").read_text() == "built"


def test_review_moves_from_unchanged_reads_to_real_test_before_approval(runtime):
    provider, human, _ = runtime
    qa = workspace("agent:qa")
    (qa / "test_example.py").write_text("def test_example():\n    assert 3 == 3\n", encoding="utf-8")

    def premature_verdict(messages):
        assert "- run_tests:" in messages[0]["content"]
        assert "- read_file:" not in messages[0]["content"]
        return {"type": "review", "passed": True, "content": "Unverified approval"}

    def perform_test(messages):
        assert "Use a listed test tool" in messages[0]["content"]
        return tool("run_tests", path="test_example.py")

    provider.queue(
        "qa", tool("read_file", path="test_example.py"), tool("read_file", path="test_example.py"),
        tool("read_file", path="test_example.py"), premature_verdict, perform_test, REVIEW,
    )
    api.post_message(SOFTWARE_ROOM, human, "task", "Verify the example")
    result = _run_agent(SOFTWARE_ROOM, "agent:qa", "Check the test", expect="review",
                        max_steps=8, graph_stage=True)

    messages = api.list_messages(SOFTWARE_ROOM)
    assert result["passed"] is True
    assert not any(message.content == "Unverified approval" for message in messages)
    assert any("1 passed" in message.content for message in messages if message.kind == "tool_result")


def test_review_corrects_a_progress_reply_after_a_successful_test(runtime):
    provider, human, _ = runtime
    (workspace("agent:qa") / "test_example.py").write_text("def test_example():\n    assert True\n", encoding="utf-8")

    def finish_review(messages):
        assert "A progress reply is not a review result" in messages[0]["content"]
        assert "1 passed" in messages[-1]["content"]
        return REVIEW

    provider.queue("qa", tool("run_tests", path="test_example.py"),
                   {"type": "reply", "content": "Tests ran. I will send a conclusion next."}, finish_review)
    api.post_message(SOFTWARE_ROOM, human, "task", "Verify the example")
    result = _run_agent(SOFTWARE_ROOM, "agent:qa", "Check the test", expect="review",
                        max_steps=4, graph_stage=True)

    assert result["passed"] is True


def test_directory_suite_requirement_recovers_before_qa_without_renaming_the_test(runtime):
    provider, human, _ = runtime
    provider.queue("lead", {
        "type": "plan", "summary": "Create a runnable program and verify it", "skill": "software_delivery",
        "stages": [
            {"id": "implement", "assignee": "agent:dev", "kind": "work", "depends_on": [],
             "goal": "Create a runnable Python program and its tests"},
            {"id": "verify", "assignee": "agent:qa", "kind": "review", "depends_on": ["implement"],
             "revises": "implement", "goal": "Execute the handed-off tests"},
        ],
    })
    def write_missing_suite(messages):
        assert "QA plan requires runnable tests" in messages[-1]["content"]
        assert all(role != "qa" for role, _ in provider.prompts)
        return tool("write_file", path="test_app.py", content="def test_app():\n    assert 2 + 2 == 4\n")

    provider.queue("dev", tool("write_file", path="app.py", content="print('ready')\n"), REPLY,
                   write_missing_suite, REPLY)

    def test_handed_off_output(_):
        qa = workspace("agent:qa")
        path, = list((qa / "handoff").rglob("test_app.py"))
        return tool("run_tests", path=path.relative_to(qa).as_posix())

    provider.queue("qa", test_handed_off_output, REVIEW)
    send(human, "/plan Create a runnable Python program with tests", room=SOFTWARE_ROOM)

    messages = api.list_messages(SOFTWARE_ROOM)
    assert all("should revise" not in message.content for message in messages)
    assert any("1 passed" in message.content for message in messages if message.kind == "tool_result")
    assert api.get_room(SOFTWARE_ROOM).pause.question == "Deliver this result?"
