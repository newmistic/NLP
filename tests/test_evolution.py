import json

import pytest

from src.context import build, read_material
from src.evolution import TaskTrace, record_episode, summarize_task, update_memory
from src.llm import set_complete
from src.memory import read_memory, recent
from src.models import Member, NotMember
from src.orchestrator import handle_turn
from src.sandbox import set_agent_root
from src.session import store
from src.session.api import (ensure_default_rooms, get_room, post_message,
                             resume_room)

AGENT = "agent:coder"
ROOM = "room_private_coder"
HUMAN = Member("human:yan", "human", "yan")
CODER = Member(AGENT, "agent", "Coder")


@pytest.fixture(autouse=True)
def isolated(tmp_path):
    set_agent_root(tmp_path / "agents")
    store.set_data_root(tmp_path / "rooms")
    ensure_default_rooms(HUMAN)
    yield
    set_complete(None)
    set_agent_root(None)
    store.set_data_root(None)


def trace(status="failed", **overrides):
    data = dict(room_id=ROOM, task_id="task_csv", goal="CSV 缺失值处理", status=status,
                evidence=("run_python: ValueError missing values",))
    data.update(overrides)
    return TaskTrace(**data)


@pytest.mark.parametrize("status", ["pending", "running", "blocked", "paused"])
def test_nonterminal_tasks_do_not_become_experience(status):
    with pytest.raises(ValueError):
        update_memory(AGENT, trace(status))
    assert recent(AGENT) == []


def test_failed_task_then_success_has_auditable_update():
    failed = update_memory(AGENT, trace())
    assert "缺失" in read_memory(AGENT, failed["id"])["next_time"]
    assert update_memory(AGENT, trace())["change"] == "unchanged"
    success = update_memory(AGENT, trace("done", evidence=("run_tests: 5 passed",)))
    assert success["id"] == failed["id"]
    assert success["version"] == 2
    assert read_memory(AGENT, failed["id"], 1)["outcome"] == "Task failed"
    assert read_memory(AGENT, failed["id"])["outcome"] == "Delivery confirmed"


def test_summarizer_failure_falls_back_to_facts():
    def broken(_):
        raise RuntimeError("API unavailable")
    result = update_memory(AGENT, trace(), summarizer=broken)
    assert read_memory(AGENT, result["id"])["evidence"] == list(trace().evidence)
    with pytest.raises(ValueError):
        summarize_task(trace(evidence=()))
    with pytest.raises(NotMember):
        update_memory("agent:planner", trace())


@pytest.mark.parametrize("evidence,label,advice", [
    ("LLMError: Model repeatedly returned malformed actions", "Action format", "一个合法 JSON"),
    ("LLMError: The model returned empty content", "Empty response", "为空"),
    ("search: No summary found", "Retrieval gap", "一手网址"),
    ("fetch_url: Client Challenge JavaScript is disabled", "Source unavailable", "不能当作正文"),
    ("run_tests: no tests ran; no collectors for index.html", "No executable tests", "不算通过"),
    ("read_file: No such file: handoff/index.html", "Missing input", "当前角色"),
])
def test_failure_lessons_identify_observed_problem_without_losing_evidence(evidence, label, advice):
    result = summarize_task(trace(goal="Repeat the report task", evidence=(evidence,)))
    assert label in result["title"]
    assert advice in result["next_time"]
    assert result["evidence"] == [evidence]
    assert result["outcome"] == "Task failed"


def test_success_does_not_promote_recovered_tool_errors_to_failure_lessons():
    result = summarize_task(trace("done", evidence=("search: No summary found", "run_tests: 5 passed")))
    assert "Retrieval gap" not in result["title"]
    assert "retrieval-gap" not in result["tags"]
    assert result["outcome"] == "Delivery confirmed"


def test_custom_strategy_is_retained_and_failure_tags_preserve_callers_tags():
    result = summarize_task(trace(evidence=("search: No summary found",),
                                  next_time="Use the project source catalogue", tags=("report",)))
    assert result["next_time"] == "Use the project source catalogue"
    assert result["tags"] == ("report", "retrieval-gap")


def test_private_episode_records_only_current_agent_and_current_request():
    post_message(ROOM, HUMAN, "chat", "OLD TASK")
    post_message(ROOM, CODER, "chat", "old output")
    post_message(ROOM, HUMAN, "chat", "CSV new task")
    post_message(ROOM, CODER, "tool_result", "run_python: missing value")
    post_message(ROOM, CODER, "chat", "Check input before processing")
    result = record_episode(ROOM, "replied")
    assert result[0]["change"] == "created"
    assert len(record_episode(ROOM, "replied")) == 1
    assert len(recent(AGENT)) == 1
    body = read_memory(AGENT, result[0]["id"])
    assert "old output" not in str(body)
    assert "not independently verified" in body["outcome"]
    assert recent("agent:researcher") == []


def test_model_reads_previous_experience_in_second_task():
    result = update_memory(AGENT, trace())
    post_message(ROOM, HUMAN, "chat", "CSV new task")
    prompts = []

    def model(messages):
        prompts.append(messages)
        if len(prompts) == 1:
            return json.dumps({"type": "context", "ref": f"memory:{result['id']}"})
        assert "ValueError missing values" in messages[1]["content"]
        return json.dumps({"type": "reply", "content": "Check missing values first"})

    set_complete(model)
    handle_turn(ROOM)
    assert len(prompts) == 2
    assert "ValueError missing values" not in str(prompts[0])
    assert result["id"] in str(prompts[0])
    assert len(recent(AGENT)) == 2


def test_planner_can_read_context_without_tools_and_keep_plan_action():
    room = "room_group"
    post_message(room, HUMAN, "task", "CSV task")
    from src.orchestrator import _run_agent
    calls = []

    def model(messages):
        calls.append(messages)
        if len(calls) == 1:
            return json.dumps({"type": "context", "ref": "progress"})
        assert "房间状态" in messages[1]["content"]
        return json.dumps({"type": "plan", "summary": "CSV", "research": "R", "code": "C"})

    set_complete(model)
    action = _run_agent(room, "agent:planner", "output plan", expect="plan", max_steps=3)
    assert action["type"] == "plan"
    assert len(calls) == 2


def test_pause_is_not_a_completed_episode():
    post_message(ROOM, HUMAN, "chat", "CSV task")
    set_complete(lambda _: json.dumps({"type": "pause", "question": "Which input?"}))
    handle_turn(ROOM)
    assert get_room(ROOM).status == "paused"
    assert recent(AGENT) == []
    resume_room(ROOM, HUMAN.id, "input.csv")
    set_complete(lambda _: json.dumps({"type": "reply", "content": "Got input.csv"}))
    handle_turn(ROOM)
    assert recent(AGENT)[0]["task"] == "CSV task"


def test_failed_review_never_produces_success_memory():
    from tests.test_demo import fake_model

    def model(messages):
        if "output review" in messages[1]["content"]:
            return json.dumps({"type": "review", "passed": False, "content": "Tests failed"})
        return fake_model(messages)

    set_complete(model)
    post_message("room_group", HUMAN, "task", "CSV task")
    handle_turn("room_group")
    resume_room("room_group", HUMAN.id, "yes")
    handle_turn("room_group")
    assert get_room("room_group").status == "stopped"
    assert recent(AGENT)[0]["outcome"] == "Task failed"
    assert "Tests failed" in str(recent(AGENT)[0]["evidence"])


def test_io_failure_in_memory_does_not_change_private_execution(monkeypatch):
    import src.evolution as evolution

    def unavailable(*args, **kwargs):
        raise OSError("Disk unavailable")

    monkeypatch.setattr(evolution, "save_memory", unavailable)
    set_complete(lambda _: json.dumps({"type": "reply", "content": "done"}))
    post_message(ROOM, HUMAN, "chat", "CSV task")
    handle_turn(ROOM)
    assert get_room(ROOM).status == "active"


def test_model_failure_before_first_output_is_recorded():
    from src.llm import LLMError

    def failing(_):
        raise LLMError("Rate limit exhausted")

    set_complete(failing)
    post_message(ROOM, HUMAN, "chat", "CSV task")
    handle_turn(ROOM)
    assert recent(AGENT)[0]["outcome"] == "Task failed"
    assert "Rate limit exhausted" in str(recent(AGENT)[0]["evidence"])


@pytest.mark.parametrize("passed", ["false", "true", 1, None])
def test_nonboolean_review_cannot_establish_success(passed):
    from src.orchestrator import _review
    set_complete(lambda _: json.dumps({"type": "review", "passed": passed, "content": "unverified"}))
    assert _review("room_group", "CSV task", "candidate")[0] is False


def test_unstructured_review_and_substring_approval_are_rejected():
    from src.orchestrator import _approved, _finish_action
    assert _finish_action({"type": "reply", "content": "Tests failed"}, "review")["passed"] is False
    assert not _approved("not okay")
    assert not _approved("yesterday")
    assert _approved("YES!")
