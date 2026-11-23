import json

import pytest

from src.context import build, read_material
from src.memory import save_memory
from src.models import Member, NotMember, Task
from src.progress import render_progress, sync_progress
from src.sandbox import agent_home, set_agent_root
from src.session import store
from src.session.api import ensure_default_rooms, pause_room, post_message, resume_room, upsert_task
from src.session.history import list_history, start_new_chat

AGENT = "agent:coder"
ROOM = "room_private_coder"
HUMAN = Member("human:yan", "human", "yan")


@pytest.fixture(autouse=True)
def isolated(tmp_path):
    set_agent_root(tmp_path / "agents")
    store.set_data_root(tmp_path / "rooms")
    ensure_default_rooms(HUMAN)
    yield
    set_agent_root(None)
    store.set_data_root(None)


def task(title="CSV task", status="running", task_id="task_1"):
    return upsert_task(Task(task_id, ROOM, None, title, title, AGENT, status,
                            HUMAN.id, None, "", ""))


def test_room_membership_and_private_isolation():
    post_message("room_private_planner", HUMAN, "chat", "private secret")
    post_message(ROOM, HUMAN, "chat", "CSV task")
    assert "private secret" not in str(build(AGENT, ROOM, "do it"))
    with pytest.raises(NotMember):
        build("agent:researcher", ROOM, "steal")
    with pytest.raises(NotMember):
        read_material("agent:researcher", ROOM, "progress")


def test_tool_prompt_explains_only_permitted_arguments():
    prompt = build("agent:dev", "room_private_dev", "edit a file")
    system = prompt[0]["content"]
    assert system.startswith("你是 Software Developer。\n")
    assert '- edit_file: {"path":' in system
    assert '"old":"必须精确匹配的原文，必填且不能为空"' in system
    assert "- search:" not in system
    assert '{"type":"reply","content":"给页面上的人看的英文","artifacts":["result.md"]}' in system
    planner = build("agent:planner", "room_private_planner", "coordinate")
    assert "工具参数格式：\n无" in planner[0]["content"]


def test_group_planning_uses_dispatcher_schema_without_competing_legacy_fields(monkeypatch):
    from src import llm, orchestrator

    planned = {"type": "plan", "summary": "Validate input", "stages": [
        {"id": "check", "assignee": AGENT, "goal": "Validate CSV input",
         "kind": "work", "depends_on": []},
    ]}
    prompts = []

    def model(messages):
        prompts.append(messages)
        return json.dumps(planned)

    monkeypatch.setattr(llm, "_override", model)
    post_message("room_group", HUMAN, "task", "Validate CSV input")
    action = orchestrator._run_agent("room_group", "agent:planner", "Plan the task",
                                     expect="plan", max_steps=0)
    assert {key: action[key] for key in planned} == planned
    system = prompts[0][0]["content"]
    assert '"stages":' in system
    assert '"research":' not in system and '"code":' not in system


def test_hard_budget_and_current_request_survives_tool_flood():
    post_message(ROOM, HUMAN, "chat", "CURRENT REQUIREMENT")
    coder = Member(AGENT, "agent", "Coder")
    for _ in range(24):
        post_message(ROOM, coder, "tool_result", "X" * 3900)
    prompt = build(AGENT, ROOM, "CURRENT TASK", max_chars=5000)
    assert sum(len(m["content"]) for m in prompt) <= 5000
    assert "CURRENT REQUIREMENT" in prompt[1]["content"]
    assert "CURRENT TASK" in prompt[1]["content"]
    assert "可用工具" in prompt[0]["content"]
    with pytest.raises(ValueError, match="budget"):
        build(AGENT, ROOM, "Z" * 20000, max_chars=5000)


def test_followup_chat_keeps_the_original_task_as_the_request_anchor():
    post_message(ROOM, HUMAN, 'task', 'Produce the requested analysis with cited evidence.')
    post_message(ROOM, HUMAN, 'chat', 'Resume the interrupted check without rewriting the files.')
    text = build(AGENT, ROOM, 'Verify the saved result.')[1]['content']
    assert '原始任务：\nProduce the requested analysis with cited evidence.' in text
    assert '当前人的请求：\nResume the interrupted check without rewriting the files.' in text


def test_catalog_then_explicit_body_only():
    item = save_memory(AGENT, title="CSV", task="CSV", outcome="failed",
                       next_time="SECRET STRATEGY", evidence=["actual test"], event_id="1")
    post_message(ROOM, HUMAN, "chat", "CSV")
    prompt = build(AGENT, ROOM, "CSV")
    assert item["id"] in str(prompt)
    assert "SECRET STRATEGY" not in str(prompt)
    assert "SECRET STRATEGY" in read_material(AGENT, ROOM, f"memory:{item['id']}")
    assert len(read_material(AGENT, ROOM, f"memory:{item['id']}", max_chars=30)) <= 30


def test_long_goals_and_evidence_cannot_hide_the_next_strategy():
    from src.memory import read_memory

    evidence = "tool output " * 2000
    goal = "Original task " * 1000
    item = save_memory(AGENT, title="CSV validation", task=goal, outcome="Task failed",
                       next_time="Validate missing values before aggregation",
                       evidence=[evidence], event_id="long-trace")
    body = read_material(AGENT, ROOM, f"memory:{item['id']}")
    assert "Validate missing values before aggregation" in body
    assert "Task failed" in body
    assert "证据：" in body
    assert "节选" in body and "材料已截断" in body
    assert len(body) <= 4000
    assert read_memory(AGENT, item["id"])["evidence"] == [evidence]
    assert read_memory(AGENT, item["id"])["task"] == goal


def test_old_message_is_accessible_only_in_current_room():
    old = post_message(ROOM, HUMAN, "chat", "old material")
    for _ in range(15):
        post_message(ROOM, HUMAN, "chat", "new")
    assert "old material" not in str(build(AGENT, ROOM, "new", window=2))
    assert "old material" in read_material(AGENT, ROOM, f"message:{old.id}")
    other = post_message("room_private_planner", HUMAN, "chat", "other")
    with pytest.raises(ValueError):
        read_material(AGENT, ROOM, f"message:{other.id}")


def test_history_reference_rejects_path_traversal():
    old = post_message(ROOM, HUMAN, "chat", "archived evidence")
    start_new_chat(ROOM)
    conv = list_history(ROOM)[0]["id"]
    assert f"history:{conv}" in str(build(AGENT, ROOM, "new task"))
    assert f"history:{conv}:{old.id}" in read_material(AGENT, ROOM, f"history:{conv}")
    assert "archived evidence" in read_material(AGENT, ROOM, f"history:{conv}:{old.id}")
    with pytest.raises(ValueError):
        read_material(AGENT, ROOM, "history:../../secret:x")


def test_progress_uses_live_tasks_and_new_chat_clears_it():
    first = task()
    task("Other task", task_id="task_2")
    assert first.id in render_progress(AGENT, ROOM, first.id)
    assert "Other task" in read_material(AGENT, ROOM, "progress")
    first.status, first.result = "done", "verified"
    upsert_task(first)
    sync_progress(ROOM)
    assert (store.room_dir(ROOM) / "progress.md").exists()
    assert len(list((store.room_dir(ROOM) / "progress_archive").glob("*.md"))) == 1
    assert (agent_home(AGENT) / "workspace" / "progress" / f"{ROOM}.md").exists()
    start_new_chat(ROOM)
    assert "Other task" not in str(build(AGENT, ROOM, "new task"))
    with pytest.raises(ValueError):
        build(AGENT, ROOM, "task", task_id=first.id)


def test_original_goal_survives_clarification_and_tool_flood():
    post_message(ROOM, HUMAN, "chat", "ORIGINAL REQUIREMENT")
    pause_room(ROOM, "clarify", "Which file?", AGENT, None, None)
    resume_room(ROOM, HUMAN.id, "input.csv")
    for _ in range(15):
        post_message(ROOM, Member(AGENT, "agent", "Coder"), "tool_result", "X" * 1000)
    prompt = build(AGENT, ROOM, "continue", window=2, max_chars=5000)
    assert "ORIGINAL REQUIREMENT" in prompt[1]["content"]
    assert "input.csv" in prompt[1]["content"]


def test_large_accumulated_tool_outputs_are_trimmed_not_current_instruction():
    post_message(ROOM, HUMAN, "chat", "REQUIREMENT")
    prompt = build(AGENT, ROOM, "CURRENT TASK", max_chars=5000,
                   observations="old result " * 5000 + "LATEST RESULT")
    assert sum(len(m["content"]) for m in prompt) <= 5000
    assert "CURRENT TASK" in prompt[1]["content"]
    assert "LATEST RESULT" in prompt[1]["content"]


def test_multi_format_review_can_retain_source_and_final_files_within_a_larger_budget():
    evidence = 'PRIMARY SOURCE\n' + 'S' * 10000 + '\nFINAL FORMAT\n' + 'F' * 10000
    prompt = build(AGENT, ROOM, 'Compare the final formats against the source.',
                   observations=evidence, max_chars=32000, observation_limit=24000)
    assert sum(len(message['content']) for message in prompt) <= 32000
    assert 'PRIMARY SOURCE' in prompt[1]['content']
    assert 'FINAL FORMAT' in prompt[1]['content']
    hidden = build(AGENT, ROOM, 'Answer the question.', observations='PRIVATE OLD OUTPUT', observation_limit=0)
    assert 'PRIVATE OLD OUTPUT' not in str(hidden)
