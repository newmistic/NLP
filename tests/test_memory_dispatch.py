"""B/D integration with real session, context, dispatcher and memory storage."""
import json
from collections import deque

import pytest

from src import orchestrator as orch
from src.evolution import record_plan
from src.llm import LLMError, set_complete
from src.memory import memory_changes, read_memory, recent
from src.models import Member
from src.sandbox import set_agent_root
from src.session import store
from src.session.api import ensure_default_rooms, get_room, list_tasks, post_message, resume_room
from src.tools import ExecutionResult

ROOM = "room_group"
HUMAN = Member("human:yan", "human", "yan")
PLAN = {"type": "plan", "summary": "CSV analysis", "research": "Research CSV missing values",
        "code": "Calculate CSV mean", "review": "Verify CSV mean"}
REPLY = {"type": "reply", "content": "Completed"}
PASS = {"type": "review", "passed": True, "content": "Verified mean is correct"}
FAIL = {"type": "review", "passed": False, "content": "Missing values were not handled"}


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    store.set_data_root(tmp_path / "rooms")
    set_agent_root(tmp_path / "agents")
    ensure_default_rooms(HUMAN)
    queues = {"Planner": deque([PLAN]), "Researcher": deque([REPLY]),
              "Coder": deque([REPLY]), "Reviewer": deque([PASS])}
    prompts = []

    def model(messages):
        role = next(name for name in queues if f"你是 {name}。" in messages[0]["content"])
        prompts.append((role, messages))
        item = queues[role].popleft()
        if isinstance(item, Exception):
            raise item
        return json.dumps(item)

    monkeypatch.setattr(orch, "run_tool", lambda *args, **kw: "Workspace is empty")
    set_complete(model)
    yield queues, prompts
    set_complete(None)
    set_agent_root(None)
    store.set_data_root(None)


def send():
    post_message(ROOM, HUMAN, "task", "Analyze CSV missing values")
    orch.handle_turn(ROOM)


def approve(answer="yes"):
    resume_room(ROOM, HUMAN.id, answer)
    orch.handle_turn(ROOM)


def test_success_scopes_memories_to_tasks_and_is_idempotent(runtime):
    send()
    tasks = list_tasks(ROOM)
    assert len(tasks) == 4
    assert all(recent(t.assignee) == [] for t in tasks)
    approve()
    parent = next(t for t in list_tasks(ROOM) if t.parent_id is None)
    assert parent.status == "done"
    for task in list_tasks(ROOM):
        lesson = recent(task.assignee)[0]
        assert lesson["task_id"] == task.id
        assert lesson["task"] == task.goal
        assert "Verified mean is correct" in str(lesson["evidence"])
        assert lesson["outcome"] == "Delivery confirmed"
    record_plan(ROOM, parent.id)
    assert len(memory_changes("agent:coder")) == 1


def test_failure_memory_does_not_inherit_an_earlier_tasks_messages(runtime):
    queues, _ = runtime
    queues['Coder'][0] = {'type': 'reply', 'content': 'UNRELATED OLD TASK EVIDENCE'}
    send()
    approve()
    assert 'UNRELATED OLD TASK EVIDENCE' in str(recent('agent:coder')[0]['evidence'])
    queues['Planner'].append(PLAN)
    queues['Researcher'].append(REPLY)
    queues['Coder'].append(REPLY)
    queues['Coder'].append(REPLY)
    queues['Reviewer'].extend([FAIL, FAIL])
    send()
    latest = recent('agent:coder')[0]
    assert latest['outcome'] == 'Task failed'
    assert 'Missing values were not handled' in str(latest['evidence'])
    assert 'UNRELATED OLD TASK EVIDENCE' not in str(latest['evidence'])


def test_pause_restores_same_stage_and_context_material(runtime):
    queues, prompts = runtime
    queues["Researcher"] = deque([{"type": "pause", "question": "Which CSV?"},
                                  {"type": "context", "ref": "progress"}, REPLY])
    send()
    ids = [t.id for t in list_tasks(ROOM)]
    assert next(t for t in list_tasks(ROOM) if t.assignee == "agent:researcher").status == "blocked"
    assert recent("agent:researcher") == []
    approve("input.csv")
    assert [t.id for t in list_tasks(ROOM)] == ids
    assert get_room(ROOM).pause.question == "Deliver this result?"
    research_prompts = [p for role, p in prompts if role == "Researcher"]
    assert "input.csv" in str(research_prompts[-1])
    assert "Historical reference data (progress)" in str(research_prompts[-1])
    approve()
    assert len(recent("agent:researcher")) == 1


def test_failed_review_is_recorded_before_delivery_without_duplicates(runtime):
    queues, _ = runtime
    queues["Reviewer"] = deque([FAIL, FAIL])
    queues["Coder"].append(REPLY)
    send()
    parent = next(t for t in list_tasks(ROOM) if t.parent_id is None)
    assert parent.status == "failed"
    assert recent("agent:coder")[0]["outcome"] == "Task failed"
    assert "Missing values" in str(recent("agent:coder")[0]["evidence"])
    approve()
    assert len(memory_changes("agent:coder")) == 1


def test_worker_exception_skips_unstarted_agents(runtime):
    queues, _ = runtime
    queues["Researcher"] = deque([LLMError("Rate limit exhausted")])
    send()
    assert recent("agent:researcher")[0]["outcome"] == "Task failed"
    assert "Rate limit exhausted" in str(recent("agent:researcher")[0]["evidence"])
    assert recent("agent:coder") == []
    assert recent("agent:reviewer") == []


def test_tool_evidence_keeps_output_beyond_chat_preview(runtime, monkeypatch):
    queues, _ = runtime
    queues["Coder"] = deque([{"type": "tool", "name": "run_python", "args": {"code": "print(1)"}}, REPLY])
    output = "X" * 2200 + " IMPORTANT TEST DETAIL"
    monkeypatch.setattr(orch, "run_execution", lambda aid, name, args:
                        ExecutionResult(True, 0, output, "passed"))
    send()
    approve()
    assert output in str(recent("agent:coder")[0]["evidence"])


def test_declined_delivery_is_not_success(runtime):
    send()
    approve("no")
    assert recent("agent:coder")[0]["outcome"] == "Task stopped"


def test_memory_read_state_survives_human_pause(runtime, monkeypatch):
    from src import materials
    from src.memory import save_memory

    item = save_memory("agent:researcher", title="CSV", task="CSV research", outcome="done",
                       next_time="Validate missing values", evidence=["verified"], event_id="seed")
    ref = "memory:" + item["id"]
    queues, prompts = runtime
    queues["Researcher"] = deque([{"type": "context", "ref": ref},
                                  {"type": "pause", "question": "Which file?"},
                                  {"type": "context", "ref": ref}, REPLY])
    original, calls = materials.read_material, []

    def read(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(materials, "read_material", read)
    send()
    state = orch._load_pending(ROOM)["continuation"]
    assert state["material_cache"]["stats"]["body_reads"] == 1
    assert ref in state["material_cache"]["entries"]
    approve("input.csv")
    assert len(calls) == 1
    assert get_room(ROOM).pause.question == "Deliver this result?"
    research = [p for role, p in prompts if role == "Researcher"]
    assert "do not request the same memory again" in str(research[-1])
