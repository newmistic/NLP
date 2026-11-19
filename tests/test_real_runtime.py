"""Integration checks with real storage, context, memory, tools and sandboxes.

Only provider responses are scripted. Assertions inspect actual artifacts and
execution output; these tests do not measure live model reasoning quality.
"""

import json
import os
import subprocess
import sys
import threading
from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from src import context, llm, memory, orchestrator as orch
from src.agents import FOLDERS, load_profile
from src.evaluation import load_reports, summarize_reports
from src.models import AGENTS, Member
from src.sandbox import set_agent_root, workspace
from src.session import api, history, store
from src.tools import run


PLAN = {"type": "plan", "summary": "Create and verify hello.py",
        "research": "Identify expected output", "code": "Create hello.py printing Hello",
        "skill": "code_task"}
REPLY = {"type": "reply", "content": "Implementation and checks complete"}
REVIEW = {"type": "review", "passed": True, "content": "Source and checks match the task"}


class Provider:
    def __init__(self):
        self.actions = defaultdict(deque)
        self.prompts = []
        self.roles = {f"你是 {entry['name']}。\n": entry["id"].removeprefix("agent:") for entry in AGENTS}
        for agent_id in FOLDERS:
            profile = load_profile(agent_id)
            header = f"你是 {profile.name}。\n"
            if not profile.name:
                header += f"{profile.body.splitlines()[0]}\n"
            self.roles[header] = agent_id.removeprefix("agent:")

    def queue(self, role, *actions):
        self.actions[role].extend(actions)

    def __call__(self, messages):
        system_prompt = messages[0]["content"]
        role = next(role for header, role in self.roles.items() if system_prompt.startswith(header))
        self.prompts.append((role, messages))
        assert self.actions[role], f"Unexpected call to {role}"
        action = self.actions[role].popleft()
        if callable(action):
            action = action(messages)
        return action if isinstance(action, str) else json.dumps(action)


@pytest.fixture
def runtime(tmp_path):
    store.set_data_root(tmp_path / "rooms")
    set_agent_root(tmp_path / "agents")
    provider = Provider()
    llm.set_complete(provider)
    human = Member("human:yan", "human", "Review")
    api.ensure_default_rooms(human)
    orch.set_live(False)
    yield provider, human, tmp_path
    for job in list(orch._jobs.values()):
        job.join(timeout=5)
        assert not job.is_alive()
    orch._jobs.clear()
    orch._stops.clear()
    llm.set_complete(None)
    set_agent_root(None)
    store.set_data_root(None)


def send(human, text="Create hello.py printing Hello", room="room_group"):
    api.post_message(room, human, "task" if room == "room_group" else "chat", text)
    orch.handle_turn(room)


def answer(human, text="yes", room="room_group"):
    api.resume_room(room, human.id, text)
    orch.handle_turn(room)


def queue_plan(provider, *, plan=PLAN):
    provider.queue("planner", plan)
    provider.queue("researcher", {"type": "reply", "content": "Expected stdout is Hello"})


def test_new_two_agent_room_can_deliver_a_non_midtest_workflow(runtime):
    provider, human, root = runtime
    members = [human, *(Member.from_dict(entry) for entry in AGENTS
                        if entry["id"] in {"agent:researcher", "agent:reviewer"})]
    room = api.create_room("group", "Equipment handover", members, "plan:equipment").id
    checklist = "# Equipment handover\n- Record the equipment ID and calibration date.\n"
    provider.queue("researcher", {"type": "plan", "summary": "Create and verify the handover checklist",
                                  "skill": "research_summary", "stages": [
        {"id": "check", "assignee": "agent:reviewer", "kind": "review", "depends_on": ["draft"],
         "goal": "Check the equipment and calibration fields"},
        {"id": "draft", "assignee": "agent:researcher", "kind": "work", "depends_on": [],
         "goal": "Write the checklist"},
    ]}, {"type": "tool", "name": "write_file", "args": {"path": "checklist.md", "content": checklist}}, REPLY)

    def confirm_received_file(messages):
        received, = (workspace("agent:reviewer") / "handoff").rglob("checklist.md")
        assert received.read_text(encoding="utf-8") == checklist
        assert received.relative_to(workspace("agent:reviewer")).as_posix() in messages[-1]["content"]
        return REVIEW

    provider.queue("reviewer", confirm_received_file)
    api.post_message(room, human, "task", "Make a short equipment handover checklist and verify the fields.")
    orch.handle_turn(room)
    assert api.get_room(room).pause.pending_action["action"] == "deliver"
    answer(human, room=room)
    report, = load_reports(root / "evaluations")
    assert report["skill_id"] == "research_summary"
    assert report["overall_success"] is True
    assert report["task_counts"]["done"] == 2


def test_legacy_plan_with_slide_skill_cannot_deliver_plain_html(runtime):
    provider, human, root = runtime
    queue_plan(provider, plan={**PLAN, "skill": "html_slides", "code": "Create the requested slides"})
    provider.queue("coder", {"type": "tool", "name": "write_file",
                             "args": {"path": "slides.html", "content": "<p>Equipment checklist</p>"}}, REPLY)
    provider.queue("reviewer", REVIEW)
    send(human, "Present the equipment checklist as HTML slides")
    report, = load_reports(root / "evaluations")
    assert report["skill_id"] == "html_slides"
    assert report["overall_success"] is False
    assert "standalone structure check" in report["error"]
    assert api.get_room("room_group").pause is None


def test_real_file_python_pytest_commit_and_memory(runtime):
    provider, human, root = runtime
    queue_plan(provider)
    provider.queue("coder",
                   {"type": "tool", "name": "write_file", "args": {"path": "hello.py", "content": "print('Hello')\n"}},
                   {"type": "tool", "name": "write_file", "args": {"path": "test_hello.py", "content": "import subprocess, sys\ndef test_hello():\n    assert subprocess.check_output([sys.executable, 'hello.py'], text=True).strip() == 'Hello'\n"}},
                   {"type": "tool", "name": "run_tests", "args": {}},
                   {"type": "tool", "name": "run_python", "args": {"path": "hello.py"}},
                   {"type": "tool", "name": "git_commit", "args": {"message": "Add verified hello"}}, REPLY)
    provider.queue("reviewer", REVIEW)
    send(human)
    path = workspace("agent:coder")
    assert (path / "hello.py").read_text() == "print('Hello')\n"
    assert subprocess.check_output(["git", "rev-parse", "--verify", "HEAD"], cwd=path, text=True).strip()
    transcript = [m.content for m in api.list_messages("room_group") if m.kind == "tool_result"]
    assert any("1 passed" in text for text in transcript)
    assert any("run_python: Hello" in text for text in transcript)
    assert api.get_room("room_group").pause.pending_action["action"] == "deliver"
    reviewer_prompt = next(messages[-1]["content"] for role, messages in provider.prompts if role == "reviewer")
    assert "print('Hello')" in reviewer_prompt
    assert not memory.recent("agent:coder")
    answer(human)
    assert api.get_room("room_group").status == "done"
    assert len(api.list_tasks("room_group", "done")) == 4
    lesson, = memory.recent("agent:coder")
    coder = next(task for task in api.list_tasks("room_group") if task.assignee == "agent:coder")
    assert lesson["outcome"] == "Delivery confirmed"
    assert lesson["task_id"] == coder.id
    assert "1 passed" in str(lesson["evidence"])
    reference = memory.search_memories("agent:coder", "Hello")[0]["ref"]
    assert reference in context.build("agent:coder", "room_group", "Check Hello again")[1]["content"]
    assert "Delivery confirmed" in context.read_material("agent:coder", "room_group", reference)
    report = load_reports(root / "evaluations")[0]
    assert report["overall_success"] is True
    assert summarize_reports([report])["subtask_count"] == 3


def test_invalid_planner_reply_is_not_silently_replaced_with_a_plan(runtime):
    provider, human, root = runtime
    provider.queue("planner", {"type": "reply", "content": "I have no plan yet"})
    send(human)
    assert api.list_tasks("room_group") == []
    assert load_reports(root / "evaluations")[0]["overall_success"] is False


def test_opening_archived_conversation_cannot_reuse_deleted_tasks(runtime):
    provider, human, root = runtime
    queue_plan(provider)
    provider.queue("coder", {"type": "pause", "question": "Which greeting?"})
    send(human)
    history.start_new_chat("room_group")
    saved = history.list_history("room_group")[0]
    assert history.open_history("room_group", saved["id"])
    queue_plan(provider)
    provider.queue("coder", {"type": "tool", "name": "write_file", "args": {"path": "hello.py", "content": "print('Hello')\n"}}, REPLY)
    provider.queue("reviewer", REVIEW)
    send(human, "Restart this archived task")
    assert api.get_room("room_group").pause is not None
    assert len(api.list_tasks("room_group")) == 4
    assert len(load_reports(root / "evaluations")) == 2


@pytest.mark.parametrize("stop_before_plan", [False, True])
def test_reopening_old_planner_transcript_does_not_restore_its_request(runtime, stop_before_plan):
    provider, human, root = runtime

    def stopped(messages):
        orch.request_stop("room_group")
        return PLAN

    provider.queue("planner", stopped if stop_before_plan else {"type": "pause", "question": "Which greeting?"})
    send(human, "An old request")
    assert api.list_tasks("room_group") == []
    history.start_new_chat("room_group")
    archived, = history.list_history("room_group")
    assert history.open_history("room_group", archived["id"])
    send(human, "continue")
    assert [role for role, _ in provider.prompts] == ["planner"]
    assert api.list_tasks("room_group") == []
    assert len(load_reports(root / "evaluations")) == 1

    queue_plan(provider, plan={**PLAN, "skill": "general"})
    provider.queue("coder", REPLY)
    provider.queue("reviewer", REVIEW)
    send(human, "Start a new plan")
    assert len(api.list_tasks("room_group")) == 4
    answer(human)
    reports = load_reports(root / "evaluations")
    assert sorted(report["status"] for report in reports) == ["done", "interrupted"]


def test_interrupted_agent_keeps_tool_results_without_appending_twice(runtime):
    provider, human, root = runtime
    queue_plan(provider, plan={"type": "plan", "summary": "Append X once to notes.md",
                              "research": "Identify the required text", "code": "Append X once to notes.md",
                              "skill": "research_summary"})

    def interrupted(messages):
        orch.request_stop("room_group")
        return REPLY

    def resumed(messages):
        if "Result from append_file:" in messages[-1]["content"]:
            return REPLY
        return {"type": "tool", "name": "append_file", "args": {"path": "notes.md", "content": "X"}}

    provider.queue("coder", {"type": "tool", "name": "append_file", "args": {"path": "notes.md", "content": "X"}},
                   interrupted, resumed, REPLY)
    provider.queue("reviewer", REVIEW)
    send(human)
    assert (workspace("agent:coder") / "notes.md").read_text() == "X"
    send(human, "Continue")
    assert (workspace("agent:coder") / "notes.md").read_text() == "X"
    assert api.get_room("room_group").pause.pending_action["action"] == "deliver"
    assert len(load_reports(root / "evaluations")) == 1

def test_reviewer_receives_real_execution_evidence(runtime):
    provider, human, root = runtime
    queue_plan(provider)
    provider.queue("coder", {"type": "tool", "name": "write_file", "args": {"path": "hello.py", "content": "print('Hello')\n"}},
                   {"type": "tool", "name": "run_python", "args": {"code": "print('evidence-123')"}}, REPLY)
    provider.queue("reviewer", REVIEW)
    send(human)
    prompt = next(messages[-1]["content"] for role, messages in provider.prompts if role == "reviewer")
    assert "evidence-123" in prompt

@pytest.mark.parametrize("skill", ["code_task", "research_summary"])
def test_claimed_deliverable_without_a_file_cannot_complete(runtime, skill):
    provider, human, root = runtime
    queue_plan(provider, plan={**PLAN, "skill": skill})
    provider.queue("coder", REPLY)
    provider.queue("reviewer", REVIEW)
    send(human)
    parent = next(task for task in api.list_tasks("room_group") if task.parent_id is None)
    assert parent.status == "failed"
    assert not any(role == "reviewer" for role, _ in provider.prompts)
    assert load_reports(root / "evaluations")[0]["overall_success"] is False
    lesson, = memory.recent("agent:coder")
    assert lesson["outcome"] == "Task failed"
    assert "deliverable" in str(lesson["evidence"]).lower()


def test_review_revision_edits_real_files_and_reuses_the_same_tasks(runtime):
    provider, human, root = runtime
    queue_plan(provider)
    provider.queue("coder",
                   {"type": "tool", "name": "write_file", "args": {"path": "hello.py", "content": "print('Wrong')\n"}},
                   {"type": "tool", "name": "run_python", "args": {"path": "hello.py"}},
                   REPLY,
                   {"type": "tool", "name": "edit_file", "args": {"path": "hello.py", "old": "print('Wrong')", "new": "print('Hello')"}},
                   {"type": "tool", "name": "run_python", "args": {"path": "hello.py"}}, REPLY)
    provider.queue("reviewer", {"type": "review", "passed": False, "content": "Output must be Hello, not Wrong"}, REVIEW)
    send(human)
    assert api.get_room("room_group").pause.pending_action["action"] == "deliver"
    tasks = api.list_tasks("room_group")
    assert len(tasks) == 4
    assert subprocess.check_output([sys.executable, "hello.py"], cwd=workspace("agent:coder"), text=True) == "Hello\n"
    answer(human)
    report = load_reports(root / "evaluations")[0]
    checks = [event for event in report["tool_results"] if event["name"] == "run_python"]
    assert [event["output"] for event in checks] == ["Wrong", "Hello"]
    assert all(event["ok"] is True and event["exit_code"] == 0 for event in checks)
    assert len({event["task_id"] for event in checks}) == 1
    assert {task.id for task in tasks} == {task.id for task in api.list_tasks("room_group")}
    assert report["subtasks"][1]["execution_count"] == 2
    assert report["overall_success"] is True


@pytest.mark.parametrize(("decision", "file_remains"), [("yes", False), ("deliver", True)])
def test_private_permission_deletes_a_real_file_only_after_approval(runtime, decision, file_remains):
    provider, human, root = runtime
    run("agent:coder", "write_file", {"path": "draft.md", "content": "draft"})
    provider.queue("coder", {"type": "tool", "name": "delete_file", "args": {"path": "draft.md"}}, REPLY)
    send(human, "Delete draft.md", room="room_private_coder")
    assert (workspace("agent:coder") / "draft.md").exists()
    assert api.get_room("room_private_coder").pause.reason == "permission"
    answer(human, decision, room="room_private_coder")
    assert (workspace("agent:coder") / "draft.md").exists() is file_remains
    assert api.get_room("room_private_coder").pause is None


def test_answer_for_another_pause_cannot_execute_a_pending_action(runtime):
    provider, human, _ = runtime
    room = "room_private_coder"
    target = workspace("agent:coder") / "draft.md"
    target.write_text("Preserve this file", encoding="utf-8")
    provider.queue("coder", {"type": "tool", "name": "delete_file", "args": {"path": "draft.md"}})
    send(human, "Delete draft.md", room=room)
    api.resume_room(room, human.id, "yes")
    messages = api.list_messages(room)
    assert messages[-1].reply_to
    messages[-1] = replace(messages[-1], reply_to=messages[0].id)
    store.save_messages(room, messages)
    orch.start_job(room)
    assert target.read_text(encoding="utf-8") == "Preserve this file"
    assert any("does not match this task's pause" in message.content for message in api.list_messages(room))


def test_stop_during_a_tool_keeps_recorded_effect_and_feedback(runtime, monkeypatch):
    provider, human, root = runtime
    queue_plan(provider, plan={**PLAN, "skill": "research_summary"})
    live_tool = orch.run_tool

    def stop_after_append(agent, name, args, **kwargs):
        result = live_tool(agent, name, args, **kwargs)
        if name == "append_file":
            orch.request_stop("room_group")
        return result

    def check_resumed_prompt(messages):
        assert "Result from append_file:" in messages[-1]["content"]
        return REPLY

    monkeypatch.setattr(orch, "run_tool", stop_after_append)
    provider.queue("coder", {"type": "tool", "name": "append_file",
                            "args": {"path": "notes.md", "content": "X"}}, check_resumed_prompt)
    provider.queue("reviewer", REVIEW)
    send(human)
    task_ids = {task.id for task in api.list_tasks("room_group")}
    assert len(task_ids) == 4
    path = workspace("agent:coder") / "notes.md"
    assert path.read_text(encoding="utf-8") == "X"
    send(human, "继续")
    assert path.read_text(encoding="utf-8") == "X"
    assert {task.id for task in api.list_tasks("room_group")} == task_ids
    answer(human)
    report, = load_reports(root / "evaluations")
    assert sum(event["name"] == "append_file" for event in report["tool_results"]) == 1
    assert report["overall_success"] is True


def test_new_request_after_stop_starts_a_distinct_plan(runtime):
    provider, human, root = runtime
    queue_plan(provider, plan={**PLAN, "skill": "general"})

    def stop_in_coder(messages):
        orch.request_stop("room_group")
        return REPLY

    provider.queue("coder", stop_in_coder)
    send(human)
    first_ids = {task.id for task in api.list_tasks("room_group")}
    assert len(first_ids) == 4

    queue_plan(provider, plan={**PLAN, "skill": "general"})
    provider.queue("coder", REPLY)
    provider.queue("reviewer", REVIEW)
    send(human, "Make a separate deliverable for a new request")
    second_ids = {task.id for task in api.list_tasks("room_group")} - first_ids
    assert len(second_ids) == 4
    answer(human)
    reports = load_reports(root / "evaluations")
    assert len(reports) == 2
    assert sum(report["overall_success"] for report in reports) == 1


def test_background_job_and_stop_work_without_pytest_join_branch(runtime, monkeypatch):
    provider, human, root = runtime
    entered, release = threading.Event(), threading.Event()

    def waiting(messages):
        entered.set()
        assert release.wait(timeout=5)
        return PLAN

    provider.queue("planner", waiting)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    api.post_message("room_group", human, "task", "Create hello.py")
    orch.start_job("room_group")
    try:
        assert entered.wait(timeout=5)
        assert orch.running("room_group")
        orch.request_stop("room_group")
    finally:
        release.set()
        orch._jobs["room_group"].join(timeout=5)
    assert not orch.running("room_group")
    assert api.list_tasks("room_group") == []
    assert any(message.content == "Paused." for message in api.list_messages("room_group"))


def test_archiving_during_a_background_job_cannot_write_into_new_chat(runtime, monkeypatch):
    provider, human, root = runtime
    entered, release = threading.Event(), threading.Event()
    provider.queue("planner", PLAN)

    def waiting(messages):
        entered.set()
        assert release.wait(timeout=5)
        return {"type": "reply", "content": "Old conversation output"}

    provider.queue("researcher", waiting)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    api.post_message("room_group", human, "task", "Old task")
    orch.start_job("room_group")
    try:
        assert entered.wait(timeout=5)
        history.start_new_chat("room_group")
    finally:
        release.set()
        orch._jobs["room_group"].join(timeout=5)
    assert api.list_messages("room_group") == []
    reports = load_reports(root / "evaluations")
    assert len(reports) == 1
    assert reports[0]["overall_success"] is False
    assert reports[0]["status"] == "interrupted"
    assert reports[0]["task_counts"]["total"] == 3


@contextmanager
def provider_endpoint(provider, *, status=200):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), payload))
            if status != 200:
                self.send_response(status)
                self.end_headers()
                self.wfile.write(b'{"error":"local fixture rejected request"}')
                return
            raw = provider(payload["messages"])
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                for position in range(0, len(raw), 9):
                    event = {"choices": [{"delta": {"content": raw[position:position + 9]}}]}
                    self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
                    self.wfile.flush()
                self.wfile.write(b'data: [DONE]\n\n')
            except ConnectionError:
                return  # The client can close the stream when the user presses Stop.

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_real_llm_http_sse_path_with_local_provider_not_set_complete(runtime, monkeypatch):
    provider, human, root = runtime
    queue_plan(provider)
    provider.queue("coder", {"type": "tool", "name": "write_file", "args": {"path": "hello.py", "content": "print('Hello')\n"}},
                   {"type": "tool", "name": "run_python", "args": {"path": "hello.py"}}, REPLY)
    provider.queue("reviewer", REVIEW)
    llm.set_complete(None)
    with provider_endpoint(provider) as (base, requests):
        monkeypatch.setenv("HKGAI_API_KEY", "local-fixture-key")
        monkeypatch.setenv("HKGAI_BASE_URL", base)
        monkeypatch.setenv("HKGAI_MODEL", "local-fixture-model")
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        send(human)
        answer(human)
    assert api.get_room("room_group").status == "done"
    assert (workspace("agent:coder") / "hello.py").read_text() == "print('Hello')\n"
    assert len(requests) == 6
    assert all(path == "/v1/chat/completions" and header == "Bearer local-fixture-key" and payload["stream"] is True
               for path, header, payload in requests)
    assert any("run_python: Hello" in message.content for message in api.list_messages("room_group"))


def test_http_provider_failure_never_counts_as_success(runtime, monkeypatch):
    provider, human, root = runtime
    llm.set_complete(None)
    with provider_endpoint(provider, status=401) as (base, requests):
        monkeypatch.setenv("HKGAI_API_KEY", "local-fixture-key")
        monkeypatch.setenv("HKGAI_BASE_URL", base)
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        send(human)
    report = load_reports(root / "evaluations")[0]
    assert report["overall_success"] is False
    assert report["task_counts"]["done"] == 0
    assert "401" in report["error"]


@pytest.mark.parametrize("output,expected_exit", [("Hello", 0), ("Wrong", 1)])
def test_smoke_cli_checks_output_independently_even_when_agent_tests_pass(runtime, output, expected_exit):
    provider, _, root = runtime
    queue_plan(provider)
    provider.queue("coder", {"type": "tool", "name": "write_file", "args": {"path": "hello.py", "content": f"print({output!r})\n"}},
                   {"type": "tool", "name": "write_file", "args": {"path": "test_hello.py", "content": f"import subprocess, sys\ndef test_output():\n    assert subprocess.check_output([sys.executable, 'hello.py'], text=True) == {output + chr(10)!r}\n"}},
                   {"type": "reply", "content": "Files created"})
    provider.queue("reviewer", REVIEW)
    with provider_endpoint(provider) as (base, requests):
        env = {**os.environ, "HKGAI_API_KEY": "local-fixture-key", "HKGAI_BASE_URL": base,
               "DEEPSEEK_API_KEY": ""}
        command = [sys.executable, "scripts/smoke_live.py", "--root", str(root / "cli")]
        result = subprocess.run(command, input="yes\n", capture_output=True, text=True, env=env, timeout=30)
    assert result.returncode == expected_exit, result.stdout + result.stderr
    path = next((root / "cli").glob("smoke_*/smoke_check.json"))
    check = json.loads(path.read_text())
    assert check["workflow_success"] is True
    assert check["verified_smoke_success"] is (expected_exit == 0)
    assert "1 passed" in check["artifact_checks"]["test_output"]

