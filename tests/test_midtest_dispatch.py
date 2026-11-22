"""Exercise the graph through real Session, tools, and artifact handoffs.

Provider responses are scripted. The booking code is a small executable fixture,
so these checks can verify the workflow without evaluating a live model.
"""

import json
import re
import subprocess
import sys
from textwrap import dedent

import pytest

from src import memory, orchestrator
from src.agents import load_profile
from src.evaluation import load_reports
from src.sandbox import workspace
from src.session import api

from test_real_runtime import runtime
from test_teacher_skills import DECK


BOOKING_SOURCE = dedent('''\
    import json
    from pathlib import Path

    DATA_FILE = Path("bookings.json")

    def records():
        return json.loads(DATA_FILE.read_text()) if DATA_FILE.exists() else []

    def available(room, day, time):
        return not any(row["room"] == room and row["day"] == day and row["time"] == time
                       and not row["cancelled"] for row in records())

    def book(room, day, time, minutes):
        if not available(room, day, time):
            return False
        rows = records()
        rows.append(dict(room=room, day=day, time=time, minutes=minutes, cancelled=False))
        DATA_FILE.write_text(json.dumps(rows))
        return True

    def cancel(index):
        rows = records()
        rows[index]["cancelled"] = True
        DATA_FILE.write_text(json.dumps(rows))
    ''')

BOOKING_CHECK = dedent('''\
    assert available("A", "2026-11-20", "09:00")
    assert book("A", "2026-11-20", "09:00", 30)
    assert not book("A", "2026-11-20", "09:00", 45)
    cancel(0)
    assert available("A", "2026-11-20", "09:00")
    assert book("A", "2026-11-20", "09:00", 60)
    print("Verified availability, duplicate booking rejection, and cancellation")
    ''')

BOOKING_TEST = dedent('''\
    from booking import available, book, cancel


    def test_booking_flow(tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert available("A", "2026-11-20", "09:00")
        assert book("A", "2026-11-20", "09:00", 30)
        assert not book("A", "2026-11-20", "09:00", 45)
        cancel(0)
        assert available("A", "2026-11-20", "09:00")
        assert book("A", "2026-11-20", "09:00", 60)
    ''')

DASHBOARD_SOURCE = dedent('''\
    from booking import records

    def usage(first_day, last_day):
        summary = {}
        for row in records():
            if first_day <= row["day"] <= last_day:
                totals = summary.setdefault(row["room"], {"booked": 0, "minutes": 0, "cancelled": 0})
                if row["cancelled"]:
                    totals["cancelled"] += 1
                else:
                    totals["booked"] += 1
                    totals["minutes"] += row["minutes"]
        return summary
    ''')


SOFTWARE_ROOM = "room_group_software"


def _send(room_id, human, text):
    request = api.post_message(room_id, human, "task", f"/plan {text}")
    orchestrator.handle_turn(room_id)
    return request


def _answer(room_id, human, text):
    api.resume_room(room_id, human.id, text)
    orchestrator.handle_turn(room_id)


def _pause(room_id):
    pause = api.get_room(room_id).pause
    assert pause is not None, [message.content for message in api.list_messages(room_id) if message.kind == "status"]
    return pause


def _stage(key, role, goal, *depends_on, kind="work", revises=None):
    stage = dict(id=key, assignee=f"agent:{role}", goal=goal,
                 kind=kind, depends_on=list(depends_on))
    if revises is not None:
        stage["revises"] = revises
    return stage


def _software_plan(summary, implement, verify, release):
    # List release first to demonstrate that dependencies, not declaration
    # order or a fixed order of roles, determine when each stage may start.
    return {"type": "plan", "summary": summary, "skill": "software_delivery", "stages": [
        _stage("release", "release", release, "qa"),
        _stage("qa", "qa", verify, "implementation", kind="review", revises="implementation"),
        _stage("implementation", "dev", implement),
    ]}


def _reply(content):
    return {"type": "reply", "content": content}


def _review(passed, content):
    return {"type": "review", "passed": passed, "content": content}


def _tool(name, **args):
    return {"type": "tool", "name": name, "args": args}


def _stub_retrieval(monkeypatch):
    live_tool = orchestrator.run_tool

    def retrieve(agent_id, name, args, **kwargs):
        if name == "search":
            return "Dated source: https://example.test/report"
        if name == "fetch_url":
            return "Retrieved report with attributable findings and limitations."
        return live_tool(agent_id, name, args, **kwargs)

    monkeypatch.setattr(orchestrator, "run_tool", retrieve)


def test_software_team_runs_qa_then_releases_and_extends_its_own_records(runtime):
    provider, human, root = runtime
    room_id = SOFTWARE_ROOM
    first_plan = _software_plan("Meeting-room booking system", "Build the booking module",
                                "Run independent booking and cancellation checks", "Publish booking version 1")
    provider.queue("lead", first_plan)
    provider.queue(
        "dev", _tool("write_file", path="booking.py", content=BOOKING_SOURCE),
        _tool("write_file", path="test_booking.py", content=BOOKING_TEST),
        _tool("run_python", code="from booking import *\n" + BOOKING_CHECK),
        _reply("Booking module is booking.py. Its data is persisted in bookings.json."),
    )

    def check_booking(messages):
        review_workspace = workspace("agent:qa")
        staged_file, = (review_workspace / "handoff").rglob("test_booking.py")
        local_path = staged_file.relative_to(review_workspace).as_posix()
        assert staged_file.read_text(encoding="utf-8") == BOOKING_TEST
        assert local_path in messages[-1]["content"]
        return _tool("run_tests", path=local_path)

    def approve_booking(messages):
        assert "Result from run_tests:" in messages[-1]["content"]
        assert "1 passed" in messages[-1]["content"]
        return _review(True, "QA independently checked booking and cancellation")

    old_file = workspace("agent:release") / "handoff" / "old" / "previous-booking.py"
    old_file.parent.mkdir(parents=True)
    old_file.write_text("# Earlier delivery\n", encoding="utf-8")

    def release_booking(messages):
        release_root = workspace("agent:release")
        release_test, = (release_root / "handoff").rglob("test_booking.py")
        qa_test, = (workspace("agent:qa") / "handoff").rglob("test_booking.py")
        assert release_test.read_bytes() == qa_test.read_bytes()
        assert (release_test.parent / "booking.py").read_bytes() == (qa_test.parent / "booking.py").read_bytes()
        prompt = messages[-1]["content"]
        assert "QA independently checked booking and cancellation" in prompt
        assert release_test.relative_to(release_root).as_posix() in prompt
        assert (release_test.parent / "bookings.json").is_file()
        assert "previous-booking.py" not in prompt
        return _tool("write_file", path="release-notes.md",
                     content="Version 1: run booking.py and retain bookings.json. QA checked cancellation.\n")

    provider.queue("qa", check_booking, approve_booking)
    provider.queue("release", _tool("list_files"), _tool("list_files"), _tool("list_files"), release_booking,
                   _reply("Version 1 delivered. Run booking.py and preserve bookings.json for subsequent work."))
    first_request = _send(room_id, human, "Build a meeting-room system with availability, booking, and cancellation.")
    assert _pause(room_id).pending_action["action"] == "deliver"
    _answer(room_id, human, "yes")
    assert api.get_room(room_id).status == "done"
    first_tasks = {task.id for task in api.list_tasks(room_id)}
    assert len(first_tasks) == 4
    roles = [role for role, _ in provider.prompts]
    assert list(dict.fromkeys(roles)) == ["lead", "dev", "qa", "release"]
    coder_workspace = workspace("agent:dev")
    previous_records = (coder_workspace / "bookings.json").read_bytes()
    qa_records = list((workspace("agent:qa") / "handoff").rglob("bookings.json"))
    assert any(path.read_bytes() == previous_records for path in qa_records)
    assert "QA checked cancellation" in (workspace("agent:release") / "release-notes.md").read_text()
    release_manager = api.get_room(room_id).member_by_id("agent:release")
    for index in range(15):
        api.post_message(room_id, release_manager, "chat", f"Separating the two work turns. Note {index}.")

    second_plan = _software_plan("Room usage dashboard", "Extend the same project using existing booking records",
                                 "Check date-range usage and cancellation counts", "Publish dashboard version 2")
    second_plan["stages"][0]["reuse_delivery"] = True

    def plan_dashboard(messages):
        prompt = messages[-1]["content"]
        assert "booking.py" in prompt and "bookings.json" in prompt
        return second_plan

    def check_prior_records(messages):
        assert "Result from read_file:" in messages[-1]["content"]
        assert '"cancelled": true' in messages[-1]["content"]
        return _tool("write_file", path="dashboard.py", content=DASHBOARD_SOURCE)

    provider.queue("lead", plan_dashboard)
    provider.queue("dev", _tool("read_file", path="bookings.json"), check_prior_records,
                   _reply("dashboard.py aggregates the original booking records."))
    provider.queue("qa", _review(True, "Reviewed dashboard range and counts"))

    def publish_dashboard(messages):
        prompt = messages[-1]["content"]
        assert "Explicit carryover from approved delivery" in prompt
        copied = re.search(r"bookings\.json — Consumer workspace path: (handoff/[^\n]+)", prompt)
        assert copied is not None
        assert (workspace("agent:release") / copied[1]).read_bytes() == previous_records
        return _reply("Version 2 delivered with the dashboard and existing records.")

    provider.queue("release", publish_dashboard)
    second_request = _send(room_id, human, "Add a date-range room usage dashboard using the system's booking records.")
    _answer(room_id, human, "yes")
    assert api.get_room(room_id).status == "done"

    # Independently load what was actually written; scripted QA and delivery
    # responses cannot make these assertions pass on an incorrect fixture.
    output = subprocess.check_output(
        [sys.executable, "-c", "import json, dashboard; print(json.dumps(dashboard.usage('2026-11-20', '2026-11-20')))"],
        cwd=coder_workspace, text=True,
    )
    assert json.loads(output) == {"A": {"booked": 1, "minutes": 60, "cancelled": 1}}
    assert (coder_workspace / "bookings.json").read_bytes() == previous_records
    assert len(api.list_tasks(room_id, "done")) == 8
    assert first_tasks <= {task.id for task in api.list_tasks(room_id, "done")}

    reports = {report["request_id"]: report for report in load_reports(root / "evaluations")}
    assert reports.keys() == {first_request.id, second_request.id}
    assert all(report["room_id"] == room_id and report["overall_success"] for report in reports.values())
    first_tools = reports[first_request.id]["tool_results"]
    assert any(event["agent_id"] == "agent:qa" and event["name"] == "run_tests"
               and event["ok"] is True and event["exit_code"] == 0
               and "1 passed" in event["output"] for event in first_tools)
    assert any("QA independently checked" in str(lesson["evidence"])
               for lesson in memory.recent("agent:qa"))


def test_graph_resumes_review_and_retries_only_its_revision_branch(runtime):
    provider, human, root = runtime
    room_id = SOFTWARE_ROOM
    plan = {"type": "plan", "summary": "Check a selected greeting", "stages": [
        _stage("notes", "release", "Record unrelated release notes"),
        _stage("build", "dev", "Print the chosen greeting"),
        _stage("qa", "qa", "Check exact stdout", "build", kind="review", revises="build"),
        _stage("publish", "lead", "Summarize the result and prior notes", "qa", "notes"),
    ]}
    provider.queue("lead", plan, _reply("Ready for delivery"))
    provider.queue("release", _reply("Unrelated release notes"))

    def revise_first_attempt(messages):
        assert "The greeting must be Hello, and the first version prints Wrong" in messages[-1]["content"]
        return _tool("edit_file", path="hello.py", old="Wrong", new="Hello")

    provider.queue("dev", _tool("write_file", path="hello.py", content="print('Wrong')\n"), _reply("First version"),
                   revise_first_attempt, _reply("Corrected version"))

    def reject_first_attempt(messages):
        assert "My answer is Hello" in messages[-1]["content"]
        return _review(False, "The greeting must be Hello, and the first version prints Wrong")

    provider.queue("qa", {"type": "pause", "question": "What exact greeting should we check?"},
                   reject_first_attempt, _review(True, "Corrected greeting matches"))
    _send(room_id, human, "Implement and verify the greeting.")
    assert _pause(room_id).asked_by == "agent:qa"
    initial_tasks = {task.goal: task.id for task in api.list_tasks(room_id)}
    assert len(initial_tasks) == 5
    _answer(room_id, human, "My answer is Hello")
    assert _pause(room_id).pending_action["action"] == "deliver"
    _answer(room_id, human, "yes")
    assert {task.goal: task.id for task in api.list_tasks(room_id, "done")} == initial_tasks
    assert (workspace("agent:dev") / "hello.py").read_text(encoding="utf-8") == "print('Hello')\n"
    report, = load_reports(root / "evaluations")
    assert report["overall_success"] is True
    stages = report["stage_metrics"]
    assert stages[initial_tasks["Record unrelated release notes"]]["execution_count"] == 1
    assert stages[initial_tasks["Print the chosen greeting"]]["execution_count"] == 2
    assert stages[initial_tasks["Summarize the result and prior notes"]]["execution_count"] == 1


def test_software_roles_cannot_use_tools_outside_their_grants(runtime):
    provider, human, root = runtime
    assert "write_file" in load_profile("agent:dev").tools
    assert "run_tests" not in load_profile("agent:dev").tools
    provider.queue("lead", _software_plan("Compile the requested system", "Build it", "Verify it", "Publish it"))
    provider.queue("dev", _tool("run_tests", path="main.py"),
                   _reply("The system is finished."), _reply("I did not write a file."))
    provider.queue("qa", _review(True, "The model claims it passes"))
    provider.queue("release", _reply("The model claims it shipped"))
    _send(SOFTWARE_ROOM, human, "Build a booking system and deliver runnable software.")

    parent, = [task for task in api.list_tasks(SOFTWARE_ROOM) if task.parent_id is None]
    assert parent.status == "failed"
    assert api.get_room(SOFTWARE_ROOM).pause is None
    assert not (workspace("agent:dev") / "main.py").exists()
    report, = load_reports(root / "evaluations")
    assert report["tool_results"] == []
    assert report["overall_success"] is False


def test_ordinary_scenario_discussion_pauses_and_resumes_remaining_roster(runtime):
    provider, human, root = runtime
    provider.queue("lead", _reply("I can discuss this"))
    provider.queue("dev", {"type": "pause", "question": "Which team uses the room?"}, _reply("I heard the answer"))
    provider.queue("qa", _reply("Here is my perspective"))
    provider.queue("release", _reply("Here is mine"))
    api.post_message(SOFTWARE_ROOM, human, "task", "Discuss the booking problem together")
    orchestrator.handle_turn(SOFTWARE_ROOM)
    assert _pause(SOFTWARE_ROOM).asked_by == "agent:dev"
    _answer(SOFTWARE_ROOM, human, "The software team")

    assert [role for role, _ in provider.prompts] == ["lead", "dev", "dev", "qa", "release"]
    assert api.get_room(SOFTWARE_ROOM).pause is None
    assert api.list_tasks(SOFTWARE_ROOM) == []
    assert not (root / "evaluations").exists()


def test_newsroom_retrieves_sources_and_editor_writes_markdown(runtime, monkeypatch):
    provider, human, root = runtime
    _stub_retrieval(monkeypatch)
    room_id = "room_group_newsroom"
    provider.queue("chief_editor", {"type": "plan", "summary": "Report with checked sources",
                                    "skill": "newsroom_reporting", "stages": [
        _stage("reporting", "reporter", "Gather a traceable source"),
        _stage("checking", "fact_checker", "Check the source", "reporting", kind="review"),
        _stage("draft", "editor", "Write the checked article", "checking"),
    ]})
    provider.queue("reporter", _tool("search", query="AI writing detection"),
                   _tool("fetch_url", url="https://example.test/report"),
                   _reply("Source gathered with its date and scope."))
    provider.queue("fact_checker", _tool("fetch_url", url="https://example.test/report"),
                   _review(True, "The claim is supported within the stated scope."))
    provider.queue("editor", _tool("write_file", path="article.md",
                                   content="# Report\n\nSource: https://example.test/report\n"),
                   _reply("article.md is ready."))
    _send(room_id, human, "Write a short sourced report about AI writing detection.")
    _answer(room_id, human, "yes")
    assert (workspace("agent:editor") / "article.md").is_file()
    report = load_reports(root / "evaluations")[0]
    assert report["overall_success"] is True
    assert {event["name"] for event in report["tool_results"]} == {"search", "fetch_url", "write_file"}


def test_fund_research_and_marketing_write_markdown(runtime, monkeypatch):
    provider, human, root = runtime
    _stub_retrieval(monkeypatch)
    room_id = "room_group_fund"
    provider.queue("fund_manager", {"type": "plan", "summary": "Prepare an investment brief",
                                    "skill": "fund_proposal", "stages": [
        _stage("research", "research", "Gather market evidence"),
        _stage("risk", "risk", "Review evidence limitations", "research", kind="review"),
        _stage("brief", "marketing", "Write an accessible investment brief", "risk"),
    ]})
    provider.queue("research", _tool("search", query="semiconductor market outlook"),
                   _tool("fetch_url", url="https://example.test/report"),
                   _reply("Market evidence and assumptions are recorded."))
    provider.queue("risk", _review(True, "Risks and evidence limits are explicit."))
    provider.queue("marketing", _tool("write_file", path="brief.md",
                                      content="# Investment brief\n\nEvidence, assumptions, and risks.\n"),
                   _reply("brief.md is ready."))
    _send(room_id, human, "Prepare a short semiconductor investment brief.")
    _answer(room_id, human, "yes")
    assert (workspace("agent:marketing") / "brief.md").is_file()
    report = load_reports(root / "evaluations")[0]
    assert report["overall_success"] is True
    assert {event["name"] for event in report["tool_results"]} == {"search", "fetch_url", "write_file"}


@pytest.mark.parametrize("valid", [True, False])
def test_fund_html_gate_validates_the_actual_stage_artifact(runtime, valid):
    provider, human, root = runtime
    room_id = "room_group_fund"
    provider.queue("fund_manager", {"type": "plan", "summary": "Prepare the investment team deck",
                                    "skill": "html_slides", "stages": [
        _stage("deck", "marketing", "Write the standalone presentation"),
        _stage("verify", "risk", "Review the presentation", "deck", kind="review"),
    ]})
    content = DECK if valid else "<html><body>A plain report with no slides</body></html>"
    provider.queue("marketing", _tool("write_file", path="deck.html", content=content), _reply("Deck created"))
    provider.queue("risk", _review(True, "The model says the deck is complete"))
    _send(room_id, human, "Present semiconductor risks as HTML slides that advance slide by slide.")

    if valid:
        assert _pause(room_id).pending_action["action"] == "deliver"
        _answer(room_id, human, "yes")
    else:
        assert api.get_room(room_id).pause is None
    report, = load_reports(root / "evaluations")
    assert report["skill_id"] == "html_slides"
    assert report["overall_success"] is valid
    assert (workspace("agent:marketing") / "deck.html").read_text(encoding="utf-8") == content
    if not valid:
        assert "standalone structure check" in report["error"]


@pytest.mark.parametrize("decision", ["yes", "no"])
def test_graph_review_tool_honors_its_human_permission(runtime, decision):
    provider, human, root = runtime
    room_id = "room_group"
    draft = workspace("agent:coder") / "scratch.txt"
    draft.write_text("Only remove this with permission", encoding="utf-8")
    provider.queue("planner", {"type": "plan", "summary": "Check and clear a scratch file", "stages": [
        _stage("identify", "researcher", "Identify which file needs attention"),
        _stage("verify", "coder", "Check scratch file cleanup", "identify", kind="review"),
    ]})
    provider.queue("researcher", _reply("The cleanup target is scratch.txt"))

    def finish_review(messages):
        expected = "Result from approved delete_file:" if decision == "yes" else "The human denied delete_file."
        assert expected in messages[-1]["content"]
        return _review(True, "Cleanup followed the human's decision")

    provider.queue("coder", _tool("delete_file", path="scratch.txt"), finish_review)
    _send(room_id, human, "Check the scratch file and ask permission before removing it.")
    permission = _pause(room_id)
    assert permission.asked_by == "agent:coder"
    assert permission.pending_action["tool"] == "delete_file"
    assert draft.is_file()
    _answer(room_id, human, decision)
    assert draft.exists() is (decision == "no")
    assert _pause(room_id).pending_action["action"] == "deliver"
    _answer(room_id, human, "yes")
    report, = load_reports(root / "evaluations")
    assert report["overall_success"] is True
    recorded = [event for event in report["tool_results"] if event["name"] == "delete_file"]
    assert [event["task_id"] for event in recorded] == ([permission.task_id] if decision == "yes" else [])
