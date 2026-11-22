"""Regression checks for first-request planning and artifact gates."""

import pytest

from src import orchestrator
from src.evaluation import load_reports
from src.sandbox import workspace
from src.session import api
from src.task_dispatcher import DispatchError, TaskDispatcher, normalize_model_plan
from test_real_runtime import REVIEW, REPLY, answer, runtime, send


ROOM = "room_group_software"
SOURCE = "print('Garden report')\n"


def plan(*, producer="dev", inspect=False):
    stages = []
    if inspect:
        stages.append({"id": "inspect", "assignee": f"agent:{producer}", "goal": "Inspect the inputs",
                       "kind": "work", "depends_on": []})
    stages.extend([
        {"id": "build", "assignee": f"agent:{producer}", "goal": "Implement the garden reporting application",
         "kind": "work", "depends_on": ["inspect"] if inspect else []},
        {"id": "verify", "assignee": "agent:qa", "goal": "Check the resulting report",
         "kind": "review", "depends_on": ["build"]},
    ])
    return {"type": "plan", "skill": "software_delivery", "summary": "Generate the garden report", "stages": stages}


def write(path, content):
    return {"type": "tool", "name": "write_file", "args": {"path": path, "content": content}}


@pytest.mark.parametrize("null_root", [False, True])
def test_normalizes_unambiguous_model_dependencies_on_first_response(runtime, null_root):
    provider, human, _ = runtime
    requested = plan(inspect=True)
    root, build, verify = requested["stages"]
    if null_root:
        root["depends_on"] = None
    else:
        del root["depends_on"]
    del build["depends_on"]
    build["dependsOn"] = "inspect"
    del build["kind"]
    build["produces_artifact"] = True
    del verify["kind"]
    if null_root:
        verify["revises"] = "build"
    verify["depends_on"] = ["build", "build"]
    requested["stages"].append({"id": "release", "assignee": "agent:release", "goal": "Write usage notes",
                                "depends_on": ["verify"], "produces_artifact": False})
    provider.queue("lead", requested)
    provider.queue("dev", REPLY, write("garden.py", SOURCE), REPLY)
    provider.queue("qa", REVIEW)
    provider.queue("release", REPLY)
    send(human, "/plan Build a garden reporting application", room=ROOM)
    assert api.get_room(ROOM).pause.question == "Deliver this result?"
    answer(human, room=ROOM)
    assert len(api.list_tasks(ROOM, "done")) == 5
    assert [role for role, _ in provider.prompts].count("lead") == 1


def test_model_normalization_keeps_unknown_edges_and_rejects_conflicting_aliases():
    requested = plan(inspect=True)
    verify = requested["stages"][-1]
    verify["depends_on"] = ["missing", "missing"]
    assert normalize_model_plan(requested)["stages"][-1]["depends_on"] == ["missing", "missing"]
    verify["depends_on"] = ["build"]
    verify["dependencies"] = ["inspect"]
    with pytest.raises(DispatchError, match="conflicting dependency fields"):
        normalize_model_plan(requested)


def test_only_reviewed_primary_artifacts_are_counted_when_release_also_writes(runtime):
    provider, human, root = runtime
    requested = plan()
    requested["stages"][0]["produces_artifact"] = True
    requested["stages"].append({"id": "release", "assignee": "agent:release", "goal": "Package the release",
                                "kind": "work", "produces_artifact": True, "depends_on": ["verify"]})
    provider.queue("lead", requested)
    provider.queue("dev", write("garden.py", SOURCE), REPLY)
    provider.queue("qa", REVIEW)
    provider.queue("release", write("README.md", "Run garden.py"),
                   write("version.py", "VERSION = '1'\n"), REPLY)
    send(human, "/plan Build and release a garden reporting application", room=ROOM)
    assert api.get_room(ROOM).pause.question == "Deliver this result?"
    state = orchestrator._load_group(ROOM)
    group = TaskDispatcher.load(ROOM, state["parent_id"]).snapshot()
    by_stage = {stage.id: task.id for task, stage in zip(group.children, group.stages)}
    assert state["eligible_artifact_stages"] == {by_stage["build"]: ["garden.py"]}
    assert {entry["path"] for entry in state["stage_artifacts"][by_stage["release"]]} == {"README.md", "version.py"}
    answer(human, room=ROOM)
    report, = load_reports(root / "evaluations")
    assert report["overall_success"] is True


def test_independent_unreviewed_declared_artifact_still_cannot_be_dispatched(runtime):
    requested = plan()
    requested["stages"][0]["produces_artifact"] = True
    requested["stages"].append({"id": "other", "assignee": "agent:release", "goal": "Build an additional application",
                                "kind": "work", "produces_artifact": True, "depends_on": []})
    with pytest.raises(DispatchError, match="among a review's prerequisites"):
        TaskDispatcher(ROOM).create(requested, artifact_producers=frozenset({"agent:dev", "agent:release"}))
    assert api.list_tasks(ROOM) == []


def test_repairs_undispatchable_plan_and_empty_producer_without_touching_text_stage(runtime):
    provider, human, root = runtime
    invalid = plan(inspect=True)
    del invalid["stages"][1]["depends_on"]

    def corrected_plan(messages):
        assert api.list_tasks(ROOM) == []
        assert "needs a depends_on list" in messages[-1]["content"]
        return plan(inspect=True)

    def produce_after_feedback(messages):
        assert "requires a new or changed non-empty UTF-8 deliverable" in messages[-1]["content"]
        assert all(role != "qa" for role, _ in provider.prompts)
        return write("garden.py", SOURCE)

    provider.queue("lead", invalid, corrected_plan)
    provider.queue("dev", {"type": "reply", "content": "Inspection complete."},
                   {"type": "reply", "content": "I will implement it next."}, produce_after_feedback, REPLY)
    provider.queue("qa", REVIEW)
    send(human, "/plan Build a garden reporting application", room=ROOM)
    assert (workspace("agent:dev") / "garden.py").read_text() == SOURCE
    assert api.get_room(ROOM).pause is not None
    answer(human, room=ROOM)
    assert len(api.list_tasks(ROOM, "done")) == 4
    report, = load_reports(root / "evaluations")
    assert report["overall_success"] is True


def test_copied_previous_source_does_not_complete_a_followup_implementation(runtime):
    provider, human, _ = runtime
    provider.queue("lead", plan(), plan())
    provider.queue("dev", write("garden.py", SOURCE), REPLY)
    provider.queue("qa", REVIEW)
    send(human, "/plan Build the garden application", room=ROOM)
    answer(human, room=ROOM)

    def implement_after_copy(messages):
        assert "copies of approved inputs" in messages[-1]["content"]
        assert [role for role, _ in provider.prompts].count("qa") == 1
        return write("dashboard.py", "print('Weekly garden dashboard')\n")

    provider.queue("dev", write("release/garden.py", SOURCE), REPLY, implement_after_copy, REPLY)
    provider.queue("qa", REVIEW)
    send(human, "/plan Extend the garden application with a dashboard", room=ROOM)
    assert api.get_room(ROOM).pause.question == "Deliver this result?"
    state = orchestrator._load_group(ROOM)
    assert list(state["eligible_artifact_stages"].values()) == [["dashboard.py"]]
    assert (workspace("agent:dev") / "release/garden.py").read_text(encoding="utf-8") == SOURCE


def test_missing_delivery_files_are_written_before_qa_and_old_tests_are_rejected(runtime):
    provider, human, _ = runtime
    requested = plan()
    requested["stages"][0]["goal"] += " and deliver garden/tests/test_garden.py and garden/README.md"
    requested["stages"][-1]["goal"] = "Run pytest on the handed-off tests directory"
    provider.queue("lead", requested)
    old_test = workspace("agent:qa") / "handoff" / "older" / "test_garden.py"
    old_test.parent.mkdir(parents=True)
    old_test.write_text("def test_old():\n    assert False\n", encoding="utf-8")

    def write_missing_test(messages):
        assert "required delivery files" in messages[-1]["content"]
        assert "garden/tests/test_garden.py" in messages[-1]["content"]
        assert "garden/README.md" in messages[-1]["content"]
        assert all(role != "qa" for role, _ in provider.prompts)
        return write("garden/tests/test_garden.py", "def test_report():\n    assert True\n")

    def run_handed_off_test(messages):
        assert "Choose the test path from this review's handoff" in messages[-1]["content"]
        root = workspace("agent:qa")
        target, = (root / "handoff").glob("*/garden/tests/test_garden.py")
        assert (target.parent.parent / "README.md").is_file()
        return {"type": "tool", "name": "run_tests", "args": {"path": target.relative_to(root).as_posix()}}

    provider.queue("dev", write("garden/garden.py", SOURCE), REPLY, write_missing_test,
                   write("garden/README.md", "Run python garden.py\n"), REPLY)
    provider.queue("qa", {"type": "tool", "name": "run_tests", "args": {"path": "handoff/older/test_garden.py"}},
                   run_handed_off_test, REVIEW)
    send(human, "/plan Build the garden reporting application and test it", room=ROOM)
    assert api.get_room(ROOM).pause.question == "Deliver this result?"


def test_continuing_implementation_hands_off_named_approved_regression_test(runtime):
    provider, human, _ = runtime
    next_plan = plan()
    next_plan["stages"][-1]["goal"] = "Run test_garden.py and test_dashboard.py"
    provider.queue("lead", plan(), next_plan)
    baseline_test = "def test_garden():\n    assert 1 + 1 == 2\n"
    provider.queue("dev", write("garden.py", SOURCE), write("test_garden.py", baseline_test), REPLY)
    provider.queue("qa", REVIEW)
    send(human, "/plan Build the garden application", room=ROOM)
    answer(human, room=ROOM)

    def verify_files(messages):
        root = workspace("agent:qa") / "handoff"
        target, = root.rglob("test_dashboard.py")
        assert (target.parent / "test_garden.py").read_text(encoding="utf-8") == baseline_test
        return {"type": "tool", "name": "run_tests", "args": {
            "path": target.parent.relative_to(workspace("agent:qa")).as_posix(),
        }}

    provider.queue("dev", write("dashboard.py", "print('Weekly dashboard')"),
                   write("test_dashboard.py", "def test_dashboard():\n    assert 2 + 2 == 4\n"), REPLY)
    provider.queue("qa", verify_files, REVIEW)
    send(human, "/plan Extend the garden application with a dashboard", room=ROOM)
    assert api.get_room(ROOM).pause.question == "Deliver this result?"


def test_developer_retries_failed_snapshot_with_missing_files_before_qa(runtime):
    provider, human, root = runtime
    requested = plan()
    requested["stages"][0]["goal"] += " and deliver garden_app/README.md"
    requested["stages"][-1]["goal"] = "Run the handed-off garden_app/tests/test_garden.py using pytest"
    provider.queue("lead", requested)
    test_code = "from garden import COUNT\n\ndef test_count():\n    assert COUNT == 3\n"

    def fix_development_failure(messages):
        prompt = messages[-1]["content"]
        assert "garden_app/README.md" in prompt
        assert "developer test suite failed (exit code 1)" in prompt
        assert "assert 2 == 3" in prompt
        assert all(role != "qa" for role, _ in provider.prompts)
        return write("garden_app/garden.py", "COUNT = 3\n")

    def run_handoff(_):
        qa_root = workspace("agent:qa")
        target, = (qa_root / "handoff").rglob("test_garden.py")
        assert (target.parent.parent / "README.md").is_file()
        return {"type": "tool", "name": "run_tests", "args": {"path": target.relative_to(qa_root).as_posix()}}

    provider.queue("dev", write("garden_app/garden.py", "COUNT = 2\n"),
                   write("garden_app/tests/test_garden.py", test_code), REPLY,
                   fix_development_failure, write("garden_app/README.md", "Usage instructions\n"), REPLY)
    provider.queue("qa", run_handoff, REVIEW)
    send(human, "/plan Build and test the garden reporting application", room=ROOM)

    assert api.get_room(ROOM).pause.question == "Deliver this result?"
    report, = load_reports(root / "evaluations")
    checks = [(event["agent_id"], event["exit_code"]) for event in report["tool_results"]
              if event["name"] == "run_tests"]
    assert checks == [("agent:dev", 1), ("agent:dev", 0), ("agent:qa", 0)]


def test_tool_limit_retains_partial_files_and_automatically_finishes_stage(runtime):
    provider, human, _ = runtime
    requested = plan()
    requested["stages"][-1]["goal"] = "Run test_garden.py on the delivered program"
    provider.queue("lead", requested)
    (workspace("agent:dev") / "requirements.txt").write_text("Expected option: --room-id", encoding="utf-8")

    def finish_after_budget(messages):
        assert "tool limit" in messages[-1]["content"]
        assert "test_garden.py" in messages[-1]["content"]
        assert "Expected option: --room-id" in messages[-1]["content"]
        assert (workspace("agent:dev") / "garden.py").read_text(encoding="utf-8") == SOURCE
        assert not (workspace("agent:dev") / "beyond-budget.txt").exists()
        return write("test_garden.py", "def test_garden():\n    assert True\n")

    provider.queue("dev", write("garden.py", SOURCE),
                   {"type": "tool", "name": "read_file", "args": {"path": "requirements.txt"}},
                   *(write("notes.txt", str(step)) for step in range(10)),
                   write("beyond-budget.txt", "not executed"), write("beyond-budget.txt", "not executed"),
                   finish_after_budget, REPLY)

    def run_handed_off_test(_):
        root = workspace("agent:qa")
        target, = (root / "handoff").rglob("test_garden.py")
        return {"type": "tool", "name": "run_tests", "args": {"path": target.relative_to(root).as_posix()}}

    provider.queue("qa", run_handed_off_test, REVIEW)
    send(human, "/plan Build the garden application and test it", room=ROOM)
    assert api.get_room(ROOM).pause.question == "Deliver this result?"


@pytest.mark.parametrize(("filename", "body", "issue"), [
    ("test_garden.py", "def test_garden():\n    pass\n", "only test files"),
    ("garden.py", "def invalid\n", "invalid Python syntax"),
    ("README.md", "How to run the application", "requires a new or changed non-empty UTF-8 deliverable"),
])
def test_rejected_artifacts_do_not_reach_qa_if_correction_fails(runtime, filename, body, issue):
    provider, human, root = runtime
    provider.queue("lead", plan())
    provider.queue("dev", write(filename, body), REPLY, REPLY)
    send(human, "/plan Build a garden reporting application", room=ROOM)
    assert all(role != "qa" for role, _ in provider.prompts)
    assert api.get_room(ROOM).pause is None
    tasks = {task.assignee: task for task in api.list_tasks(ROOM)}
    assert tasks["agent:dev"].status == "failed"
    assert tasks["agent:qa"].status == "blocked"
    report, = load_reports(root / "evaluations")
    assert issue in report["error"]
    assert report["overall_success"] is False


@pytest.mark.parametrize(("followup", "reuse"), [
    ("Extend the garden reporting application with a weekly summary", True),
    ("Build a standalone timetable", False),
])
def test_same_room_approved_files_are_inferred_only_for_continuing_work(runtime, followup, reuse):
    provider, human, _ = runtime
    next_plan = plan(producer="release", inspect=True)
    next_plan["stages"].insert(0, {"id": "notes", "kind": "work", "assignee": "agent:lead",
                                   "goal": "Record separate planning notes", "depends_on": []})

    def no_snapshot(messages):
        assert "Explicit carryover from approved delivery" not in messages[-1]["content"]
        return REPLY

    def review_next(messages):
        no_snapshot(messages)
        return REVIEW

    provider.queue("lead", plan(), next_plan, no_snapshot)
    provider.queue("dev", write("garden.py", SOURCE), REPLY)
    provider.queue("qa", REVIEW, review_next)
    send(human, "/plan Build a garden reporting application", room=ROOM)
    answer(human, room=ROOM)
    (workspace("agent:dev") / "garden.py").write_text("unapproved local change", encoding="utf-8")

    def check_carryover(messages):
        workspace_root = workspace("agent:release")
        prompt = messages[-1]["content"]
        received = [path for path in (workspace_root / "handoff").rglob("garden.py")
                    if path.relative_to(workspace_root).as_posix() in prompt]
        assert bool(received) is reuse
        if reuse:
            approved, = received
            assert approved.read_text() == SOURCE
            assert "Explicit carryover from approved delivery" in prompt

    def inspect_previous(messages):
        check_carryover(messages)
        return REPLY

    def next_output(messages):
        check_carryover(messages)
        return write("next.py", "print('Next report')\n")

    provider.queue("release", inspect_previous, next_output, REPLY)
    send(human, f"/plan {followup}", room=ROOM)
    answer(human, room=ROOM)
    assert len(api.list_tasks(ROOM, "done")) == 8


def test_review_cannot_pass_after_the_latest_test_execution_failed(runtime):
    provider, human, root = runtime
    provider.queue("lead", plan())
    provider.queue("dev", write("garden.py", SOURCE), REPLY,
                   write("garden.py", SOURCE + "print('Revised')\n"), REPLY)
    run_missing_test = {"type": "tool", "name": "run_tests", "args": {"path": "missing_test.py"}}
    provider.queue("qa", run_missing_test, REVIEW, run_missing_test, REVIEW)
    send(human, "/plan Build and test the garden reporting application", room=ROOM)
    assert api.get_room(ROOM).pause.question == "Review failed. Deliver anyway?"
    report, = load_reports(root / "evaluations")
    test_runs = [tool for tool in report["tool_results"] if tool["name"] == "run_tests"]
    assert len(test_runs) == 2 and all(tool["ok"] is False for tool in test_runs)
    assert "latest actual test execution failed" in report["error"]


def test_review_revision_can_fix_only_tests_and_keep_its_valid_source(runtime):
    provider, human, root = runtime
    provider.queue("lead", plan())
    test_name = "test_garden.py"
    old_test = "def test_garden():\n    assert False\n"
    new_test = "def test_garden():\n    assert True\n"
    source_written_by_python = {"type": "tool", "name": "run_python", "args": {
        "code": f"from pathlib import Path; Path('garden.py').write_text({SOURCE!r}, encoding='utf-8')",
    }}
    (workspace("agent:dev") / "notes.txt").write_text("x\n" * 6500, encoding="utf-8")
    reads = [{"type": "tool", "name": "read_file", "args": {"path": "notes.txt", "offset": offset}}
             for offset in (0, 4000, 8000)]

    def fix_test(messages):
        prompt = messages[-1]["content"]
        assert "notes.txt (offset 8000)" in prompt
        assert "Revision notes: Correct the test." in prompt
        assert "Failed QA test (handoff/" in prompt
        assert "E   assert False" in prompt
        return write(test_name, new_test)

    provider.queue("dev", source_written_by_python, write(test_name, old_test), REPLY, *reads, fix_test, REPLY)

    def run_original_test(messages):
        qa_workspace = workspace("agent:qa")
        original, = (qa_workspace / "handoff").rglob(test_name)
        return {"type": "tool", "name": "run_tests", "args": {"path": original.relative_to(qa_workspace).as_posix()}}

    def checked_updated_test(messages):
        copies = list((workspace("agent:qa") / "handoff").rglob(test_name))
        newest, = [path for path in copies if path.read_text() == new_test]
        assert (newest.parent / "garden.py").read_text() == SOURCE
        return {"type": "tool", "name": "run_tests", "args": {
            "path": newest.relative_to(workspace("agent:qa")).as_posix(),
        }}

    provider.queue("qa", run_original_test, {"type": "review", "passed": False, "content": "Correct the test."},
                   checked_updated_test, REVIEW)
    send(human, "/plan Build and test the garden reporting application", room=ROOM)
    assert api.get_room(ROOM).pause.question == "Deliver this result?"
    answer(human, room=ROOM)
    report, = load_reports(root / "evaluations")
    assert report["overall_success"] is True
