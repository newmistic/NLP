"""Exercise QA preferences through the real Session and orchestration path."""

import pytest

from src import orchestrator
from src.evaluation import load_reports
from src.qa_feedback import preference_for
from src.sandbox import workspace
from src.session import api

from test_real_runtime import REPLY, REVIEW, answer, runtime, send


ROOM = "room_group"
PLAN = {"type": "plan", "summary": "Implement and verify the utility", "skill": "code_task", "stages": [
    {"id": "implementation", "assignee": "agent:coder", "goal": "Implement the requested Python utility",
     "kind": "work", "depends_on": []},
    {"id": "verification", "assignee": "agent:reviewer", "goal": "Check the implementation and prove it works",
     "kind": "review", "depends_on": ["implementation"], "revises": "implementation"},
]}
QA_CHECKLIST = "Check empty input and verify the output on two independent cases."


def _write(name):
    return {"type": "tool", "name": "write_file", "args": {"path": name, "content": "VALUE = 7\n"}}


def _default_run(provider, human, filename="normal.py", *, text="Create a utility and verify its behavior"):
    provider.queue("planner", PLAN)
    provider.queue("coder", _write(filename), REPLY)
    provider.queue("reviewer", REVIEW)
    send(human, text)


def test_only_explicit_feedback_changes_later_matching_plans(runtime):
    provider, human, root = runtime
    _default_run(provider, human)
    answer(human)
    assert preference_for(ROOM, human.id, "code_task").early_votes == 0
    first, = load_reports(root / "evaluations")
    assert first["qa_timing"] == {"requested": "standard", "applied": "standard", "source": "default"}
    calls = len(provider.prompts)
    send(human, "/feedback qa early")
    assert len(provider.prompts) == calls
    assert api.get_room(ROOM).status == "done"
    assert len(load_reports(root / "evaluations")) == 1
    assert preference_for(ROOM, human.id, "code_task").early_votes == 1

    def implement(messages):
        assert QA_CHECKLIST in messages[-1]["content"]
        return _write("with_precheck.py")

    provider.queue("planner", PLAN)
    provider.queue("reviewer", {"type": "reply", "content": QA_CHECKLIST}, REVIEW)
    provider.queue("coder", implement, REPLY)
    send(human, "Create a second Python utility for a different input format")
    answer(human)
    assert [role for role, _ in provider.prompts[calls:]] == ["planner", "reviewer", "coder", "coder", "reviewer"]
    assert (workspace("agent:coder") / "with_precheck.py").is_file()
    second, = [row for row in load_reports(root / "evaluations") if row["run_id"] != first["run_id"]]
    assert second["qa_timing"] == {"requested": "early", "applied": "early", "source": "feedback"}
    assert second["task_counts"]["done"] == 3

    _default_run(provider, human, "comparison.py", text="/plan --qa=standard Create a third Python utility")
    answer(human)
    forced, = [row for row in load_reports(root / "evaluations") if row["qa_timing"]["source"] == "override"]
    assert forced["qa_timing"] == {"requested": "standard", "applied": "standard", "source": "override"}
    assert preference_for(ROOM, human.id, "code_task").early_votes == 1


def test_feedback_text_does_not_answer_delivery_or_start_new_work(runtime):
    provider, human, root = runtime
    _default_run(provider, human)
    pause = api.get_room(ROOM).pause
    assert pause.pending_action["action"] == "deliver"
    calls = len(provider.prompts)
    answer(human, "/feedback qa early")
    current = api.get_room(ROOM).pause
    assert current.task_id == pause.task_id and current.pending_action == pause.pending_action
    assert len(provider.prompts) == calls
    assert preference_for(ROOM, human.id, "code_task").early_votes == 0
    report, = load_reports(root / "evaluations")
    assert report["overall_success"] is None
    answer(human)
    report, = load_reports(root / "evaluations")
    assert report["overall_success"] is True


def test_qa_checklist_file_alone_cannot_pass_the_implementation_gate(runtime):
    provider, human, root = runtime
    provider.queue("planner", PLAN)
    provider.queue("reviewer", {"type": "tool", "name": "run_python",
                               "args": {"code": "from pathlib import Path\nPath('qa_checks.py').write_text('# checks')"}},
                   {"type": "reply", "content": QA_CHECKLIST}, REVIEW)
    provider.queue("coder", REPLY, REPLY)
    send(human, "/plan --qa=early Create and verify a runnable implementation")

    assert (workspace("agent:reviewer") / "qa_checks.py").is_file()
    assert api.get_room(ROOM).pause is None
    report, = load_reports(root / "evaluations")
    assert report["qa_timing"]["applied"] == "early"
    assert report["overall_success"] is False
    assert "deliverable file" in report["error"]


@pytest.mark.parametrize("data", ["bytes([255])", "b'x' * (128 * 1024 + 1)"])
def test_untransferable_file_is_not_a_code_deliverable(runtime, data):
    provider, human, root = runtime
    provider.queue("planner", PLAN)
    provider.queue("coder", {"type": "tool", "name": "run_python",
                             "args": {"code": f"from pathlib import Path\nPath('artifact.py').write_bytes({data})"}}, REPLY)
    provider.queue("reviewer", REVIEW)
    send(human, "Deliver a working Python utility")
    assert (workspace("agent:coder") / "artifact.py").is_file()
    assert api.get_room(ROOM).pause is None
    report, = load_reports(root / "evaluations")
    assert report["overall_success"] is False


def test_invalid_qa_option_is_rejected_before_the_model_call(runtime):
    provider, human, _ = runtime
    api.post_message(ROOM, human, "task", "/plan --qa=yes Write a program")
    orchestrator.handle_turn(ROOM)
    assert provider.prompts == []
    assert api.list_tasks(ROOM) == []
    assert "--qa=standard" in api.list_messages(ROOM)[-1].content
