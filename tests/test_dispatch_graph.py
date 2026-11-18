"""Exercise dynamic scheduling without calling the model or granting tools."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from src.models import Member
from src.task_dispatcher import DispatchError, TaskDispatcher
from test_task_dispatcher import FakeSession


ROOM = "room_group"


def stage(stage_id, assignee, *requires, kind="work", revises=None):
    return {
        "id": stage_id, "assignee": f"agent:{assignee}", "goal": f"Do {stage_id}",
        "depends_on": list(requires), "kind": kind, "revises": revises,
    }


@pytest.fixture
def session(tmp_path):
    api = FakeSession()
    api.room.members = [api.room.human(), *(Member(f"agent:{key}", "agent", name) for key, name in (
        ("qa", "Test Engineer"), ("lead", "Technical Lead"), ("dev", "Software Developer"),
        ("release", "Release Manager"),
    ))]
    api.store = SimpleNamespace(data_root=lambda: tmp_path)
    return api


def start_plan(session, *stages):
    dispatcher = TaskDispatcher(ROOM, backend=session)
    group = dispatcher.create({"type": "plan", "summary": "Ship the feature", "stages": list(stages)},
                              coordinator_id="agent:lead")
    return dispatcher, group


def run_stage(dispatcher):
    def execute(task, inputs):
        return f"{dispatcher.stage_for(task.id).id} received {[item.result for item in inputs]}"

    task = dispatcher.run_next(execute)
    assert task is not None
    return dispatcher.stage_for(task.id).id, task.result


def test_model_order_and_dependencies_drive_registered_roles(session):
    dispatcher, group = start_plan(
        session,
        stage("publish", "release", "qa", "documentation"),
        stage("build", "dev", "interview"),
        stage("qa", "qa", "build", kind="review", revises="build"),
        stage("interview", "lead"),
        stage("documentation", "release"),
    )
    assert not group.legacy
    assert [task.assignee for task in group.children] == [
        "agent:release", "agent:dev", "agent:qa", "agent:lead", "agent:release",
    ]
    assert group.parent.assignee == "agent:lead"
    assert all(message["sender"] == "agent:lead" for message in session.messages)
    task_ids = [task.id for task in group.children]

    dispatcher = TaskDispatcher.load(ROOM, group.parent.id, backend=session)
    seen = dict(run_stage(dispatcher) for _ in range(5))
    assert list(seen) == ["interview", "build", "qa", "documentation", "publish"]
    assert "interview received" in seen["build"]
    assert "qa received" in seen["publish"] and "documentation received" in seen["publish"]
    assert [task.id for task in dispatcher.snapshot().children] == task_ids
    assert dispatcher.snapshot().review.assignee == "agent:qa"
    assert dispatcher.next_task() is None
    assert dispatcher.finish_after_approval(True).status == "done"


def test_rejected_review_revises_only_the_declared_dependency_chain(session):
    dispatcher, group = start_plan(
        session,
        stage("requirements", "lead"),
        stage("release_notes", "release", "requirements"),
        stage("build", "dev", "requirements"),
        stage("preflight", "qa", "build"),
        stage("acceptance", "qa", "preflight", kind="review", revises="build"),
        stage("publish", "release", "acceptance", "release_notes"),
    )
    for _ in range(4):
        run_stage(dispatcher)
    review = dispatcher.start_next()
    assert dispatcher.stage_for(review.id).id == "acceptance"
    target = dispatcher.revision_target(review.id)
    assert dispatcher.stage_for(target.id).id == "build"
    unaffected = dispatcher.snapshot().children[:2]
    revised = dispatcher.request_revision(review.id, "Reject the outdated booking output")
    assert revised.children[:2] == unaffected
    assert [item.status for item in revised.children] == ["done", "done", "pending", "pending", "pending", "pending"]
    assert [item.id for item in revised.children] == [item.id for item in group.children]
    assert revised.children[3].result is None
    assert revised.children[4].result == "Reject the outdated booking output"
    assert [run_stage(dispatcher)[0] for _ in range(4)] == ["build", "preflight", "acceptance", "publish"]


@pytest.mark.parametrize(
    ("stages", "error"),
    [
        ([stage("build", "dev"), stage("build", "qa", kind="review")], "Duplicate stage"),
        ([stage("build", "outsider"), stage("qa", "qa", kind="review")], "agent in this group"),
        ([stage("qa", "qa", "missing", kind="review")], "unknown stage"),
        ([stage("build", "dev", "qa"), stage("qa", "qa", "build", kind="review")], "cycle"),
        ([stage("build", "dev"), stage("qa", "qa", "build", "build", kind="review")], "duplicate ids"),
        ([stage("build", "dev")], "Include a review"),
        ([stage("build", "dev"), stage("qa", "qa", kind="review", revises="build")], "depends on"),
    ],
)
def test_invalid_graph_leaves_session_and_plan_storage_untouched(session, stages, error):
    with pytest.raises(DispatchError, match=error):
        start_plan(session, *stages)
    assert not session.tasks and not session.messages
    assert not list(session.store.data_root().rglob("*.json"))


def test_worker_failure_prevents_delivery_and_does_not_relabel_independent_results(session):
    dispatcher, _ = start_plan(
        session,
        stage("notes", "lead"),
        stage("build", "dev"),
        stage("qa", "qa", "build", kind="review"),
        stage("publish", "release", "qa"),
        stage("unrelated", "dev"),
    )
    run_stage(dispatcher)
    bad = dispatcher.start_next()
    dispatcher.fail(bad.id, "Build failed")
    group = dispatcher.snapshot()
    assert group.parent.status == "failed"
    assert [item.status for item in group.children] == ["done", "failed", "blocked", "blocked", "blocked"]
    assert "Dependency" in group.children[2].result
    assert "Dependency" in group.children[3].result
    assert "Plan terminated" in group.children[4].result
    assert dispatcher.next_task() is None
    with pytest.raises(DispatchError, match="before delivery"):
        dispatcher.finish_after_approval(True)


def test_goal_validation_failure_preserves_completed_worker_facts(session):
    dispatcher, _ = start_plan(session, stage("build", "dev"), stage("qa", "qa", "build", kind="review"))
    with pytest.raises(DispatchError, match="before delivery"):
        dispatcher.fail_goal("Too early")
    run_stage(dispatcher)
    run_stage(dispatcher)
    failed = dispatcher.fail_goal("No submitted artifact matched the required format")
    assert failed.status == "failed"
    assert "required format" in failed.result
    assert [item.status for item in dispatcher.snapshot().children] == ["done", "done"]


def test_single_ready_worker_when_two_dispatchers_try_to_start_same_plan(session):
    _, group = start_plan(
        session,
        stage("first", "dev"),
        stage("parallel_candidate", "lead"),
        stage("qa", "qa", "first", "parallel_candidate", kind="review"),
    )

    def load_and_start():
        return TaskDispatcher.load(ROOM, group.parent.id, backend=session).start_next()

    with ThreadPoolExecutor(max_workers=4) as pool:
        started = [task for task in pool.map(lambda _: load_and_start(), range(4)) if task is not None]
    assert [task.id for task in started] == [group.children[0].id]
