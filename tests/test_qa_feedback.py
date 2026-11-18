"""Check QA preference scope, graph ordering, and recovery."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from src.models import Member
from src.qa_feedback import EARLY, STANDARD, plan_qa_timing, preference_for, record_feedback
from src.session import api, store
from src.task_dispatcher import Stage, TaskDispatcher


@pytest.fixture
def private_data(tmp_path):
    store.set_data_root(tmp_path / "rooms")
    try:
        yield
    finally:
        store.set_data_root(None)


def test_preferences_are_scoped_and_votes_can_be_corrected(private_data):
    scope = ("room_code", "human:alice", "code_task")
    assert preference_for(*scope).strategy == STANDARD
    fixed_date = "2026-11-18T10:00:00+08:00"
    record_feedback(*scope, "msg_0001", fixed_date, EARLY)
    record_feedback(*scope, "msg_0001", fixed_date, EARLY)
    first = preference_for(*scope)
    assert (first.strategy, first.early_votes, first.standard_votes) == (EARLY, 1, 0)
    record_feedback(*scope, "msg_0001", fixed_date, STANDARD)
    record_feedback(*scope, "msg_0001", "2026-11-18T10:01:00+08:00", EARLY)
    tied = preference_for(*scope)
    assert (tied.strategy, tied.early_votes, tied.standard_votes) == (STANDARD, 1, 1)
    assert preference_for("room_code", "human:bob", "code_task").early_votes == 0
    assert preference_for("room_other", "human:alice", "code_task").early_votes == 0
    assert preference_for("room_code", "human:alice", "text_task").early_votes == 0
    with pytest.raises(ValueError, match="different skill"):
        record_feedback("room_code", "human:alice", "text_task", "msg_0001", fixed_date, EARLY)


def test_concurrent_feedback_records_distinct_deliveries(private_data):
    scope = ("room_code", "human:alice", "code_task")
    fixed_date = "2026-11-18T10:00:00+08:00"

    def vote(number):
        record_feedback(*scope, f"msg_{number}", fixed_date, EARLY)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(vote, range(12)))
    assert preference_for(*scope).early_votes == 12


def _work(stage_id, actor, dependencies=()):
    return Stage(stage_id, actor, f"Complete {stage_id}", dependencies, "work")


def test_earlier_qa_preserves_prerequisites_and_review():
    existing = _work("qa_precheck", "agent:researcher")
    implementation = _work("implementation", "agent:coder", (existing.id,))
    review = Stage("review", "agent:reviewer", "Run the checks", (implementation.id,),
                   "review", revises=implementation.id)
    declared = (review, implementation, existing)
    assert plan_qa_timing(declared, STANDARD) == (declared, True, None)
    stages, eligible, precheck_id = plan_qa_timing(declared, EARLY)
    assert eligible and precheck_id == "qa_precheck_2"
    by_id = {stage.id: stage for stage in stages}
    precheck = by_id[precheck_id]
    assert precheck.assignee == review.assignee and precheck.kind == "work"
    assert precheck.depends_on == implementation.depends_on
    assert precheck.revises is None and precheck.reuse_delivery is False
    assert by_id[implementation.id].depends_on == (existing.id, precheck_id)
    assert by_id[review.id] == review


def test_review_policy_keeps_existing_preparation_and_skips_self_review():
    precheck = _work("reviewer_work", "agent:reviewer")
    indirect = _work("requirements", "agent:researcher", (precheck.id,))
    implementation = _work("implementation", "agent:coder", (indirect.id,))
    review = Stage("review", "agent:reviewer", "Run the checks", (implementation.id,),
                   "review", revises=implementation.id)
    existing = (precheck, indirect, implementation, review)
    assert plan_qa_timing(existing, EARLY) == (existing, False, None)

    solo = _work("implementation", "agent:reviewer")
    with_self_review = (solo, review)
    assert plan_qa_timing(with_self_review, EARLY) == (with_self_review, False, None)


def test_applied_precheck_and_order_survive_dispatcher_reload(private_data):
    human = Member("human:test", "human", "User")
    developer = Member("agent:coder", "agent", "Developer")
    reviewer = Member("agent:reviewer", "agent", "Reviewer")
    room = api.create_room("group", "Example", [human, developer, reviewer], "plan:example")
    plan = {"summary": "Build and verify a parser", "stages": [
        {"id": "implementation", "assignee": developer.id, "goal": "Implement parsing", "kind": "work",
         "depends_on": []},
        {"id": "review", "assignee": reviewer.id, "goal": "Verify parsing", "kind": "review",
         "depends_on": ["implementation"], "revises": "implementation"},
    ]}
    group = TaskDispatcher(room.id).create(plan, qa_strategy=EARLY)
    reopened = TaskDispatcher.load(room.id, group.parent.id)
    assert reopened.snapshot().qa_precheck_stage_id == group.qa_precheck_stage_id
    assert reopened.snapshot().qa_eligible is True
    ready = reopened.start_next()
    assert ready.assignee == reviewer.id
    assert reopened.stage_for(ready.id).id == group.qa_precheck_stage_id
    reopened.complete(ready.id, "Check invalid delimiters and empty rows")
    assert reopened.start_next().assignee == developer.id
