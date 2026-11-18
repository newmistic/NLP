"""Offline functional tests for D's task dispatcher (no API keys required)."""

from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace

from src.models import AGENTS, Member, Room, RoomPaused, TASK_STATUSES
from src.session.api import PROJECT
from src.task_dispatcher import DispatchError, TaskDispatcher


PLAN = {
    "type": "plan",
    "summary": "Build a small hello program",
    "research": "Find the required Python syntax",
    "code": "Write hello.py that prints Hello",
}


class FakeSession:
    """Only the session API boundary is replaced; the dispatcher is real."""

    def __init__(self):
        self.room = Room(
            id="room_group", kind="group", title="Group", scene="build_team",
            members=[Member("human:test", "human", "Test"),
                     *(Member.from_dict(agent) for agent in AGENTS if agent["id"] in PROJECT)],
            status="active", pause=None, created_at="", updated_at="",
        )
        self.tasks = {}
        self.messages = []
        self.counter = 0

    def get_room(self, room_id):
        if room_id != self.room.id:
            raise DispatchError("Unknown room")
        return copy.deepcopy(self.room)

    def list_tasks(self, room_id, status=None):
        self.get_room(room_id)
        return [copy.deepcopy(t) for t in self.tasks.values()
                if status is None or t.status == status]

    def upsert_task(self, task):
        self.get_room(task.room_id)
        if task.status not in TASK_STATUSES:
            raise DispatchError("Invalid task status")
        task = copy.deepcopy(task)
        if not task.id:
            self.counter += 1
            task.id = f"task_{self.counter:04x}"
        task.created_at = self.tasks.get(task.id, task).created_at or "2026-11-04T00:00:00+08:00"
        task.updated_at = "2026-11-04T00:00:01+08:00"
        self.tasks[task.id] = copy.deepcopy(task)
        return task

    def post_message(self, room_id, sender, kind, content, **kwargs):
        room = self.get_room(room_id)
        if room.pause is not None:
            raise RoomPaused(room.pause.question)
        if room.member_by_id(sender.id) is None:
            raise DispatchError("Unknown sender")
        message = {"sender": sender.id, "kind": kind, "content": content, **kwargs}
        self.messages.append(message)
        return message


class TaskDispatcherTests(unittest.TestCase):
    def setUp(self):
        self.api = FakeSession()
        self.dispatcher = TaskDispatcher("room_group", backend=self.api)
        self.group = self.dispatcher.create(PLAN)

    def complete_all(self):
        for name in ("Researcher result", "Coder result", "Reviewer approved"):
            self.dispatcher.run_next(lambda task, upstream, text=name: text)

    def test_creates_four_tasks_with_shared_contract(self):
        group = self.dispatcher.snapshot()
        self.assertEqual(len(self.api.tasks), 4)
        self.assertEqual(group.parent.assignee, "agent:planner")
        self.assertEqual(group.parent.status, "running")
        self.assertEqual([t.status for t in group.children], ["pending"] * 3)
        self.assertEqual([t.parent_id for t in group.children], [group.parent.id] * 3)

    def test_publishes_three_planner_delegations(self):
        self.assertEqual(len(self.api.messages), 3)
        self.assertTrue(all(m["kind"] == "delegation" for m in self.api.messages))
        self.assertTrue(all(m["sender"] == "agent:planner" for m in self.api.messages))
        self.assertEqual([m["task_id"] for m in self.api.messages],
                         [t.id for t in self.group.children])

    def test_starts_research_without_starting_coder_early(self):
        task = self.dispatcher.start_next()
        self.assertEqual(task.assignee, "agent:researcher")
        self.assertIsNone(self.dispatcher.start_next())
        self.assertEqual(self.dispatcher.snapshot().code.status, "pending")

    def test_orders_workers_and_passes_actual_results(self):
        seen = []
        def execute(task, upstream):
            seen.append((task.assignee, [item.result for item in upstream]))
            return task.assignee
        for _ in range(3):
            self.assertEqual(self.dispatcher.run_next(execute).status, "done")
        self.assertEqual(seen, [
            ("agent:researcher", []),
            ("agent:coder", ["agent:researcher"]),
            ("agent:reviewer", ["agent:researcher", "agent:coder"]),
        ])
        self.assertIsNone(self.dispatcher.next_task())

    def test_parent_waits_for_explicit_delivery(self):
        self.complete_all()
        self.assertEqual(self.dispatcher.snapshot().parent.status, "running")
        self.assertEqual(self.dispatcher.finish_after_approval(True).status, "done")

    def test_refuses_delivery_before_workers_finish(self):
        with self.assertRaises(DispatchError):
            self.dispatcher.finish_after_approval(True)
        self.assertEqual(self.dispatcher.snapshot().parent.status, "running")

    def test_false_and_textual_approval_do_not_finish_parent(self):
        self.complete_all()
        for value in (False, "true", "false", 1, None):
            with self.subTest(value=value), self.assertRaises(DispatchError):
                self.dispatcher.finish_after_approval(value)
        self.assertEqual(self.dispatcher.snapshot().parent.status, "running")

    def test_research_failure_blocks_coder_and_reviewer(self):
        def broken(task, upstream):
            raise RuntimeError("Source could not be read")
        task = self.dispatcher.run_next(broken)
        self.assertEqual(task.status, "failed")
        group = self.dispatcher.snapshot()
        self.assertEqual([t.status for t in group.children], ["failed", "blocked", "blocked"])
        self.assertEqual(group.parent.status, "failed")
        self.assertIsNone(self.dispatcher.next_task())

    def test_coder_failure_preserves_completed_research(self):
        self.dispatcher.run_next(lambda task, upstream: "Evidence")
        task = self.dispatcher.start_next()
        self.dispatcher.fail(task.id, "Execution failed")
        group = self.dispatcher.snapshot()
        self.assertEqual([t.status for t in group.children], ["done", "failed", "blocked"])

    def test_rejected_review_can_be_recorded_as_failure(self):
        self.dispatcher.run_next(lambda task, upstream: "Evidence")
        self.dispatcher.run_next(lambda task, upstream: "Candidate implementation")
        def reject(task, upstream):
            raise ValueError("Review rejected: missing required behavior")
        self.assertEqual(self.dispatcher.run_next(reject).status, "failed")
        self.assertEqual(self.dispatcher.snapshot().parent.status, "failed")

    def test_empty_agent_result_is_failure(self):
        task = self.dispatcher.run_next(lambda task, upstream: "")
        self.assertEqual(task.status, "failed")
        self.assertEqual(self.dispatcher.snapshot().code.status, "blocked")

    def test_cannot_complete_pending_task(self):
        with self.assertRaises(DispatchError):
            self.dispatcher.complete(self.group.code.id, "Premature result")
        self.assertEqual(self.dispatcher.snapshot().code.status, "pending")

    def test_cannot_complete_parent_as_a_worker(self):
        with self.assertRaises(DispatchError):
            self.dispatcher.complete(self.group.parent.id, "Pretend completion")

    def test_load_keeps_existing_ids_and_delegations(self):
        self.dispatcher.run_next(lambda task, upstream: "Research evidence")
        restored = TaskDispatcher.load("room_group", self.group.parent.id, backend=self.api)
        self.assertEqual(restored.next_task().id, self.group.code.id)
        self.assertEqual(len(self.api.tasks), 4)
        self.assertEqual(len(self.api.messages), 3)

    def test_room_pause_prevents_start(self):
        self.api.room.pause = SimpleNamespace(question="Need clarification")
        self.api.room.status = "paused"
        with self.assertRaises(RoomPaused):
            self.dispatcher.start_next()
        self.assertTrue(all(t.status == "pending" for t in self.dispatcher.snapshot().children))

    def test_human_block_and_resume_do_not_restart_plan(self):
        self.dispatcher.run_next(lambda task, upstream: "Research evidence")
        def ask_human(task, upstream):
            self.api.room.pause = SimpleNamespace(question="Which filename?")
            self.api.room.status = "paused"
            raise RoomPaused("Which filename?")
        blocked = self.dispatcher.run_next(ask_human)
        self.assertEqual(blocked.id, self.group.code.id)
        self.assertEqual(blocked.status, "blocked")
        self.api.room.pause = None
        self.api.room.status = "active"
        restored = TaskDispatcher.load("room_group", self.group.parent.id, backend=self.api)
        restored.resume_task(blocked.id)
        result = restored.run_next(lambda task, upstream: "hello.py created")
        self.assertEqual(result.id, blocked.id)
        self.assertEqual(restored.snapshot().research.status, "done")
        self.assertEqual(len(self.api.tasks), 4)

    def test_cannot_resume_task_while_room_is_paused(self):
        task = self.dispatcher.start_next()
        task.status = "blocked"
        self.api.upsert_task(task)
        self.api.room.pause = SimpleNamespace(question="Waiting")
        self.api.room.status = "paused"
        with self.assertRaises(RoomPaused):
            self.dispatcher.resume_task(task.id)

    def test_other_plan_is_not_modified(self):
        other = TaskDispatcher("room_group", backend=self.api)
        other_group = other.create(PLAN)
        self.dispatcher.run_next(lambda task, upstream: "Evidence")
        self.assertEqual(other.snapshot().research.status, "pending")
        with self.assertRaises(DispatchError):
            self.dispatcher.complete(other_group.research.id, "Wrong task")

    def test_cannot_create_second_plan_on_same_dispatcher(self):
        with self.assertRaises(DispatchError):
            self.dispatcher.create(PLAN)
        self.assertEqual(len(self.api.tasks), 4)

    def test_invalid_plan_creates_no_tasks(self):
        for invalid in ({}, {"summary": "x", "research": 42, "code": "x"},
                        {**PLAN, "review": ""}, {**PLAN, "type": "reply"}):
            with self.subTest(plan=invalid):
                api = FakeSession()
                dispatcher = TaskDispatcher("room_group", backend=api)
                with self.assertRaises(DispatchError):
                    dispatcher.create(invalid)
                self.assertEqual(api.tasks, {})
                self.assertEqual(api.messages, [])

    def test_requires_group_room_and_all_four_agents(self):
        for kind, remove in (("private", False), ("group", True)):
            with self.subTest(kind=kind, remove=remove):
                api = FakeSession()
                api.room.kind = kind
                if remove:
                    api.room.members = [member for member in api.room.members
                                        if member.id != "agent:reviewer"]
                dispatcher = TaskDispatcher("room_group", backend=api)
                with self.assertRaises(DispatchError):
                    dispatcher.create(PLAN)
                self.assertEqual(api.tasks, {})

    def test_unknown_parent_cannot_be_loaded(self):
        with self.assertRaises(DispatchError):
            TaskDispatcher.load("room_group", "task_missing", backend=self.api)


if __name__ == "__main__":
    unittest.main()
