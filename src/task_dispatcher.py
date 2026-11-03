"""Task creation and dispatch for the Planner/Researcher/Coder/Reviewer team.

This is a D-owned component. It reuses src.models and src.session.api.
The caller supplies the agent execution callback; this module does not call an LLM.

Typical use inside an orchestrator:
    dispatcher = TaskDispatcher(room_id)
    dispatcher.create(planner_action)
    task = dispatcher.run_next(execute_agent)
    # Continue while tasks finish; use the existing human pause/resume flow.
    # After explicit human approval, call finish_after_approval(True).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from src.models import InvalidRoom, RoomPaused, Task


PLANNER = "agent:planner"
WORKERS = ("agent:researcher", "agent:coder", "agent:reviewer")


class DispatchError(InvalidRoom):
    """The requested operation conflicts with the current group task state."""


@dataclass(frozen=True)
class TaskGroup:
    parent: Task
    research: Task
    code: Task
    review: Task

    @property
    def children(self) -> tuple[Task, Task, Task]:
        return self.research, self.code, self.review


class TaskDispatcher:
    """Persist and dispatch one group plan through the shared session API.

    The parent represents the overall goal. It stays running while the three
    worker tasks execute and while human delivery approval is pending.
    """

    def __init__(self, room_id: str, *, backend: Any = None) -> None:
        if backend is None:
            from src.session import api

            backend = api
        self.room_id = room_id
        self.api = backend
        self._parent_id: str | None = None

    @classmethod
    def load(
        cls, room_id: str, parent_id: str, *, backend: Any = None
    ) -> TaskDispatcher:
        """Reopen an existing task group without creating or delegating again."""
        dispatcher = cls(room_id, backend=backend)
        dispatcher._parent_id = parent_id
        dispatcher.snapshot()
        return dispatcher

    def create(self, plan: Mapping[str, Any]) -> TaskGroup:
        """Create four Task records and publish the three worker delegations.

        Accept the existing Planner format: summary, research, code, and an
        optional review instruction. Extra streaming metadata is ignored.
        """
        if self._parent_id is not None:
            raise DispatchError("This dispatcher is already bound to a plan")
        room = self._writable_room()
        if not isinstance(plan, Mapping):
            raise DispatchError("The Planner result must be a mapping")
        if plan.get("type", "plan") != "plan":
            raise DispatchError("Expected a Planner plan action")
        goals = {}
        for field in ("summary", "research", "code"):
            value = plan.get(field)
            if not isinstance(value, str) or not value.strip():
                raise DispatchError(f"Planner field {field!r} must be non-empty text")
            goals[field] = value.strip()
        review = plan.get("review", f"Verify the implementation against: {goals['code']}")
        if not isinstance(review, str) or not review.strip():
            raise DispatchError("Planner field 'review' must be non-empty text")

        parent = self.api.upsert_task(
            self._new_task(goals["summary"], PLANNER, None, "running")
        )
        self._parent_id = parent.id
        children = []
        for agent_id, goal in zip(
            WORKERS, (goals["research"], goals["code"], review.strip())
        ):
            children.append(
                self.api.upsert_task(self._new_task(goal, agent_id, parent.id, "pending"))
            )
        planner = room.member_by_id(PLANNER)
        for task in children:
            member = room.member_by_id(task.assignee)
            self.api.post_message(
                self.room_id,
                planner,
                "delegation",
                f"{member.name}: {task.goal}",
                task_id=task.id,
            )
        return TaskGroup(parent, *children)

    def snapshot(self) -> TaskGroup:
        """Read this plan's current Task records, scoped to its parent id."""
        self.api.get_room(self.room_id)
        if not self._parent_id:
            raise DispatchError("Create or load a plan before dispatching")
        tasks = self.api.list_tasks(self.room_id)
        parents = [
            task for task in tasks
            if task.id == self._parent_id and task.room_id == self.room_id
        ]
        if len(parents) != 1:
            raise DispatchError("The parent task does not exist in this room")
        parent = parents[0]
        if parent.parent_id is not None or parent.assignee != PLANNER:
            raise DispatchError("The parent must be a Planner-owned root task")
        children = [
            task for task in tasks
            if task.parent_id == parent.id and task.room_id == self.room_id
        ]
        if len(children) != 3:
            raise DispatchError("A group plan must contain exactly three worker tasks")
        ordered = []
        for agent_id in WORKERS:
            matches = [task for task in children if task.assignee == agent_id]
            if len(matches) != 1:
                raise DispatchError(f"Expected exactly one task for {agent_id}")
            ordered.append(matches[0])
        return TaskGroup(parent, *ordered)

    def next_task(self) -> Task | None:
        """Return a pending task only after all previous worker tasks are done."""
        self._writable_room()
        group = self.snapshot()
        if group.parent.status != "running":
            return None
        for task in group.children:
            if task.status == "done":
                continue
            return task if task.status == "pending" else None
        return None

    def start_next(self) -> Task | None:
        """Mark only the next eligible worker task running."""
        task = self.next_task()
        if task is None:
            return None
        task.status = "running"
        return self.api.upsert_task(task)

    def inputs_for(self, task_id: str) -> tuple[Task, ...]:
        """Supply real upstream results to Coder and Reviewer."""
        group = self.snapshot()
        index = self._index(group, task_id)
        upstream = group.children[:index]
        if any(task.status != "done" for task in upstream):
            raise DispatchError("Upstream tasks have not finished")
        return upstream

    def complete(self, task_id: str, result: str) -> Task:
        """Record a completed stage after its caller validates the agent result."""
        self._writable_room()
        group = self.snapshot()
        task = group.children[self._index(group, task_id)]
        if task.status != "running" or group.parent.status != "running":
            raise DispatchError("Only a running task in an active plan can complete")
        self._require_text(result, "Task result")
        task.status = "done"
        task.result = result
        return self.api.upsert_task(task)

    def fail(self, task_id: str, reason: str) -> Task:
        """Fail an executing task and block its remaining dependent tasks."""
        self._writable_room()
        group = self.snapshot()
        index = self._index(group, task_id)
        task = group.children[index]
        if task.status != "running" or group.parent.status != "running":
            raise DispatchError("Only a running task in an active plan can fail")
        self._require_text(reason, "Failure reason")
        task.status = "failed"
        task.result = reason
        failed = self.api.upsert_task(task)
        for downstream in group.children[index + 1:]:
            if downstream.status == "pending":
                downstream.status = "blocked"
                downstream.result = f"Dependency {task.id} failed: {reason}"
                self.api.upsert_task(downstream)
        group.parent.status = "failed"
        group.parent.result = f"{task.assignee} failed: {reason}"
        self.api.upsert_task(group.parent)
        return failed

    def run_next(
        self, execute: Callable[[Task, tuple[Task, ...]], str]
    ) -> Task | None:
        """Execute one eligible stage through the orchestrator's agent adapter.

        execute receives the assigned Task and completed upstream Task records.
        It must reject an unsuccessful review rather than return it as success.
        RoomPaused keeps this task blocked for explicit resumption. Other
        exceptions become task failure and prevent dependent stages from running.
        """
        task = self.start_next()
        if task is None:
            return None
        try:
            result = execute(task, self.inputs_for(task.id))
            return self.complete(task.id, result)
        except RoomPaused as exc:
            return self.block(task.id, str(exc) or "Waiting for human input")
        except Exception as exc:
            return self.fail(task.id, f"{type(exc).__name__}: {exc}")

    def block(self, task_id: str, reason: str) -> Task:
        """Suspend the current worker, including after pause_room was called."""
        group = self.snapshot()
        task = group.children[self._index(group, task_id)]
        if task.status != "running" or group.parent.status != "running":
            raise DispatchError("Only a running task in an active plan can block")
        self._require_text(reason, "Blocking reason")
        task.status = "blocked"
        task.result = reason
        return self.api.upsert_task(task)

    def resume_task(self, task_id: str) -> Task:
        """Requeue a human-blocked task after session.resume_room has succeeded."""
        self._writable_room()
        group = self.snapshot()
        task = group.children[self._index(group, task_id)]
        if task.status != "blocked" or group.parent.status != "running":
            raise DispatchError("Only a blocked task in an active plan can resume")
        self.inputs_for(task_id)
        task.status = "pending"
        task.result = None
        return self.api.upsert_task(task)

    def request_revision(self, task_id: str, reason: str) -> TaskGroup:
        """Requeue Coder and Reviewer without repeating completed research.

        The orchestrator owns the retry limit. The review message retains the
        rejected attempt; the same task ids are reused for the revision.
        """
        self._writable_room()
        group = self.snapshot()
        if task_id != group.review.id or group.review.status != "running":
            raise DispatchError("Only the running Reviewer can request a revision")
        if group.parent.status != "running" or any(
            task.status != "done" for task in (group.research, group.code)
        ):
            raise DispatchError("Revision requires completed research and code")
        self._require_text(reason, "Revision reason")
        group.code.status = "pending"
        group.code.result = None
        group.review.status = "pending"
        group.review.result = reason
        self.api.upsert_task(group.code)
        self.api.upsert_task(group.review)
        return self.snapshot()

    def decline_delivery(self) -> Task:
        """Record the human's decision to stop a completed, undelivered plan."""
        self._writable_room()
        group = self.snapshot()
        if group.parent.status == "failed":
            return group.parent
        if group.parent.status != "running" or any(
            task.status != "done" for task in group.children
        ):
            raise DispatchError("Delivery can only be declined after all stages finish")
        group.parent.status = "blocked"
        group.parent.result = "Delivery declined by the human"
        return self.api.upsert_task(group.parent)

    def finish_after_approval(self, approved: bool) -> Task:
        """Close this parent only after successful stages and explicit approval."""
        self._writable_room()
        if approved is not True:
            raise DispatchError("Delivery requires explicit boolean approval")
        group = self.snapshot()
        if group.parent.status != "running":
            raise DispatchError("The plan is not running")
        if any(task.status != "done" for task in group.children):
            raise DispatchError("All three worker tasks must be done before delivery")
        group.parent.status = "done"
        group.parent.result = "All stages completed; delivery approved"
        return self.api.upsert_task(group.parent)

    def _writable_room(self) -> Any:
        room = self.api.get_room(self.room_id)
        if room.kind != "group":
            raise DispatchError("Group task dispatch requires a group room")
        if room.pause is not None or room.status == "paused":
            question = room.pause.question if room.pause is not None else "Room is paused"
            raise RoomPaused(question)
        if room.status != "active":
            raise DispatchError("The room must be active")
        for agent_id in (PLANNER, *WORKERS):
            if room.member_by_id(agent_id) is None:
                raise DispatchError(f"Missing group member: {agent_id}")
        return room

    def _new_task(
        self, goal: str, assignee: str, parent_id: str | None, status: str
    ) -> Task:
        return Task(
            id="",
            room_id=self.room_id,
            parent_id=parent_id,
            title=goal[:80],
            goal=goal,
            assignee=assignee,
            status=status,
            created_by=PLANNER,
            result=None,
            created_at="",
            updated_at="",
        )

    @staticmethod
    def _index(group: TaskGroup, task_id: str) -> int:
        for index, task in enumerate(group.children):
            if task.id == task_id:
                return index
        raise DispatchError("The task is not a worker task in this plan")

    @staticmethod
    def _require_text(value: str, label: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise DispatchError(f"{label} must be non-empty text")

