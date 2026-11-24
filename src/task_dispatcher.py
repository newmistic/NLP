"""Schedule the stages of a group plan using its declared dependencies."""

from __future__ import annotations

import json
import re
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from graphlib import CycleError, TopologicalSorter
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.models import CONTENT_LIMIT, InvalidRoom, Room, RoomPaused, Task
from src.agents import load_profile
from src.qa_feedback import QA_STRATEGIES, plan_qa_timing


PLANNER = "agent:planner"
WORKERS = ("agent:researcher", "agent:coder", "agent:reviewer")
_REVIEW_ROLES = {"agent:reviewer", "agent:qa", "agent:fact_checker", "agent:risk"}
_STAGE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_GRAPH_TASK_ID = re.compile(r"task_[0-9a-f]{32}\Z")
_locks_guard = threading.Lock()
_room_locks: dict[str, threading.RLock] = {}


class DispatchError(InvalidRoom):
    """The requested operation conflicts with the current group task state."""


@dataclass(frozen=True)
class Stage:
    id: str
    assignee: str
    goal: str
    depends_on: tuple[str, ...]
    kind: str
    revises: str | None = None
    reuse_delivery: bool = False
    produces_artifact: bool | None = None


@dataclass(frozen=True)
class TaskGroup:
    parent: Task
    children: tuple[Task, ...]
    stages: tuple[Stage, ...]
    legacy: bool
    qa_eligible: bool = False
    qa_precheck_stage_id: str | None = None

    def stages_by_task(self) -> dict[str, Stage]:
        return {task.id: stage for task, stage in zip(self.children, self.stages)}

    @property
    def research(self) -> Task:
        """Original research slot for callers using the legacy plan schema."""
        if not self.legacy:
            raise DispatchError("This plan has no fixed research stage")
        return self.children[0]

    @property
    def code(self) -> Task:
        """Original code slot for callers using the legacy plan schema."""
        if not self.legacy:
            raise DispatchError("This plan has no fixed code stage")
        return self.children[1]

    @property
    def review(self) -> Task:
        """Return a review for the existing terminal experience writer."""
        reviewed = [task for task, stage in zip(self.children, self.stages) if stage.kind == "review"]
        for status in ("failed", "done"):
            for task in reversed(reviewed):
                if task.status == status:
                    return task
        return reviewed[-1]


def _require_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DispatchError(f"{label} must be non-empty text")
    return value.strip()


def _require_goal(value: Any, label: str) -> str:
    goal = _require_text(value, label)
    if len(goal) > CONTENT_LIMIT:
        raise DispatchError(f"{label} exceeds {CONTENT_LIMIT} characters")
    return goal


def coordinator_for(room: Room, requested: str | None = None) -> str:
    agents = [member.id for member in room.members if member.kind == "agent"]
    if not agents:
        raise DispatchError("The group has no agents")
    if requested is None:
        return PLANNER if PLANNER in agents else agents[0]
    if requested not in agents:
        raise DispatchError("The coordinator must be an agent in this group")
    return requested


def _legacy_stages(research: str, code: str, review: str) -> tuple[Stage, ...]:
    return (
        Stage("research", WORKERS[0], research, (), "work"),
        Stage("code", WORKERS[1], code, ("research",), "work"),
        Stage("review", WORKERS[2], review, ("research", "code"), "review", revises="code"),
    )


def normalize_model_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Repair model omissions without changing explicit stage kinds or edges."""
    raw = plan.get("stages")
    if not isinstance(raw, list) or not all(isinstance(stage, dict) for stage in raw):
        return plan
    stage_ids = {stage["id"] for stage in raw if isinstance(stage.get("id"), str)}

    def normalized_dependencies(value: Any) -> Any:
        if isinstance(value, str) and value in stage_ids:
            return [value]
        if isinstance(value, list) and all(isinstance(key, str) and key in stage_ids for key in value):
            return list(dict.fromkeys(value))
        return value

    stages = []
    for index, stage in enumerate(raw):
        values = [normalized_dependencies(stage[key]) for key in
                  ("depends_on", "dependsOn", "dependencies", "prerequisites")
                  if stage.get(key) is not None]
        if values and any(value != values[0] for value in values[1:]):
            raise DispatchError(f"Stage {stage.get('id')} supplies conflicting dependency fields")
        # The planning protocol starts with a root. Later omissions can alter job order,
        # so leave them invalid for the coordinator to correct.
        dependencies = values[0] if values else ([] if index == 0 else None)
        normalized = {**stage, "depends_on": dependencies}
        if normalized.get("kind") is None:
            revises = stage.get("revises")
            if isinstance(revises, str) and revises in stage_ids:
                normalized["kind"] = "review"
            else:
                assigned = stage.get("assignee")
                # An established reviewer checks an upstream result. A root QA
                # task can instead prepare checks for the implementation.
                checks_upstream = (isinstance(assigned, str) and assigned in _REVIEW_ROLES
                                   and bool(dependencies) and stage.get("produces_artifact") is not True)
                normalized["kind"] = "review" if checks_upstream else "work"
        stages.append(normalized)
    return {**plan, "stages": stages}


def _parse_stages(raw: Any, room: Room) -> tuple[Stage, ...]:
    if not isinstance(raw, list) or not raw:
        raise DispatchError("A plan needs a non-empty stages list")
    agents = {member.id for member in room.members if member.kind == "agent"}
    stages = {}
    for item in raw:
        if not isinstance(item, Mapping):
            raise DispatchError("Each stage must be an object")
        stage_id = item.get("id")
        if not isinstance(stage_id, str) or not _STAGE_ID.fullmatch(stage_id):
            raise DispatchError("Stage id must be a short identifier")
        if stage_id in stages:
            raise DispatchError(f"Duplicate stage id: {stage_id}")
        assignee = item.get("assignee")
        if not isinstance(assignee, str) or assignee not in agents:
            raise DispatchError(f"Stage {stage_id} must be assigned to an agent in this group")
        required = item.get('requires_tools', [])
        if not isinstance(required, list) or any(not isinstance(tool, str) for tool in required):
            raise DispatchError(f'Stage {stage_id} requires_tools must be a list of tool names')
        missing = set(required) - set(load_profile(assignee).tools) if required else set()
        if missing:
            raise DispatchError(f'Stage {stage_id}: {assignee} lacks required tools {sorted(missing)}; '
                                'assign a capable member or add an upstream evidence stage')
        goal = _require_goal(item.get("goal"), f"Stage {stage_id} goal")
        depends_on = item.get("depends_on")
        if (not isinstance(depends_on, list)
                or any(not isinstance(key, str) for key in depends_on)
                or len(depends_on) != len(set(depends_on))):
            raise DispatchError(f"Stage {stage_id} needs a depends_on list without duplicate ids")
        kind = item.get("kind")
        if kind not in ("work", "review"):
            raise DispatchError(f"Stage {stage_id} kind must be work or review")
        revises = item.get("revises")
        if revises is not None and (kind != "review" or not isinstance(revises, str)):
            raise DispatchError(f"Only a review can name one revision target: {stage_id}")
        reuse_delivery = item.get("reuse_delivery", False)
        if type(reuse_delivery) is not bool:
            raise DispatchError(f"Stage {stage_id} reuse_delivery must be a boolean")
        produces_artifact = item.get("produces_artifact")
        if produces_artifact is not None and type(produces_artifact) is not bool:
            raise DispatchError(f"Stage {stage_id} produces_artifact must be a boolean")
        if kind == "review" and produces_artifact:
            raise DispatchError(f"Review {stage_id} cannot be the implementation stage")
        stages[stage_id] = Stage(stage_id, assignee, goal, tuple(depends_on), kind, revises,
                                 reuse_delivery, produces_artifact)

    dependencies = {key: stage.depends_on for key, stage in stages.items()}
    for key, sources in dependencies.items():
        for source in sources:
            if source not in stages:
                raise DispatchError(f"Stage {key} depends on unknown stage {source}")
    try:
        tuple(TopologicalSorter(dependencies).static_order())
    except CycleError as exc:
        raise DispatchError("Stage dependencies contain a cycle") from exc
    if not any(stage.kind == "review" for stage in stages.values()):
        raise DispatchError("Include a review stage to verify the requested result")
    for stage in stages.values():
        if stage.revises is None:
            continue
        if (stage.revises not in stages
                or stages[stage.revises].kind != "work"
                or stage.id not in _descendants(stage.revises, tuple(stages.values()))):
            raise DispatchError(f"Review {stage.id} can revise only a work stage it depends on")
    return tuple(stages.values())


def _descendants(stage_id: str, stages: tuple[Stage, ...]) -> set[str]:
    children = {stage.id: [] for stage in stages}
    for stage in stages:
        for dependency in stage.depends_on:
            children[dependency].append(stage.id)
    reachable = set()
    remaining = list(children[stage_id])
    while remaining:
        child = remaining.pop()
        if child not in reachable:
            reachable.add(child)
            remaining.extend(children[child])
    return reachable


def _configure_artifact_stages(
    stages: tuple[Stage, ...], file_capable: frozenset[str], *, reuse_delivery: bool,
) -> tuple[Stage, ...]:
    """Bind artifact requirements to reviewed work rather than to a role or stage name."""
    eligible = {stage.id for stage in stages if stage.kind == "work"
                and stage.assignee in file_capable and stage.produces_artifact is not False}
    declared = {stage.id for stage in stages if stage.produces_artifact}
    if declared - eligible:
        raise DispatchError("Assign artifact-producing work to agents with file-writing tools")
    descendants = {stage_id: _descendants(stage_id, stages) for stage_id in eligible}
    required = set()
    reviews = [stage for stage in stages if stage.kind == "review"]
    for review in reviews:
        upstream = {stage_id for stage_id, reachable in descendants.items() if review.id in reachable}
        if upstream & declared:
            required.update(upstream & declared)
        elif review.revises in upstream:
            required.add(review.revises)
        else:
            required.update(stage_id for stage_id in upstream if not upstream & descendants[stage_id])
    # Packaging can create documentation or release files after verification.
    # Those stages cannot replace the primary artifact that the review depends on.
    ancillary = set()
    for review in reviews:
        if any(review.id in descendants[stage_id] for stage_id in required):
            ancillary.update(_descendants(review.id, stages))
    if declared - required - ancillary:
        raise DispatchError("Include each artifact-producing stage among a review's prerequisites")
    if not required:
        raise DispatchError("Include a review depending on work by an agent with file-writing tools")
    carryover = set()
    if reuse_delivery:
        # A required producer may rely on a separate inspection or preparation
        # stage. Its work prerequisites need the same approved inputs as the producer.
        carryover = required | {stage.id for stage in stages if stage.kind == "work"
                                and required & _descendants(stage.id, stages)}
    # If an independent reviewer depends on exactly one producer, there is an
    # unambiguous work stage to revise when the review fails.
    by_id = {stage.id: stage for stage in stages}
    configured = []
    for stage in stages:
        revises = stage.revises
        if stage.kind == "review" and revises is None:
            targets = [key for key in required if stage.id in descendants[key]
                       and stage.assignee != by_id[key].assignee]
            if len(targets) == 1:
                revises = targets[0]
        produces_artifact = stage.id in required
        configured.append(replace(stage, produces_artifact=produces_artifact, revises=revises,
                                  reuse_delivery=stage.reuse_delivery or stage.id in carryover))
    return tuple(configured)


class TaskDispatcher:
    """Create a plan and dispatch one ready stage at a time for its room."""

    def __init__(self, room_id: str, *, backend: Any = None) -> None:
        if backend is None:
            from src.session import api as backend

        self.room_id = room_id
        self.api = backend
        self._parent_id: str | None = None
        with _locks_guard:
            self._lock = _room_locks.setdefault(room_id, threading.RLock())

    @classmethod
    def load(cls, room_id: str, parent_id: str, *, backend: Any = None) -> TaskDispatcher:
        """Reopen a plan without creating or delegating again."""
        dispatcher = cls(room_id, backend=backend)
        dispatcher._parent_id = parent_id
        dispatcher.snapshot()
        return dispatcher

    def create(
        self, plan: Mapping[str, Any], *, coordinator_id: str | None = None, qa_strategy: str | None = None,
        artifact_producers: frozenset[str] | None = None, reuse_delivery: bool = False,
    ) -> TaskGroup:
        with self._lock:
            if self._parent_id is not None:
                raise DispatchError("This dispatcher is already bound to a plan")
            room = self._writable_room()
            if not isinstance(plan, Mapping) or plan.get("type", "plan") != "plan":
                raise DispatchError("Expected a plan action")
            summary = _require_goal(plan.get("summary"), "Planner field 'summary'")
            coordinator = coordinator_for(room, coordinator_id)
            legacy = "stages" not in plan
            if qa_strategy is not None and qa_strategy not in QA_STRATEGIES:
                raise DispatchError("QA timing must be early or standard")
            qa_eligible, qa_precheck_id = False, None
            if legacy:
                if coordinator != PLANNER or any(room.member_by_id(agent) is None for agent in WORKERS):
                    raise DispatchError("The legacy plan requires Planner, Researcher, Coder, and Reviewer")
                research = _require_text(plan.get("research"), "Planner field 'research'")
                code = _require_text(plan.get("code"), "Planner field 'code'")
                review = _require_text(
                    plan.get("review", f"Verify the implementation against: {code}"),
                    "Planner field 'review'",
                )
                stages = _legacy_stages(research, code, review)
            else:
                stages = _parse_stages(plan["stages"], room)
                if artifact_producers is not None:
                    stages = _configure_artifact_stages(stages, artifact_producers, reuse_delivery=reuse_delivery)
                elif reuse_delivery:
                    stages = tuple(replace(stage, reuse_delivery=True) if stage.produces_artifact else stage
                                   for stage in stages)
                if qa_strategy is not None:
                    stages, qa_eligible, qa_precheck_id = plan_qa_timing(stages, qa_strategy)

            parent = self._new_task(summary, coordinator, coordinator, None, "running", legacy)
            if not legacy:
                children = tuple(self._new_task(stage.goal, stage.assignee, coordinator, parent.id, "pending", False)
                                 for stage in stages)
                self._store_graph(parent, children, stages, qa_eligible=qa_eligible, qa_precheck_id=qa_precheck_id)
            parent = self.api.upsert_task(parent)
            self._parent_id = parent.id
            if legacy:
                children = tuple(self._new_task(stage.goal, stage.assignee, coordinator, parent.id, "pending", True)
                                 for stage in stages)
            children = tuple(self.api.upsert_task(task) for task in children)
            sender = room.member_by_id(coordinator)
            for task in children:
                member = room.member_by_id(task.assignee)
                self.api.post_message(
                    self.room_id, sender, "delegation", f"{member.name}: {task.goal}", task_id=task.id,
                )
            return TaskGroup(parent, children, stages, legacy, qa_eligible, qa_precheck_id)

    def snapshot(self) -> TaskGroup:
        """Read fresh Session task states and join them with the plan definition."""
        with self._lock:
            if not self._parent_id:
                raise DispatchError("Create or load a plan before dispatching")
            room = self.api.get_room(self.room_id)
            tasks = self.api.list_tasks(self.room_id)
            root = next((task for task in tasks if task.id == self._parent_id), None)
            if root is None or root.parent_id is not None or root.room_id != self.room_id:
                raise DispatchError("The parent task does not exist in this room")
            if not isinstance(root.assignee, str):
                raise DispatchError("The parent task must belong to an agent in this group")
            coordinator_for(room, root.assignee)
            children = {task.id: task for task in tasks
                        if task.parent_id == root.id and task.room_id == self.room_id}
            if _GRAPH_TASK_ID.fullmatch(root.id):
                return self._load_graph(root, children, room)
            if any(room.member_by_id(agent) is None for agent in WORKERS):
                raise DispatchError("A legacy worker is no longer in this group")
            return self._legacy_group(root, children)

    def _legacy_group(self, parent: Task, children: Mapping[str, Task]) -> TaskGroup:
        by_agent = {task.assignee: task for task in children.values()}
        if parent.assignee != PLANNER or len(children) != 3 or set(by_agent) != set(WORKERS):
            raise DispatchError("The legacy plan does not contain its expected roles")
        ordered = tuple(by_agent[agent_id] for agent_id in WORKERS)
        return TaskGroup(parent, ordered, _legacy_stages(*(task.goal for task in ordered)), True)

    def next_task(self) -> Task | None:
        """Return the first ready stage in plan order, preserving serial execution."""
        self._writable_room()
        group = self.snapshot()
        if group.parent.status != "running" or any(task.status in ("running", "blocked") for task in group.children):
            return None
        done = {stage.id for task, stage in zip(group.children, group.stages) if task.status == "done"}
        return next((task for task, stage in zip(group.children, group.stages)
                     if task.status == "pending" and all(key in done for key in stage.depends_on)), None)

    def start_next(self) -> Task | None:
        with self._lock:
            task = self.next_task()
            if task is not None:
                task.status = "running"
                return self.api.upsert_task(task)
            return None

    def stage_for(self, task_id: str) -> Stage:
        group = self.snapshot()
        return group.stages[self._index(group, task_id)]

    def inputs_for(self, task_id: str) -> tuple[Task, ...]:
        """Return completed prerequisite tasks in the declared dependency order."""
        group = self.snapshot()
        stage = group.stages[self._index(group, task_id)]
        by_stage = {entry.id: task for task, entry in zip(group.children, group.stages)}
        upstream = tuple(by_stage[key] for key in stage.depends_on)
        if any(task.status != "done" for task in upstream):
            raise DispatchError("Upstream tasks have not finished")
        return upstream

    def complete(self, task_id: str, result: str) -> Task:
        with self._lock:
            self._writable_room()
            _, task = self._running_task(task_id)
            task.result = _require_text(result, "Task result")
            task.status = "done"
            return self.api.upsert_task(task)

    def fail(self, task_id: str, reason: str) -> Task:
        with self._lock:
            self._writable_room()
            group, task = self._running_task(task_id)
            reason = _require_text(reason, "Failure reason")
            stage_id = group.stages_by_task()[task_id].id
            affected = _descendants(stage_id, group.stages)
            task.status, task.result = "failed", reason
            failed = self.api.upsert_task(task)
            for other, stage in zip(group.children, group.stages):
                if other.status == "pending":
                    other.status = "blocked"
                    other.result = (f"Dependency {task.id} failed: {reason}" if stage.id in affected
                                    else "Plan terminated before this stage began")
                    self.api.upsert_task(other)
            group.parent.status = "failed"
            group.parent.result = f"{task.assignee} failed: {reason}"
            self.api.upsert_task(group.parent)
            return failed

    def run_next(self, execute: Callable[[Task, tuple[Task, ...]], str]) -> Task | None:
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

    def fail_goal(self, reason: str) -> Task:
        """Record a failed plan-level acceptance check after its stages finish."""
        with self._lock:
            self._writable_room()
            group = self.snapshot()
            self._require_delivery_ready(group)
            group.parent.result = _require_text(reason, "Failure reason")
            group.parent.status = "failed"
            return self.api.upsert_task(group.parent)

    def block(self, task_id: str, reason: str) -> Task:
        with self._lock:
            _, task = self._running_task(task_id)
            task.result = _require_text(reason, "Blocking reason")
            task.status = "blocked"
            return self.api.upsert_task(task)

    def resume_task(self, task_id: str) -> Task:
        with self._lock:
            self._writable_room()
            group = self.snapshot()
            task = group.children[self._index(group, task_id)]
            if task.status != "blocked" or group.parent.status != "running":
                raise DispatchError("Only a blocked task in an active plan can resume")
            self.inputs_for(task_id)
            task.status, task.result = "pending", None
            return self.api.upsert_task(task)

    def revision_target(self, review_task_id: str) -> Task | None:
        group = self.snapshot()
        stage = group.stages[self._index(group, review_task_id)]
        return next((task for task, candidate in zip(group.children, group.stages)
                     if candidate.id == stage.revises), None)

    def request_revision(self, task_id: str, reason: str, *, target_id: str | None = None) -> TaskGroup:
        """Reopen the named work stage and invalidate completed dependent results."""
        with self._lock:
            self._writable_room()
            group, task = self._running_task(task_id)
            stages = group.stages_by_task()
            target = (next((item for item in group.children if item.id == target_id), None)
                      if target_id else self.revision_target(task_id))
            if target is None or target.status != "done":
                raise DispatchError("The running review has no completed work stage to revise")
            target_stage = stages[target.id]
            if target_stage.kind != 'work' or stages[task_id].id not in _descendants(target_stage.id, group.stages):
                raise DispatchError('A revision target must be an upstream work stage of this review')
            reason = _require_text(reason, "Revision reason")
            target_id = stages[target.id].id
            affected = _descendants(target_id, group.stages) | {target_id}
            for other in group.children:
                if stages[other.id].id in affected and other.status != "pending":
                    other.status = "pending"
                    other.result = reason if other.id == task.id else None
                    self.api.upsert_task(other)
            return self.snapshot()

    def retry_failed_review(self, task_id: str, reason: str, *, target_id: str | None = None) -> TaskGroup:
        """Reopen a failed review only when a human requests another revision."""
        with self._lock:
            self._writable_room()
            group = self.snapshot()
            task = group.children[self._index(group, task_id)]
            stage = self.stage_for(task_id)
            target = (next((item for item in group.children if item.id == target_id), None)
                      if target_id else self.revision_target(task_id))
            target_stage = self.stage_for(target.id) if target is not None else None
            affected = _descendants(target_stage.id, group.stages) if target_stage else set()
            if (group.parent.status != 'failed' or task.status != 'failed' or stage.kind != 'review'
                    or target is None or target.status != 'done'
                    or target_stage.kind != 'work' or stage.id not in affected
                    or any(other.status == 'failed' and self.stage_for(other.id).id not in affected
                           for other in group.children)):
                raise DispatchError('Only a failed review with a completed revision target can retry')
            reason = _require_text(reason, 'Human revision request')
            group.parent.status, group.parent.result = 'running', 'Human requested another revision'
            self.api.upsert_task(group.parent)
            task.status = 'running'
            self.api.upsert_task(task)
            return self.request_revision(task_id, reason, target_id=target_id)

    def retry_failed_work(self, task_id: str, reason: str) -> TaskGroup:
        """Retry one failed work stage after explicit human feedback, preserving its goal."""
        with self._lock:
            self._writable_room()
            group = self.snapshot()
            task = group.children[self._index(group, task_id)]
            stage = self.stage_for(task_id)
            affected = _descendants(stage.id, group.stages) | {stage.id}
            if (group.parent.status != 'failed' or task.status != 'failed' or stage.kind != 'work'
                    or any(other.status == 'failed' and self.stage_for(other.id).id not in affected
                           for other in group.children)):
                raise DispatchError('Only the failed work branch can retry')
            self.inputs_for(task_id)
            reason = _require_text(reason, 'Human retry request')
            group.parent.status, group.parent.result = 'running', reason
            self.api.upsert_task(group.parent)
            for other in group.children:
                if self.stage_for(other.id).id in affected:
                    other.status, other.result = 'pending', None
                    self.api.upsert_task(other)
            return self.snapshot()

    def continue_with(self, instruction: str, assignee: str, reviewer: str | None, *,
                      produces_artifact: bool | None = None) -> TaskGroup:
        """Add a follow-up to the open plan. The same parent task stays running."""
        with self._lock:
            self._writable_room()
            group = self.snapshot()
            if group.legacy or group.parent.status != "running":
                raise DispatchError("Only an active plan can continue")
            instruction = _require_text(instruction, "Follow-up")
            for task in group.children:
                if task.status == "blocked":
                    task.status = "failed"
                    task.result = task.result or "Left unfinished"
                    self.api.upsert_task(task)
            group = self.snapshot()
            done = [stage for task, stage in zip(group.children, group.stages) if task.status == "done"]
            depends = (done[-1].id,) if done else ()
            work_id = f"follow{uuid.uuid4().hex[:8]}"
            added = [Stage(work_id, assignee, instruction, depends, "work", produces_artifact=produces_artifact)]
            if reviewer and reviewer != assignee:
                review_id = f"check{uuid.uuid4().hex[:8]}"
                added.append(Stage(
                    review_id, reviewer, f"Check this follow-up and say whether it passes.\n{instruction}",
                    (work_id,), "review", work_id,
                ))
            room = self.api.get_room(self.room_id)
            children = list(group.children)
            stages = list(group.stages)
            sender = room.member_by_id(group.parent.assignee)
            for stage in added:
                task = self.api.upsert_task(self._new_task(
                    stage.goal, stage.assignee, group.parent.assignee, group.parent.id, "pending", False,
                ))
                children.append(task)
                stages.append(stage)
                member = room.member_by_id(stage.assignee)
                self.api.post_message(
                    self.room_id, sender, "delegation", f"{member.name}: {task.goal}", task_id=task.id,
                )
            self._store_graph(
                group.parent, tuple(children), tuple(stages),
                qa_eligible=group.qa_eligible, qa_precheck_id=group.qa_precheck_stage_id,
            )
            return self.snapshot()

    def decline_delivery(self) -> Task:
        with self._lock:
            self._writable_room()
            group = self.snapshot()
            if group.parent.status == "failed":
                return group.parent
            self._require_delivery_ready(group)
            group.parent.status = "blocked"
            group.parent.result = "Delivery declined by the human"
            return self.api.upsert_task(group.parent)

    def abandon(self) -> None:
        """Close an interrupted plan superseded by a different request."""
        with self._lock:
            self._writable_room()
            group = self.snapshot()
            if group.parent.status != "running":
                return
            reason = "Superseded by a new human request"
            for task in group.children:
                if task.status in ("pending", "running", "blocked"):
                    task.status, task.result = "blocked", reason
                    self.api.upsert_task(task)
            group.parent.status, group.parent.result = "blocked", reason
            self.api.upsert_task(group.parent)

    def finish_after_approval(self, approved: bool) -> Task:
        with self._lock:
            self._writable_room()
            if approved is not True:
                raise DispatchError("Delivery requires explicit boolean approval")
            group = self.snapshot()
            self._require_delivery_ready(group)
            group.parent.status = "done"
            group.parent.result = "All stages completed; delivery approved"
            return self.api.upsert_task(group.parent)

    @staticmethod
    def _require_delivery_ready(group: TaskGroup) -> None:
        if group.parent.status != "running" or any(task.status != "done" for task in group.children):
            raise DispatchError("All stages in an active plan must finish before delivery")

    def _writable_room(self) -> Room:
        room = self.api.get_room(self.room_id)
        if room.kind != "group":
            raise DispatchError("Group task dispatch requires a group room")
        if room.pause is not None or room.status == "paused":
            raise RoomPaused(room.pause.question if room.pause is not None else "Room is paused")
        if room.status != "active":
            raise DispatchError("The room must be active")
        return room

    def _new_task(
        self, goal: str, assignee: str, coordinator: str, parent_id: str | None,
        status: str, legacy: bool,
    ) -> Task:
        return Task(
            id="" if legacy else f"task_{uuid.uuid4().hex}",
            room_id=self.room_id, parent_id=parent_id, title=goal[:80], goal=goal,
            assignee=assignee, status=status, created_by=coordinator, result=None,
            created_at="", updated_at="",
        )

    def _graph_path(self, parent_id: str) -> Path:
        # Session metadata is ignored via the existing data/rooms rule. Hash room
        # identity so the sidecar path cannot be influenced by a room display name.
        key = sha256(f"{self.room_id}\0{parent_id}".encode("utf-8")).hexdigest()
        try:
            root = self.api.store.data_root()
        except AttributeError as exc:
            raise DispatchError("This session backend cannot persist a stage plan") from exc
        return Path(root) / "_dispatch" / f"{key}.json"

    def _store_graph(
        self, parent: Task, children: tuple[Task, ...], stages: tuple[Stage, ...], *,
        qa_eligible: bool, qa_precheck_id: str | None,
    ) -> None:
        path = self._graph_path(parent.id)
        payload = {
            "version": 1, "room_id": self.room_id, "parent_id": parent.id, "coordinator_id": parent.assignee,
            "stages": [{**asdict(stage), "task_id": task.id} for task, stage in zip(children, stages)],
        }
        if qa_eligible:
            payload.update(qa_eligible=True, qa_precheck_stage_id=qa_precheck_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def _load_graph(self, parent: Task, children: Mapping[str, Task], room: Room) -> TaskGroup:
        path = self._graph_path(parent.id)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            raise DispatchError("Could not read the stored stage plan") from exc
        if (not isinstance(data, dict) or data.get("version") != 1
                or data.get("room_id") != self.room_id or data.get("parent_id") != parent.id
                or data.get("coordinator_id") != parent.assignee):
            raise DispatchError("The stored stage plan does not match this parent and room")
        raw = data.get("stages")
        stages = _parse_stages(raw, room)
        task_ids = [entry.get("task_id") for entry in raw]
        if (any(not isinstance(task_id, str) for task_id in task_ids)
                or len(set(task_ids)) != len(task_ids) or set(task_ids) != set(children)):
            raise DispatchError("The stored stage plan does not match its task records")
        ordered = tuple(children[task_id] for task_id in task_ids)
        if any(task.assignee != stage.assignee or task.goal != stage.goal
               for task, stage in zip(ordered, stages)):
            raise DispatchError("A stored task no longer matches its planned stage")
        qa_eligible = data.get("qa_eligible", False)
        qa_precheck_id = data.get("qa_precheck_stage_id")
        if type(qa_eligible) is not bool or (
            qa_precheck_id is not None
            and (not qa_eligible or not any(stage.id == qa_precheck_id and stage.kind == "work" for stage in stages))
        ):
            raise DispatchError("The saved QA timing does not match the plan")
        return TaskGroup(parent, ordered, stages, False, qa_eligible, qa_precheck_id)

    def _running_task(self, task_id: str) -> tuple[TaskGroup, Task]:
        group = self.snapshot()
        task = group.children[self._index(group, task_id)]
        if group.parent.status != "running" or task.status != "running":
            raise DispatchError("Only a running task in an active plan can change state")
        return group, task

    @staticmethod
    def _index(group: TaskGroup, task_id: str) -> int:
        for index, task in enumerate(group.children):
            if task.id == task_id:
                return index
        raise DispatchError("The task is not a worker task in this plan")
