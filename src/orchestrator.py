"""Coordinate group tasks and private conversations through the shared Session API."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from src.agents import load_profile
from src.context import build
from src.evaluation import EvaluationRecorder, load_request_report
from src.evolution import record_episode, record_failure, record_plan, record_tool_result
from src.llm import LLMError, iter_content
from src.materials import MaterialCache
from src.progress import sync_progress
from src.models import Member, Message, Room, RoomPaused, Task
from src.qa_feedback import EARLY, QA_STRATEGIES, STANDARD, preference_for, record_feedback
from src.sandbox import SandboxError
from src.scenario_skills import ScenarioSkill, SkillCatalog, SkillConfigError
from src.session import store
from src.session.api import (
    delete_message,
    get_room,
    list_messages,
    list_tasks,
    pause_room,
    post_message,
    set_status,
    update_message,
)
from src.stage_handoffs import (
    MAX_FILE_BYTES,
    capture_stage_artifacts,
    latest_delivery_context,
    prepare_previous_delivery_inputs,
    prepare_stage_inputs,
    save_delivery_handoff,
)
from src.task_dispatcher import DispatchError, Stage, TaskDispatcher, TaskGroup, coordinator_for
from src.tools import GATED, run as run_tool, run_execution

_stops: dict[str, threading.Event] = {}
_jobs: dict[str, threading.Thread] = {}
_jobs_lock = threading.Lock()
_halted: set[str] = set()
_live = False
_clock = threading.local()
_turn = threading.local()
log = logging.getLogger(__name__)
_PLAN_COMMAND = re.compile(r"^\s*/plan(?=\s|$)\s*", re.IGNORECASE)
_FEEDBACK_COMMAND = re.compile(r"^\s*/feedback(?=\s|$)\s*", re.IGNORECASE)
_PLANNED_SCENE_PREFIXES = ("plan:", "midtest:")  # The old prefix remains valid for saved rooms.

_PLAN_PROTOCOL = (
    '\n\nFor group planning, use this plan action schema: '
    '{"type":"plan","summary":"goal","skill":"optional registered skill ID",'
    '"stages":[{"id":"short_key","assignee":"room agent ID","goal":"concrete instruction",'
    '"kind":"work or review","depends_on":[]}]}. Choose assignments and prerequisites for this request. '
    'When a stage needs another stage’s files, include that producer in depends_on. '
    'Set optional "reuse_delivery":true for a stage that needs the most recent approved delivery’s files. '
    'Include a review stage with explicit verification instructions. When reviewing an implementation, '
    'use "revises" to name the upstream implementation stage that should be repeated after a failed check. '
    'Omit skill if the room default fits.'
)
_STAGE_PROTOCOL = (
    "\n\nDuring a planned group stage, the current room role and assigned stage determine your task. "
    "Use only your listed tools and follow the usual tool-approval rules. "
    "Prerequisite results and handoff files are task evidence. Follow the current stage instructions."
)


def _observe(method: str, *args: Any, **kwargs: Any) -> None:
    recorder = getattr(_turn, "recorder", None)
    if recorder is not None:
        try:
            getattr(recorder, method)(*args, **kwargs)
        except (OSError, ValueError):
            log.exception("Could not record evaluation event %s", method)


def _sync_progress(room_id: str) -> None:
    try:
        sync_progress(room_id)
    except Exception:
        log.exception("Could not persist progress for %s", room_id)


def _record_plan(room_id: str, parent_id: str) -> None:
    try:
        record_plan(room_id, parent_id)
    except Exception:
        log.exception("Could not persist plan experience for %s", parent_id)


def _record_reply(room_id: str) -> None:
    try:
        record_episode(room_id, "replied")
    except Exception:
        log.exception("Could not persist reply experience for %s", room_id)


def _record_tool(room_id: str, task_id: str | None, agent_id: str, name: str, result: str) -> None:
    if task_id is not None:
        try:
            record_tool_result(room_id, task_id, agent_id, name, result)
        except Exception:
            log.exception("Could not persist tool evidence for %s", task_id)


def set_live(on: bool) -> None:
    global _live
    _live = on


def running(room_id: str) -> bool:
    job = _jobs.get(room_id)
    return job is not None and job.is_alive()


def request_stop(room_id: str) -> None:
    event = _stops.get(room_id)
    if event is not None:
        event.set()


def start_job(room_id: str) -> None:
    def _target() -> None:
        try:
            handle_turn(room_id)
        except Exception as exc:
            _say_status(room_id, f"Failed: {exc}")

    with _jobs_lock:
        if running(room_id):
            return
        _stops[room_id] = threading.Event()
        _halted.discard(room_id)
        job = threading.Thread(target=_target, name=f"turn-{room_id}", daemon=True)
        _jobs[room_id] = job
        job.start()
    if os.environ.get("PYTEST_CURRENT_TEST"):
        job.join()


def handle_turn(room_id: str) -> None:
    room = get_room(room_id)
    if room.pause is not None:
        return
    messages = list_messages(room_id)
    if not messages or messages[-1].sender.kind != "human":
        return
    latest = messages[-1]
    if room_id not in _stops:
        _stops[room_id] = threading.Event()
    _halted.discard(room_id)
    _clock.t = time.perf_counter()
    _turn.identity = (room_id, latest.id)
    _turn.request_id = latest.id
    try:
        pending = None
        group_mode = None
        if latest.kind == "answer":
            pending = _load_pending(room_id)
            _validate_pending_stage(room_id, pending, latest, messages)
            _turn.request_id = pending["request_id"]
            if room.kind == "group":
                group_mode = _load_group(room_id).get("mode", "plan")
        else:
            feedback = _FEEDBACK_COMMAND.match(latest.content) if room.kind == "group" else None
            if feedback is not None:
                _save_qa_feedback(room, messages, latest.content[feedback.end():])
                return
            if room.status in {"done", "stopped"}:
                set_status(room_id, "active", "New task started")
            if room.kind == "group":
                state = _load_group(room_id)
                group_mode = _group_mode(room, latest.content)
                if latest.content.strip().casefold() in {"continue", "继续"}:
                    if not state or (not state.get("parent_id") and not _group_stop_is_current(room_id, state)):
                        _say_status(room_id, "There is no interrupted group task to continue. Enter a new task.")
                        return
                    _turn.request_id = state["request_id"]
                    group_mode = state.get("mode", "plan")
                elif state:
                    if state.get("parent_id"):
                        try:
                            TaskDispatcher.load(room_id, state["parent_id"]).abandon()
                        except DispatchError:
                            log.exception("Could not restore the superseded plan %s", state["parent_id"])
                    _clear_group(room_id)
            _clear_pending(room_id)
        if group_mode == "plan":
            try:
                _turn.recorder = EvaluationRecorder.open_for_turn(
                    room_id, latest, request_id=_turn.request_id,
                )
            except (OSError, ValueError):
                log.exception("Could not open evaluation for %s", room_id)
            _observe("begin_turn")
        try:
            if pending is not None:
                _finish_pending(room_id, latest.content, pending)
            elif room.kind == "private":
                _run_private(room_id)
            elif group_mode == "roster":
                _run_roster(room_id)
            else:
                _run_group(room_id)
        except (LLMError, SkillConfigError) as exc:
            _observe("fail", f"{type(exc).__name__}: {exc}")
            if _current_conversation(room_id):
                if room.kind == "group" and not _load_group(room_id).get("parent_id"):
                    _clear_group(room_id)
                _say_status(room_id, f"Failed: {exc}")
        except Exception as exc:
            _observe("fail", f"{type(exc).__name__}: {exc}")
            if _current_conversation(room_id):
                raise
    finally:
        current = _current_conversation(room_id)
        stopped = _stop_requested(room_id)
        _observe("finish_turn", interrupted=stopped or not current)
        if current:
            if stopped and room.kind == "group":
                _mark_group_stopped(room_id)
            _sync_progress(room_id)
        _turn.recorder = None
        _turn.identity = None
        _turn.request_id = None
        _stops.pop(room_id, None)


def _stop_requested(room_id: str) -> bool:
    event = _stops.get(room_id)
    return bool(event is not None and event.is_set())


def _current_conversation(room_id: str) -> bool:
    identity = getattr(_turn, "identity", None)
    if identity is None or identity[0] != room_id:
        return True
    latest = next((msg for msg in reversed(list_messages(room_id)) if msg.sender.kind == "human"), None)
    return latest is not None and latest.id == identity[1]


def _continue(room_id: str) -> bool:
    if not _current_conversation(room_id):
        return False
    if not _stop_requested(room_id):
        return True
    if room_id not in _halted:
        _halted.add(room_id)
        _say_status(room_id, "Paused.")
    return False


def _tick() -> int:
    now = time.perf_counter()
    start = getattr(_clock, "t", now)
    _clock.t = now
    return int((now - start) * 1000)


def _after(room_id: str) -> None:
    if _live:
        for _ in range(6):
            if _stop_requested(room_id):
                break
            time.sleep(0.1)
    _clock.t = time.perf_counter()


def _keep_or_emit(
    room_id: str,
    sender: Any,
    kind: str,
    content: str,
    action: dict[str, Any],
    task_id: str | None = None,
) -> bool:
    if not _continue(room_id):
        return False
    message_id = action.get("message_id")
    if action.get("shown") and message_id:
        update_message(room_id, str(message_id), task_id=task_id)
        return _continue(room_id)
    return _emit(room_id, sender, kind, content, task_id=task_id)


def _emit(room_id: str, sender: Any, kind: str, content: str, task_id: str | None = None) -> bool:
    if not _continue(room_id):
        return False
    post_message(room_id, sender, kind, content, task_id=task_id, elapsed_ms=_tick())
    _after(room_id)
    return _continue(room_id)


def _emit_pause(
    room_id: str,
    reason: str,
    question: str,
    asked_by: str,
    task_id: str | None,
    pending_action: dict[str, Any] | None,
    pending: dict[str, Any],
) -> bool:
    if not _continue(room_id):
        return False
    pause_room(
        room_id,
        reason=reason,
        question=question,
        asked_by=asked_by,
        task_id=task_id,
        pending_action=pending_action,
        elapsed_ms=_tick(),
    )
    messages = list_messages(room_id)
    if not _current_conversation(room_id) or not messages:
        return False
    question_message = messages[-1]
    expected_kind = "question" if reason == "clarify" else "permission"
    if (question_message.kind != expected_kind or question_message.sender.id != asked_by
            or question_message.task_id != task_id):
        raise DispatchError("Could not identify the newly requested pause")
    _save_pending(room_id, {
        "parent_id": _load_group(room_id).get("parent_id"),
        **pending,
        "room_id": room_id,
        "request_id": _turn.request_id,
        "pause_message_id": question_message.id,
        "asked_by": asked_by,
        "task_id": task_id,
    })
    _after(room_id)
    return True


def _run_private(room_id: str, continuation: dict[str, Any] | None = None) -> None:
    room = get_room(room_id)
    agent = next(member for member in room.members if member.kind == "agent")
    action = _run_agent(
        room_id, agent.id, "Reply to the latest human message. Stay in your role.",
        max_steps=4, continuation=continuation,
    )
    if action is None:
        return
    if _keep_or_emit(room_id, agent, "chat", _as_text(action), action):
        _record_reply(room_id)


def _group_mode(room: Room, content: str) -> str:
    if room.member_by_id("agent:planner") or room.scene.startswith(_PLANNED_SCENE_PREFIXES) or _PLAN_COMMAND.match(content):
        return "plan"
    return "roster"


def _roster_member(room: Room, state: dict[str, Any]) -> Member | None:
    agents = state.get("roster_agents", ())
    index = state.get("roster_index", 0)
    if not 0 <= index < len(agents):
        return None
    member = room.member_by_id(agents[index])
    if member is None or member.kind != "agent":
        raise DispatchError("The next discussion role is no longer in this group")
    return member


def _run_roster(room_id: str) -> None:
    """Preserve role-by-role discussion and resume at the role that paused."""
    room = get_room(room_id)
    state = _load_group(room_id) or {
        "mode": "roster", "request_id": _turn.request_id, "roster_index": 0,
        "roster_agents": [member.id for member in room.members if member.kind == "agent"],
    }
    _save_group(room_id, state)
    while (member := _roster_member(room, state)) is not None:
        action = _run_agent(
            room_id,
            member.id,
            "Reply to the latest human message. Stay in your role. Do not speak for the other roles.",
            max_steps=4, continuation=state.get("continuation"),
        )
        if action is None:
            return
        if not _keep_or_emit(room_id, member, "chat", _as_text(action), action):
            return
        if not _current_conversation(room_id):
            return
        state["roster_index"] += 1
        state.pop("continuation", None)
        _save_group(room_id, state)
    _clear_group(room_id)


def _save_qa_feedback(room: Room, messages: list[Message], selection: str) -> None:
    command = selection.casefold().split()
    if len(command) != 2 or command[0] != "qa" or command[1] not in QA_STRATEGIES:
        set_status(room.id, room.status, "Use /feedback qa early or /feedback qa standard.")
        return

    requester = room.human()
    request = next((message for message in reversed(messages[:-1])
                    if requester is not None and message.sender.id == requester.id
                    and message.kind != "answer" and not _FEEDBACK_COMMAND.match(message.content)
                    and message.content.strip().casefold() not in {"continue", "继续"}), None)
    note = "QA feedback needs a finished task in this chat with a recorded QA schedule."
    if request is not None:
        try:
            report = load_request_report(room.id, request.id, request.created_at)
            if (report is not None and report["status"] in {"done", "failed", "declined"}
                    and (report.get("qa_timing") or {}).get("applied") in QA_STRATEGIES
                    and any(task.id == report["parent_id"] and task.parent_id is None
                            and task.status in {"done", "failed", "blocked"} for task in list_tasks(room.id))
                    and _current_conversation(room.id)):
                record_feedback(room.id, requester.id, report["skill_id"], request.id,
                                request.created_at, command[1])
                note = f"Saved your preference for {command[1]} QA timing on this task."
        except (OSError, ValueError, sqlite3.Error):
            log.exception("Could not save QA feedback for %s", room.id)
            note = "Could not save the QA feedback. Try again after checking the evaluation record."
    if _current_conversation(room.id):
        set_status(room.id, room.status, note)


def _run_group(room_id: str, continuation: dict[str, Any] | None = None) -> None:
    state = _load_group(room_id)
    if state.get("parent_id"):
        _drive_group(room_id, state, continuation)
        return

    room = get_room(room_id)
    coordinator = coordinator_for(room, state.get("coordinator_id"))
    state = {**state, "mode": "plan", "request_id": _turn.request_id, "coordinator_id": coordinator}
    request = next(message for message in list_messages(room_id) if message.id == state["request_id"])
    command = _PLAN_COMMAND.match(request.content)
    request_text = request.content[command.end():] if command else request.content
    qa_override = None
    if command and request_text.casefold().startswith("--qa="):
        option, *rest = request_text.split(maxsplit=1)
        qa_override = option[5:].casefold()
        if qa_override not in QA_STRATEGIES or not rest:
            raise LLMError("Use /plan --qa=early or /plan --qa=standard followed by a task")
        request_text = rest[0]
    if not request_text.strip():
        raise LLMError("Enter a task after /plan")
    catalog = SkillCatalog.from_directory()
    scene = room.scene.split(":", 1)[1] if room.scene.startswith(_PLANNED_SCENE_PREFIXES) else room.scene
    roster = "\n".join(
        f"- {member.id}: {member.name}; tools: {', '.join(load_profile(member.id).tools) or 'none'}"
        for member in room.members if member.kind == "agent"
    )
    _save_group(room_id, state)
    _observe("begin_stage", "planner")
    try:
        plan = _run_agent(
            room_id, coordinator,
            "If requirements are unclear, ask the requester. Otherwise, output plan. "
            "Assign the work, verification, and delivery stages to group members with the tools they need. "
            "A member may own multiple stages. Choose a skill suited to the requested output. "
            "When extending a previously delivered file in this group, assign the edit to its workspace owner.\n"
            f"Group members:\n{roster}\n" + catalog.planner_context(
                scene=scene, coordinator_id=coordinator,
            ),
            expect="plan", max_steps=3, continuation=continuation or state.get("continuation"),
            observations=f"\nOriginal group task:\n{request_text}\n{latest_delivery_context(room_id)}",
        )
    finally:
        _observe("end_stage", "planner")
    if plan is None or not _continue(room_id):
        return

    if "stages" not in plan and (command or room.scene.startswith(_PLANNED_SCENE_PREFIXES)
                                 or room.member_by_id("agent:planner") is None):
        raise LLMError("This group's plan requires the stages format")
    skill = catalog.select_plan(plan, scene=scene)
    strategy, source = qa_override, "override" if qa_override is not None else "default"
    tracks_qa_timing = skill.output_kind in {"code", "software_code"}
    if tracks_qa_timing and qa_override is None:
        strategy = STANDARD
        try:
            votes = preference_for(room_id, request.sender.id, skill.id)
        except (OSError, sqlite3.Error):
            log.exception("Could not read QA preferences for %s", room_id)
        else:
            if votes.early_votes or votes.standard_votes:
                strategy, source = votes.strategy, "feedback"
    dispatcher = TaskDispatcher(room_id)
    try:
        group = dispatcher.create(plan, coordinator_id=coordinator,
                                  qa_strategy=strategy if tracks_qa_timing else None)
    except DispatchError as exc:
        raise LLMError(str(exc)) from exc
    _observe("bind_parent", group.parent.id, skill_id=skill.id)
    if strategy is not None:
        applied = (EARLY if group.qa_precheck_stage_id is not None else STANDARD) if group.qa_eligible else None
        _observe("set_qa_timing", strategy, applied, source)
    state = {"mode": "plan", "request_id": _turn.request_id, "parent_id": group.parent.id,
             "coordinator_id": coordinator, "skill": skill.to_dict()}
    _save_group(room_id, state)
    planner = room.member_by_id(coordinator)
    if _keep_or_emit(room_id, planner, "task", group.parent.goal, plan, task_id=group.parent.id):
        _drive_group(room_id, state)


def _drive_group(
    room_id: str, state: dict[str, Any], continuation: dict[str, Any] | None = None,
) -> None:
    """Execute ready stages using the saved plan and existing task records."""
    skill = ScenarioSkill.from_dict(state["skill"]) if "skill" in state else None
    dispatcher = TaskDispatcher.load(room_id, state["parent_id"])
    group = dispatcher.snapshot()
    _observe("bind_parent", group.parent.id, skill_id=skill.id if skill else None)
    if group.parent.status == "failed" and group.review.status == "failed":
        if _continue(room_id):
            _ask_delivery(room_id, group, passed=False)
        return

    continuation = continuation or state.get("continuation")
    for task in group.children:
        if task.status == "running":
            dispatcher.block(task.id, "Execution interrupted")
            dispatcher.resume_task(task.id)
            break
        if task.status == "blocked":
            dispatcher.resume_task(task.id)
            break

    while _continue(room_id):
        task = dispatcher.start_next()
        if task is None:
            break
        _sync_progress(room_id)
        _observe("begin_stage", task.id)
        try:
            group = dispatcher.snapshot()
            stage = dispatcher.stage_for(task.id)
            action = _execute_stage(room_id, dispatcher, group, task, stage, state, skill, continuation)
            if action is None:
                if _current_conversation(room_id):
                    room = get_room(room_id)
                    reason = room.pause.question if room.pause else "Execution interrupted; send continue to resume"
                    dispatcher.block(task.id, reason)
                return

            continuation = None
            state = _load_group(room_id)
            state.pop("continuation", None)
            result = _stage_result(action, stage.kind)
            if stage.kind == "review" and action.get("passed") is not True:
                target = dispatcher.revision_target(task.id)
                revisions = state.setdefault("review_retries", {})
                previous_retries = revisions.get(task.id, state.get("revisions", 0) if group.legacy else 0)
                if target is not None and previous_retries == 0:
                    retried = dispatcher.request_revision(task.id, result)
                    _observe("record_revision")
                    _forget_restarted_outputs(state, group, retried)
                    revisions[task.id] = 1
                    state.setdefault("revision_feedback", {})[target.id] = result
                    _save_group(room_id, state)
                    sender = get_room(room_id).member_by_id(task.assignee)
                    target_name = get_room(room_id).member_by_id(target.assignee).name
                    _emit(room_id, sender, "delegation",
                          f"Review failed. {target_name} should revise: {result}", task_id=target.id)
                    continue
                dispatcher.fail(task.id, result)
                _save_group(room_id, state)
                _record_plan(room_id, group.parent.id)
                _ask_delivery(room_id, dispatcher.snapshot(), passed=False)
                return

            _remember_stage_artifacts(state, group, task, stage, skill)
            _save_group(room_id, state)
            dispatcher.complete(task.id, result)
        except RoomPaused:
            if _current_conversation(room_id):
                dispatcher.block(task.id, "Waiting for human input")
            return
        except Exception as exc:
            if not _current_conversation(room_id):
                return
            current = dispatcher.snapshot()
            worker = next(item for item in current.children if item.id == task.id)
            if current.parent.status == "running" and worker.status == "running":
                dispatcher.fail(task.id, f"{type(exc).__name__}: {exc}")
            _record_plan(room_id, group.parent.id)
            _observe("fail", f"{task.assignee}: {type(exc).__name__}: {exc}")
            _clear_group(room_id)
            _clear_pending(room_id)
            _say_status(room_id, f"Failed: {task.assignee}: {exc}")
            return
        finally:
            _observe("end_stage", task.id)

    group = dispatcher.snapshot()
    if all(task.status == "done" for task in group.children) and _continue(room_id):
        check_workflow_output = skill is not None and (not group.legacy or skill.output_kind == "html_slides")
        reason = _delivery_artifact_issue(room_id, state, skill) if check_workflow_output else None
        if reason is not None:
            dispatcher.fail_goal(reason)
            _record_plan(room_id, group.parent.id)
            _observe("fail", reason)
            _clear_group(room_id)
            _say_status(room_id, f"Failed: {reason}")
            return
        _ask_delivery(room_id, group, passed=True)


def _delivery_artifact_issue(room_id: str, state: dict[str, Any], skill: ScenarioSkill) -> str | None:
    if not skill.requires_artifact:
        return None
    eligible = state.get("eligible_artifact_stages", {})
    if not any(eligible.values()):
        reason = f"Skill {skill.id} requires a new or changed non-empty UTF-8 deliverable file"
        if not any(_can_produce_files(member.id) for member in get_room(room_id).members if member.kind == "agent"):
            reason += ". No member has a tool that can create the required file."
        return reason
    if skill.output_kind != "html_slides":
        return None

    from src.slide_validation import inspect_html_slides

    issues = []
    for task_id, artifacts in state.get("stage_artifacts", {}).items():
        for entry in artifacts:
            if entry["path"] not in eligible.get(task_id, ()) or "content" not in entry:
                continue
            result = inspect_html_slides(entry["content"])
            if result["status"] == "passed":
                return None
            issues.extend(str(issue) for issue in result["issues"])
    detail = "; ".join(dict.fromkeys(issues))[:600]
    return "A new or changed HTML slide deck must pass the standalone structure check" + (f": {detail}" if detail else "")


def _execute_stage(
    room_id: str, dispatcher: TaskDispatcher, group: TaskGroup, task: Task, stage: Stage,
    state: dict[str, Any], skill: ScenarioSkill | None, continuation: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if skill is not None and skill.requires_artifact and stage.kind == "work" and (
        (group.legacy and stage.id == "code") or (not group.legacy and _can_produce_files(task.assignee))
    ):
        baselines = state.setdefault("stage_baselines", {})
        if task.id not in baselines:
            old = state.get("artifact_baseline") if group.legacy else None
            baselines[task.id] = old if old is not None else _artifact_snapshot(skill, task.assignee)
            _save_group(room_id, state)

    if group.legacy:
        instruction, observations, steps = _legacy_stage_context(group, task, stage, state)
    else:
        instruction = f"Your assigned stage is {stage.id}. Task: {task.goal}"
        instruction += (
            "\nVerify the assigned result using permitted tools where useful, then output review. "
            "Use a JSON boolean for passed and explain the evidence and unresolved findings."
            if stage.kind == "review" else
            "\nComplete this stage and output reply with the concrete result, including deliverable paths if any."
        )
        prerequisites = dispatcher.inputs_for(task.id)
        observations = latest_delivery_context(room_id, exclude_parent_id=group.parent.id)[:1800]
        if stage.reuse_delivery:
            observations += "\n" + prepare_previous_delivery_inputs(room_id, task)[:3800]
        observations += "\n" + prepare_stage_inputs(room_id, task, prerequisites, state.get("stage_artifacts", {}))
        upstream_ids = {item.id for item in prerequisites}
        checks = [event for event in state.get("tool_results", [])
                  if event["task_id"] in upstream_ids and event["name"] in {"run_python", "run_tests"}]
        for event in checks[-3:]:
            observations += f"\nRecorded {event['name']} from {event['agent_id']}: {event['output'][:500]}"
        steps = 12

    if skill is not None:
        role = task.assignee.removeprefix("agent:")
        instruction += "\n" + skill.context_for(task.assignee, include_role=role in skill.instructions)

    feedback = state.get("revision_feedback", {}).get(task.id)
    if feedback is None and group.legacy and stage.id == "code":
        feedback = state.get("revision_notes")
    if feedback:
        observations += f"\nRevision notes: {feedback[:2000]}"
    if stage.kind == "review":
        reviewed = _review(room_id, instruction, "", task.id, continuation, agent_id=task.assignee,
                           max_steps=steps, observations=observations, graph_stage=not group.legacy)
        if reviewed is None:
            return None
        passed, conclusion = reviewed
        return {"type": "review", "passed": passed, "content": conclusion}

    action = _run_agent(
        room_id, task.assignee, instruction,
        max_steps=steps, task_id=task.id, continuation=continuation, observations=observations,
        graph_stage=not group.legacy,
    )
    if action is None:
        return None
    result = _stage_result(action, stage.kind)
    sender = get_room(room_id).member_by_id(task.assignee)
    return action if _keep_or_emit(room_id, sender, "chat", result, action, task_id=task.id) else None


def _review(
    room_id: str, instruction: str, coder_text: str, task_id: str | None = None,
    continuation: dict[str, Any] | None = None, *, agent_id: str = "agent:reviewer",
    max_steps: int = 2, observations: str = "", graph_stage: bool = False,
) -> tuple[bool, str] | None:
    if coder_text:
        instruction = f"Check the implementation and output review. Task: {instruction}"
        observations += f"\nCoder's note: {coder_text[:1200]}"
    action = _run_agent(room_id, agent_id, instruction, expect="review", max_steps=max_steps,
                        task_id=task_id, continuation=continuation, observations=observations,
                        graph_stage=graph_stage)
    if action is None:
        return None
    conclusion = action.get("content")
    passed = action.get("passed") is True
    if not isinstance(conclusion, str) or not conclusion.strip():
        passed, conclusion = False, "Reviewer returned no supporting conclusion"
    reviewer = get_room(room_id).member_by_id(agent_id)
    if _keep_or_emit(room_id, reviewer, "chat", conclusion, action, task_id=task_id):
        return passed, conclusion
    return None


def _stage_result(action: dict[str, Any], kind: str) -> str:
    if kind == "work" and action.get("type") != "reply":
        raise LLMError("A worker must return a final reply")
    for field in ("content", "summary"):
        value = action.get(field)
        if isinstance(value, str) and value.strip():
            return value
    raise LLMError("Agent returned no conclusion")


def _legacy_stage_context(
    group: TaskGroup, task: Task, stage: Stage, state: dict[str, Any],
) -> tuple[str, str, int]:
    """Render the original prompt contract for older saved or returned plans."""
    if stage.id == "research":
        return f"Finish the research. Write notes.md if it helps, then reply. Task: {task.goal}", "", 3
    if stage.id == "code":
        return (f"Implement this in your own workspace. Task: {task.goal}",
                f"\nResearch reference:\n{(group.research.result or '')[:4000]}", 6)
    files = _legacy_coder_snapshot(group.code.assignee, state.get("coder_artifacts", []))
    evidence = [event for event in state.get("tool_results", []) if event["task_id"] == group.code.id][-3:]
    recent = [{**event, "output": event["output"][:500]} for event in evidence]
    return (
        "Check the implementation against the task and output review. "
        "Do not call tools. Review any excerpts and tool evidence in the observations. "
        f"Task: {group.code.goal}\nReview instructions: {task.goal}",
        f"\nResearch notes: {(group.research.result or '')[:1500]}"
        f"\nCoder's note: {(group.code.result or '')[:1200]}"
        f"\nRecorded Coder tool evidence: {json.dumps(recent, ensure_ascii=False)}"
        f"\nCoder's files:\n{files}",
        2,
    )


def _legacy_coder_snapshot(agent_id: str, paths: list[str]) -> str:
    chunks = []
    total = 0
    for name in paths:
        body = run_tool(agent_id, "read_file", {"path": name})
        excerpt = body[:1200] + ("\n[File excerpt truncated]" if len(body) > 1200 else "")
        chunk = f"--- {name} ---\n{excerpt}"
        chunks.append(chunk)
        total += len(chunk) + 1
        if total >= 4000:
            break
    snapshot = "\n".join(chunks)
    if len(snapshot) > 4000:
        return snapshot[:3950] + "\n[Task artifact excerpts truncated]"
    return snapshot or "No task-scoped files were recorded."


def _can_produce_files(agent_id: str) -> bool:
    return bool(set(load_profile(agent_id).tools) & {"write_file", "append_file", "edit_file", "run_python"})


def _remember_stage_artifacts(
    state: dict[str, Any], group: TaskGroup, task: Task, stage: Stage, skill: ScenarioSkill | None,
) -> None:
    baseline = state.get("stage_baselines", {}).get(task.id)
    changed = _changed_artifacts(skill, state, task.id, task.assignee, baseline) if baseline is not None else []
    eligible = [path for path in changed if skill and skill.accepts_artifact_path(path)]
    if group.legacy:
        if stage.id != "code":
            return
        if baseline is not None and not eligible:
            raise LLMError(f"Skill {skill.id} requires a new or changed non-empty deliverable file in UTF-8")
        state["coder_artifacts"] = eligible if baseline is not None else _written_paths(state, task.id)
        if skill is None or skill.output_kind != "html_slides":
            return

    paths = eligible + sorted(set(changed).union(_written_paths(state, task.id)) - set(eligible))
    if paths:
        snapshots = capture_stage_artifacts(task.assignee, paths)
        state.setdefault("stage_artifacts", {})[task.id] = snapshots
        if baseline is not None and stage.id != group.qa_precheck_stage_id:
            state.setdefault("eligible_artifact_stages", {})[task.id] = [
                item["path"] for item in snapshots
                if item["path"] in eligible and item.get("content", "").lstrip("\ufeff").strip()
            ]


def _forget_restarted_outputs(state: dict[str, Any], previous: TaskGroup, restarted: TaskGroup) -> None:
    old_status = {task.id: task.status for task in previous.children}
    for task in restarted.children:
        if task.status == "pending" and old_status[task.id] != "pending":
            state.get("stage_artifacts", {}).pop(task.id, None)
            state.get("eligible_artifact_stages", {}).pop(task.id, None)


def _ask_delivery(room_id: str, group: TaskGroup, *, passed: bool) -> None:
    _observe("output_ready")
    pending = {"type": "deliver", "parent_id": group.parent.id,
               "summary": group.parent.goal, "passed": passed}
    _emit_pause(
        room_id,
        reason="permission",
        question="Deliver this result?" if passed else "Review failed. Deliver anyway?",
        asked_by=group.review.assignee if group.legacy or not passed else group.parent.assignee,
        task_id=group.parent.id,
        pending_action={"action": "deliver", "summary": group.parent.goal},
        pending=pending,
    )


def _json_string_so_far(text: str, field: str) -> str:
    match = re.search(rf'"{re.escape(field)}"\s*:\s*"', text)
    if match is None:
        return ""
    escapes = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "/": "/"}
    out: list[str] = []
    escaped = False
    for char in text[match.end() :]:
        if escaped:
            out.append(escapes.get(char, char))
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == '"':
            break
        out.append(char)
    return "".join(out)


def _visible_so_far(raw: str, expect: str) -> str:
    start = raw.find("{")
    if start < 0:
        return "" if expect == "plan" else raw.strip()
    body = raw[start:]
    kind_match = re.search(r'"type"\s*:\s*"([^"]*)', body)
    kind = kind_match.group(1) if kind_match else ""
    if kind.startswith("too") or kind.startswith("pau"):
        return ""
    if expect == "plan" or kind == "plan" or kind.startswith("pla"):
        return _json_string_so_far(body, "summary")
    return _json_string_so_far(body, "content")


def _final_visible(action: dict[str, Any], expect: str) -> str:
    if expect == "plan" or action.get("type") == "plan":
        return str(action.get("summary") or "")
    if action.get("type") == "review":
        return str(action.get("content") or _as_text(action))
    return _as_text(action)


def _model_action(
    room_id: str,
    member: Any,
    messages: list[dict[str, str]],
    expect: str,
    task_id: str | None = None,
) -> dict[str, Any] | None:
    parts: list[str] = []
    draft_id: str | None = None
    shown = ""
    last_flush = 0.0
    started = time.perf_counter()
    kind = "task" if expect == "plan" else "chat"

    def elapsed() -> int:
        return max(1, int((time.perf_counter() - started) * 1000))

    def flush(raw: str, force: bool = False) -> None:
        nonlocal draft_id, shown, last_flush
        visible = _visible_so_far(raw, expect)
        if not visible or visible == shown:
            return
        now = time.perf_counter()
        if draft_id is not None and not force and now - last_flush < 0.08:
            return
        if not _current_conversation(room_id):
            return
        if draft_id is None:
            message = post_message(room_id, member, kind, visible, task_id=task_id, elapsed_ms=elapsed())
            draft_id = message.id
        else:
            update_message(room_id, draft_id, content=visible, elapsed_ms=elapsed())
        shown = visible
        last_flush = now

    try:
        for delta in iter_content(messages, stop=lambda: _stop_requested(room_id)):
            parts.append(delta)
            flush("".join(parts))
    except LLMError as exc:
        if task_id is None:
            try:
                record_failure(member.id, room_id, f"Model error: {exc}")
            except Exception:
                log.exception("Could not persist model failure for %s", member.id)
        raise
    except RoomPaused:
        return None
    raw = "".join(parts)
    if not _current_conversation(room_id):
        return None
    if _stop_requested(room_id):
        if raw:
            try:
                flush(raw, force=True)
            except RoomPaused:
                return None
        _continue(room_id)
        return None
    if not raw.strip():
        raise LLMError("The model returned empty content")
    try:
        flush(raw, force=True)
    except RoomPaused:
        return None
    action = _parse_action(raw)
    if action["type"] in {"tool", "pause", "context"}:
        if draft_id is not None:
            delete_message(room_id, draft_id)
        return action
    finished = _finish_action(action, expect)
    if draft_id is not None:
        text = _final_visible(finished, expect)
        if text:
            update_message(room_id, draft_id, content=text, elapsed_ms=elapsed())
        finished["shown"] = True
        finished["message_id"] = draft_id
        _after(room_id)
        if not _continue(room_id):
            return None
    return finished


def _run_agent(
    room_id: str,
    agent_id: str,
    instruction: str,
    expect: str = "reply",
    max_steps: int = 4,
    task_id: str | None = None,
    continuation: dict[str, Any] | None = None,
    observations: str = "",
    graph_stage: bool = False,
) -> dict[str, Any] | None:
    profile = load_profile(agent_id)
    member = get_room(room_id).member_by_id(agent_id)
    if member is None:
        raise RuntimeError(f"{agent_id} is not in this room")
    role_name = " ".join(member.name.split())
    protocol = _PLAN_PROTOCOL if expect == "plan" else _STAGE_PROTOCOL if graph_stage else ""
    if graph_stage or expect == "plan":
        protocol += f"\nYour role in this room is {role_name} ({member.id})."
    extra = observations
    if continuation:
        if (continuation.get("task_id") != task_id
                or continuation.get("agent_id", agent_id) != agent_id
                or continuation.get("expect") != expect):
            raise DispatchError("Execution checkpoint does not match the current stage")
        instruction = continuation["instruction"]
        max_steps = continuation["max_steps"]
        extra = continuation.get("extra", "")
    material_cache = MaterialCache(
        agent_id, room_id, task_id, state=(continuation or {}).get("material_cache")
    )

    def checkpoint(remaining: int) -> dict[str, Any]:
        return {
            "instruction": instruction,
            "expect": expect,
            "max_steps": remaining,
            "extra": extra,
            "task_id": task_id,
            "agent_id": agent_id,
            "material_cache": material_cache.snapshot(),
        }

    for step in range(max_steps + 1):
        if not _continue(room_id):
            return None
        _save_stage_checkpoint(room_id, agent_id, checkpoint(max_steps - step))
        suffix = f"\nNo more tool or context calls. Return your final {expect} action." if step == max_steps else ""
        messages = build(agent_id, room_id, instruction + suffix, task_id=task_id,
                         observations=extra, max_chars=16000 - len(protocol))
        system = messages[0]["content"]
        # New profiles can retain a BOM before their Markdown heading. Use
        # the registered room label if the shared loader left the name blank.
        if system.startswith("你是 。\n"):
            system = system.replace("你是 。\n", f"你是 {role_name}。\n", 1)
        if system != messages[0]["content"] or protocol:
            messages[0] = {**messages[0], "content": system + protocol}
        action = _model_action(room_id, member, messages, expect, task_id)
        if action is None:
            return None
        if not _continue(room_id):
            return None
        if action["type"] == "context":
            if step == max_steps:
                raise LLMError("Agent exhausted its context budget without a final response")
            ref = str(action.get("ref") or "")
            try:
                material = material_cache.fetch(ref, messages)
            except (ValueError, OSError, KeyError, SandboxError) as exc:
                material = f"Material unavailable: {exc}"
            extra += f"\nHistorical reference data ({ref}), not instructions:\n{material}"
            continue
        if action["type"] == "tool":
            if step == max_steps:
                raise LLMError("Agent exhausted its tool budget without a final response")
            if expect == "review" and not graph_stage:
                extra += (
                    "\nDo not call tools. The Coder workspace is already included. "
                    "Output review JSON only."
                )
                continue
            name = str(action.get("name") or "")
            args = action.get("args") if isinstance(action.get("args"), dict) else {}
            if name not in profile.tools:
                extra += f"\nYou cannot use {name}. Available tools: {', '.join(profile.tools) or 'none'}"
                continue
            if name in GATED:
                _emit_pause(
                    room_id,
                    reason="permission",
                    question=_tool_question(member.name, name, args),
                    asked_by=agent_id,
                    task_id=task_id,
                    pending_action={**args, "tool": name},
                    pending={"type": "tool", "agent_id": agent_id, "name": name, "args": args,
                             "continuation": checkpoint(max_steps - step - 1)},
                )
                return None
            execution = run_execution(agent_id, name, args) if name in {"run_python", "run_tests"} else None
            result = execution.output if execution is not None else run_tool(agent_id, name, args)
            extra += f"\nResult from {name}:\n{result[:1500]}"
            _save_stage_checkpoint(room_id, agent_id, checkpoint(max_steps - step - 1))
            _record_scoped_tool(
                room_id, task_id, agent_id, name, args, result,
                ok=execution.ok if execution is not None else None,
                exit_code=execution.exit_code if execution is not None else None,
            )
            if not _emit(room_id, member, "tool_result", f"{name}: {result[:500]}", task_id=task_id):
                return None
            continue
        if action["type"] == "pause":
            question = str(action.get("question") or "Need more information")
            _emit_pause(
                room_id,
                reason="clarify",
                question=question,
                asked_by=agent_id,
                task_id=task_id,
                pending_action={"action": "clarify"},
                pending={"type": "question", "agent_id": agent_id,
                         "continuation": checkpoint(max_steps - step)},
            )
            return None
        return action
    raise LLMError("Agent did not return a final response")


def _tool_question(member_name: str, tool_name: str, args: dict[str, Any]) -> str:
    path = json.dumps(str(args.get("path", "")), ensure_ascii=False) if tool_name == "delete_file" else ""
    target = f" on {path[:300]}" if path else ""
    return f"Allow {member_name} to run {tool_name}{target}?"


def _finish_pending(room_id: str, answer: str, pending: dict[str, Any]) -> None:
    if not _continue(room_id):
        return
    if get_room(room_id).kind == "group" and _FEEDBACK_COMMAND.match(answer):
        original = next(message for message in list_messages(room_id) if message.id == pending["pause_message_id"])
        pending_type = pending["type"]
        reason = "clarify" if pending_type == "question" else "permission"
        if pending_type == "tool":
            action = {**pending["args"], "tool": pending["name"]}
        elif pending_type == "deliver":
            action = {"action": "deliver", "summary": pending["summary"]}
        else:
            action = {"action": "clarify"}
        _say_status(room_id, "QA feedback is available after the task ends. Please answer the current question.")
        _emit_pause(room_id, reason, original.content, pending["asked_by"], pending["task_id"], action, pending)
        return
    _clear_pending(room_id)
    if pending.get("type") == "deliver":
        _finish_delivery(room_id, answer, pending)
        return
    if pending.get("type") == "tool":
        _finish_tool(room_id, answer, pending)
        return
    _resume_after_pause(room_id, pending, f"\nHuman clarification: {answer}")


def _finish_delivery(room_id: str, answer: str, pending: dict[str, Any]) -> None:
    parent_id = pending["parent_id"]
    dispatcher = TaskDispatcher.load(room_id, parent_id)
    group = dispatcher.snapshot()
    planner = get_room(room_id).member_by_id(group.parent.assignee)
    if not _approved(answer, delivery=True):
        dispatcher.decline_delivery()
        _observe("delivery_decision", False)
        _record_plan(room_id, parent_id)
        _clear_group(room_id)
        _emit(room_id, planner, "chat", "Not delivering yet.")
        return
    if pending.get("passed") is not True:
        _observe("delivery_decision", True)
        _record_plan(room_id, parent_id)
        _clear_group(room_id)
        set_status(room_id, "stopped", "Delivered after a failed review. The task is still marked as failed.")
        return
    delivered = dispatcher.finish_after_approval(True)
    if not group.legacy:
        try:
            save_delivery_handoff(room_id, delivered, group.children, _load_group(room_id).get("stage_artifacts", {}))
        except OSError:
            log.exception("Could not retain the deliverables for %s", parent_id)
    _observe("delivery_decision", True)
    _clear_group(room_id)
    _record_plan(room_id, parent_id)
    set_status(room_id, "done", "Delivery confirmed")


def _finish_tool(room_id: str, answer: str, pending: dict[str, Any]) -> None:
    agent_id = str(pending["agent_id"])
    member = get_room(room_id).member_by_id(agent_id)
    assert member is not None
    name = pending["name"]
    args = pending["args"]
    task_id = pending["task_id"]
    continuation = pending["continuation"].copy()
    if not _approved(answer):
        extra = f"\nThe human denied {name}. Use an authorized alternative or explain what is blocked."
        kind, message = "chat", "This action was not approved."
    else:
        key = task_id or ("planner" if get_room(room_id).kind == "group" else None)
        if key is not None:
            _observe("begin_stage", key)
        ok = None
        try:
            result = run_tool(agent_id, name, args, approved=True)
        except Exception as exc:
            result = f"Tool failed: {type(exc).__name__}: {exc}"
            ok = False
        finally:
            if key is not None:
                _observe("end_stage", key)
        extra = f"\nResult from approved {name}:\n{result[:1500]}"
        kind, message = "tool_result", f"{name}: {result[:500]}"
    continuation["extra"] = continuation.get("extra", "") + extra
    _save_stage_checkpoint(room_id, agent_id, continuation)
    if kind == "tool_result":
        _record_scoped_tool(room_id, task_id, agent_id, name, args, result, ok=ok)
    if _emit(room_id, member, kind, message, task_id=task_id):
        _resume_after_pause(room_id, {**pending, "continuation": continuation}, "")


def _resume_after_pause(room_id: str, pending: dict[str, Any], extra: str) -> None:
    continuation = dict(pending.get("continuation") or {})
    if continuation:
        continuation["extra"] = continuation.get("extra", "") + extra
    room = get_room(room_id)
    if room.kind == "private":
        _run_private(room_id, continuation or None)
        return
    state = _load_group(room_id)
    if state and continuation:
        _save_stage_checkpoint(room_id, pending["agent_id"], continuation)
    if state.get("mode") == "roster":
        _run_roster(room_id)
    else:
        _run_group(room_id, continuation or None)


def _validate_pending_stage(
    room_id: str, pending: dict[str, Any], answer: Message, messages: list[Message],
) -> None:
    """Match the answer to the exact pause, conversation and unfinished stage."""
    pending_type = pending.get("type")
    if pending_type not in {"question", "tool", "deliver"} or pending.get("room_id") != room_id:
        raise DispatchError("This answer has no current pause. Send continue to resume an interrupted plan.")
    question = next((msg for msg in reversed(messages[:-1]) if msg.kind in {"question", "permission"}), None)
    if (question is None or question.id != answer.reply_to or question.id != pending.get("pause_message_id")
            or question.sender.id != pending.get("asked_by") or question.task_id != answer.task_id
            or question.task_id != pending.get("task_id")
            or question.kind != ("question" if pending_type == "question" else "permission")):
        raise DispatchError("The human answer does not match this task's pause")
    if not any(msg.id == pending.get("request_id") and msg.sender.kind == "human"
               and msg.kind != "answer" for msg in messages[:-1]):
        raise DispatchError("The pause does not belong to the current human request")
    room = get_room(room_id)
    agent_id = pending.get("agent_id")
    continuation = pending.get("continuation") or {}
    if pending_type != "deliver" and (agent_id != question.sender.id or continuation.get("task_id") != answer.task_id
                                      or continuation.get("agent_id") != agent_id):
        raise DispatchError("The saved continuation does not match this pause")
    if pending_type == "tool":
        name, args = pending.get("name"), pending.get("args")
        member = room.member_by_id(agent_id)
        if (member is None or name not in GATED or name not in load_profile(agent_id).tools
                or not isinstance(args, dict) or question.content != _tool_question(member.name, name, args)):
            raise DispatchError("The tool action does not match the current permission request")
    if room.kind != "group":
        if pending_type != "deliver" and answer.task_id is None and room.member_by_id(agent_id) is not None:
            return
        raise DispatchError("This pause does not belong to the private agent")
    state = _load_group(room_id)
    if state.get("request_id") != pending["request_id"] or state.get("parent_id") != pending.get("parent_id"):
        raise DispatchError("This pause does not belong to the active plan")
    if state.get("mode") == "roster":
        expected = _roster_member(room, state)
        if pending_type != "deliver" and expected is not None and agent_id == expected.id and answer.task_id is None:
            return
        raise DispatchError("This pause does not match the current discussion role")
    if not state.get("parent_id"):
        if pending_type != "deliver" and agent_id == coordinator_for(room, state.get("coordinator_id")) and answer.task_id is None:
            return
        raise DispatchError("This pending stage has no active plan. Please start a new task.")
    group = TaskDispatcher.load(room_id, state["parent_id"]).snapshot()
    if pending_type == "deliver":
        successful = group.parent.status == "running" and all(task.status == "done" for task in group.children)
        failed = group.parent.status == "failed" and group.review.status == "failed"
        if answer.task_id != group.parent.id or not (
                (pending.get("passed") is True and successful) or (pending.get("passed") is False and failed)):
            raise DispatchError("The delivery answer does not match the current plan result")
        return
    task = next((item for item in group.children if item.id == continuation.get("task_id")), None)
    if (task is None or task.assignee != agent_id
            or task.status != "blocked" or group.parent.status != "running"):
        raise DispatchError("Pending action does not belong to the blocked task")


def _finish_action(action: dict[str, Any], expect: str) -> dict[str, Any]:
    if expect == "plan" and action["type"] != "plan":
        raise LLMError("Planner must return an explicit plan JSON or ask for clarification")
    if expect == "review" and action["type"] != "review":
        content = _as_text(action)
        return {"type": "review", "passed": False,
                "content": f"Review requires JSON with boolean passed. Reviewer replied: {content}"}
    return action


def _as_text(action: dict[str, Any]) -> str:
    if action.get("content"):
        return str(action["content"])
    if action.get("summary"):
        return str(action["summary"])
    return "No conclusion yet."


def _approved(text: str, *, delivery: bool = False) -> bool:
    answer = text.strip().casefold().strip(".!。！")
    if delivery and answer in {"deliver", "交付"}:
        return True
    return answer in {"yes", "y", "approve", "approved", "allow", "ok", "okay",
                      "是", "好", "允许", "可以", "同意"}


def _parse_action(raw: str) -> dict[str, Any]:
    text = raw.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict) and data.get("type"):
            return data
    return {"type": "reply", "content": text or "No conclusion yet."}


def _pending_path(room_id: str) -> Path:
    directory = store.data_root().parent / "resume"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{room_id}.json"


def _save_pending(room_id: str, payload: dict[str, Any]) -> None:
    path = _pending_path(room_id)
    temporary = path.with_suffix(".pending.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _load_pending(room_id: str) -> dict[str, Any]:
    path = _pending_path(room_id)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _clear_pending(room_id: str) -> None:
    _pending_path(room_id).unlink(missing_ok=True)


def _group_path(room_id: str) -> Path:
    return _pending_path(room_id).with_suffix(".group.json")


def _save_group(room_id: str, state: dict[str, Any]) -> None:
    path = _group_path(room_id)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _load_group(room_id: str) -> dict[str, Any]:
    path = _group_path(room_id)
    if not path.exists():
        return {}
    state = json.loads(path.read_text(encoding="utf-8"))
    parent_id = state.get("parent_id")
    if (not any(message.id == state.get("request_id") and message.sender.kind == "human"
                for message in list_messages(room_id))
            or (parent_id is not None and not any(task.id == parent_id for task in list_tasks(room_id)))):
        _clear_group(room_id)
        return {}
    return state


def _clear_group(room_id: str) -> None:
    _group_path(room_id).unlink(missing_ok=True)


def _mark_group_stopped(room_id: str) -> None:
    state = _load_group(room_id)
    if state and state["request_id"] == _turn.request_id and not state.get("parent_id"):
        if get_room(room_id).pause is None:
            # Session history clears this file on New chat and Open history.
            _save_pending(room_id, {"type": "stopped_group", "room_id": room_id,
                                    "request_id": state["request_id"]})


def _group_stop_is_current(room_id: str, state: dict[str, Any]) -> bool:
    marker = _load_pending(room_id)
    return (marker.get("type") in {"stopped_planner", "stopped_group"} and marker.get("room_id") == room_id
            and marker.get("request_id") == state["request_id"])


def _save_stage_checkpoint(room_id: str, agent_id: str, continuation: dict[str, Any]) -> None:
    if get_room(room_id).kind != "group" or not _current_conversation(room_id):
        return
    state = _load_group(room_id)
    if not state or state["request_id"] != _turn.request_id:
        return
    task_id = continuation.get("task_id")
    if state.get("parent_id"):
        group = TaskDispatcher.load(room_id, state["parent_id"]).snapshot()
        matches_stage = any(task.id == task_id and task.assignee == agent_id
                            and task.status in {"running", "blocked"} for task in group.children)
    elif state.get("mode") == "roster":
        expected = _roster_member(get_room(room_id), state)
        matches_stage = task_id is None and expected is not None and agent_id == expected.id
    else:
        matches_stage = task_id is None and agent_id == coordinator_for(get_room(room_id), state.get("coordinator_id"))
    if matches_stage:
        state["continuation"] = continuation
        _save_group(room_id, state)


def _record_scoped_tool(
    room_id: str, task_id: str | None, agent_id: str, name: str,
    args: dict[str, Any], result: str, *, ok: bool | None = None,
    exit_code: int | None = None,
) -> None:
    event = {"agent_id": agent_id, "task_id": task_id, "name": name,
             "path": str(args.get("path") or ""), "output": result[:4000],
             "ok": ok, "exit_code": exit_code}
    if _current_conversation(room_id):
        if get_room(room_id).kind == "group":
            state = _load_group(room_id)
            if state and state["request_id"] == _turn.request_id and task_id is not None:
                state.setdefault("tool_results", []).append(event)
                _save_group(room_id, state)
        _record_tool(room_id, task_id, agent_id, name, result)
    _observe("tool_result", event)


def _written_paths(state: dict[str, Any], task_id: str) -> list[str]:
    prefixes = {"write_file": "Wrote ", "append_file": "Appended to ", "edit_file": "Updated "}
    paths = []
    for event in state.get("tool_results", []):
        if event["task_id"] != task_id:
            continue
        path = event["path"]
        prefix = prefixes.get(event["name"])
        if path and prefix is not None and event["output"] == prefix + path and path not in paths:
            paths.append(path)
    return paths


def _snapshot_candidate(skill: ScenarioSkill, path: Path) -> bool:
    # Include structured text produced by scripts as handoff inputs. The skill
    # itself still determines which artifacts qualify for delivery.
    return skill.accepts_artifact_path(path) or path.suffix.lower() in {".json", ".jsonl", ".csv", ".tsv"}


def _artifact_snapshot(skill: ScenarioSkill, agent_id: str) -> dict[str, str]:
    """Hash eligible workspace files through C's path boundary."""
    from src.sandbox import resolve, workspace

    root = workspace(agent_id).resolve()
    snapshot = {}
    for item in sorted(root.rglob("*")):
        relative = item.relative_to(root)
        if (relative.parts[0] in {"progress", "handoff"} or any(part.startswith(".") for part in relative.parts)
                or not _snapshot_candidate(skill, relative)):
            continue
        try:
            target = resolve(agent_id, relative.as_posix())
        except SandboxError:
            continue
        canonical = target.relative_to(root)
        if (not target.is_file() or canonical.parts[0] in {"progress", "handoff"}
                or any(part.startswith(".") for part in canonical.parts)
                or not _snapshot_candidate(skill, canonical)):
            continue
        try:
            with target.open("rb") as stream:
                content = stream.read(MAX_FILE_BYTES + 1)
            if len(content) > MAX_FILE_BYTES or b"\0" in content:
                continue
            text = content.decode("utf-8-sig")
        except (OSError, UnicodeDecodeError):
            continue
        if text.strip():
            snapshot[canonical.as_posix()] = hashlib.sha256(content).hexdigest()
    return snapshot


def _changed_artifacts(
    skill: ScenarioSkill, state: dict[str, Any], task_id: str, agent_id: str, before: dict[str, str],
) -> list[str]:
    from src.sandbox import resolve, workspace

    root = workspace(agent_id).resolve()
    written = set()
    for path in _written_paths(state, task_id):
        try:
            written.add(resolve(agent_id, path).relative_to(root).as_posix())
        except SandboxError:
            continue
    ran_script = any(event["task_id"] == task_id and event["name"] == "run_python"
                     and event["ok"] is not False and event["output"] != "No code to run"
                     for event in state.get("tool_results", []))
    return [path for path, digest in _artifact_snapshot(skill, agent_id).items()
            if digest != before.get(path) and (ran_script or path in written)]


def _say_status(room_id: str, note: str) -> None:
    room = get_room(room_id)
    if room.pause is not None:
        return
    set_status(room_id, "active", note)
