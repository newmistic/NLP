"""Coordinate group tasks and private conversations through the shared Session API."""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import posixpath
import re
import sqlite3
import threading
import time
from pathlib import Path, PurePosixPath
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
from src.sandbox import SandboxError, resolve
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
    previous_delivery_manifest,
    save_delivery_handoff,
    stage_test_snapshot,
)
from src.task_dispatcher import DispatchError, Stage, TaskDispatcher, TaskGroup, coordinator_for, normalize_model_plan
from src.tools import GATED, ExecutionResult, run as run_tool, run_execution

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
_MAX_PLAN_CORRECTIONS = 2
_MAX_ARTIFACT_CORRECTIONS = 1
_MAX_TEST_CORRECTIONS = 2
_FOLLOWUP_REQUEST = re.compile(
    r"^\s*(?:(?:please|now|next)\s+)*(?:continue\b|build on\b|"
    r"(?:extend|expand|enhance|improve|modify|update|revise|upgrade|adapt|fix)\s+"
    r"(?:the|our|this|that|existing|previous)\b)|"
    r"\b(?:previous|prior|last|earlier)\s+(?:approved\s+)?(?:delivery|deliverable|version)\b|"
    r"(?:继续|接着|在上次|基于上次|上一版|上一次|已有交付|现有系统)",
    re.IGNORECASE,
)
_FRESH_REQUEST = re.compile(
    r"\b(?:start (?:fresh|from scratch)|(?:do not|don't) (?:use|reuse|extend) (?:the )?"
    r"(?:previous|prior|last|earlier) (?:approved )?(?:delivery|deliverable|version))\b|"
    r"(?:从头重做|不要复用上次|不使用上次交付)",
    re.IGNORECASE,
)
_SOFTWARE_IMPLEMENTATION = re.compile(
    r"\b(?:implement|build|develop|create|write|extend|update|enhance|modify|fix)\s+"
    r"(?!(?:an?\s+|the\s+)?(?:unit\s+|integration\s+|regression\s+|pytest\s+)?(?:tests?|fixtures?|checks?)\b)"
    r"[^.\n]{0,100}"
    r"\b(?:application|app|program|cli|service|system|dashboard|module|implementation)\b|"
    r"(?:实现|开发|编写|扩展|更新|改造|修复)[^。\n]{0,50}(?:系统|程序|应用|模块|仪表盘|仪表板)",
    re.IGNORECASE,
)
_SOFTWARE_OUTPUT_FILE = re.compile(
    r"(?<![\w/\\.-])(?:[\w.-]+[/\\])*(?:test_\w+\.py|\w+_test\.py|readme\.md)\b", re.IGNORECASE,
)
_RUN_TESTS_GOAL = re.compile(
    r"\b(?:pytest|unittest|run_tests)\b|\b(?:run|execute)\b[^.?!\n]{0,100}\btests?\b|"
    r"(?:运行|执行)[^。\n]{0,40}测试", re.IGNORECASE,
)

_PLAN_PROTOCOL = (
    '\n\nFor group planning, use this plan action schema: '
    '{"type":"plan","summary":"goal","skill":"optional registered skill ID",'
    '"stages":[{"id":"short_key","assignee":"room agent ID","goal":"concrete instruction",'
    '"kind":"work or review","depends_on":[]}]}. List only unique stage IDs in depends_on; '
    'use [] when there are no prerequisites. List the root stages first, then their dependents. '
    'Choose assignments and prerequisites for this request. '
    'When a stage needs another stage’s files, include that producer in depends_on. '
    'Mark work stages that must produce the skill’s primary deliverable with "produces_artifact":true. '
    'Mark text-only inspection or coordination stages with "produces_artifact":false. '
    'Set optional "continues_previous_delivery":true on the plan when extending the latest approved work. '
    'Set optional "reuse_delivery":true for a stage that needs the most recent approved delivery’s files. '
    'Keep file inspection and implementation in one stage when the same agent owns both '
    'and there is no intervening decision; keep independent review separate. '
    'When a reviewer will run named test files, make the reviewed implementation stage supply those tests. '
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
    instruction = (
        "Ask the requester only when missing information prevents meaningful progress. Otherwise output plan. "
        "Assign work, independent verification, and delivery to members with the necessary tools. "
        "A member may own multiple stages. Choose a skill suited to the requested output. "
        "Use an approved earlier delivery as a baseline when the requester asks to extend it. "
        "When the requester asks for a new project, place its outputs in a fresh directory. "
        "Reserve byte-identical file requirements for files the current user explicitly asks to keep byte-identical. "
        "Plan to preserve working interfaces and behavior while allowing the source changes needed for the new requirements.\n"
        f"Group members:\n{roster}\n" + catalog.planner_context(scene=scene, coordinator_id=coordinator)
    )
    previous_delivery = "" if _FRESH_REQUEST.search(request_text) else latest_delivery_context(room_id)
    if not previous_delivery:
        instruction += (
            f"\nThere is no approved predecessor in this conversation. For a new software build with no "
            f"requested output path, use a fresh directory such as delivery_{request.id[-6:]} and plan "
            "implementation before verification."
        )
    observations = f"\nOriginal group task:\n{request_text}\n{previous_delivery}"
    require_graph = (command is not None or room.scene.startswith(_PLANNED_SCENE_PREFIXES)
                     or room.member_by_id("agent:planner") is None)
    _save_group(room_id, state)
    _observe("begin_stage", "planner")
    try:
        while _continue(room_id):
            correction = state.get("plan_error")
            if correction:
                feedback = (f"\nThe last plan was rejected by validation: {correction}\n"
                            "Return a complete corrected plan that satisfies the original request.")
            else:
                feedback = ""
            plan = _run_agent(
                room_id, coordinator, instruction + feedback, expect="plan", max_steps=3,
                continuation=continuation or state.get("continuation"), observations=observations,
            )
            if plan is None or not _continue(room_id):
                return
            state = _load_group(room_id)
            try:
                if require_graph and "stages" not in plan:
                    raise DispatchError("This group's plan requires the stages format")
                skill = catalog.select_plan(plan, scene=scene)
                follows_delivery = plan.get("continues_previous_delivery", False)
                if type(follows_delivery) is not bool:
                    raise DispatchError("continues_previous_delivery must be a boolean")
                reuse_delivery = bool(previous_delivery and not _FRESH_REQUEST.search(request_text)
                                      and (follows_delivery or _FOLLOWUP_REQUEST.search(request_text)))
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
                producers = None
                if tracks_qa_timing and "stages" in plan:
                    producers = frozenset(member.id for member in room.members
                                          if member.kind == "agent" and _can_produce_files(member.id))
                group = TaskDispatcher(room_id).create(
                    normalize_model_plan(plan), coordinator_id=coordinator,
                    qa_strategy=strategy if tracks_qa_timing else None,
                    artifact_producers=producers, reuse_delivery=reuse_delivery,
                )
                break
            except (DispatchError, SkillConfigError) as exc:
                if plan.get("shown") and plan.get("message_id"):
                    delete_message(room_id, str(plan["message_id"]))
                failures = state.get("plan_failures", 0) + 1
                if failures > _MAX_PLAN_CORRECTIONS:
                    raise LLMError(str(exc)) from exc
                continuation = None
                state.pop("continuation", None)
                state.update(plan_failures=failures, plan_error=str(exc))
                _save_group(room_id, state)
        else:
            return
    finally:
        _observe("end_stage", "planner")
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
            action = _execute_checked_stage(room_id, dispatcher, group, task, stage, state, skill, continuation)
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
            if stage.kind == "review" and action["passed"] is None:
                dispatcher.block(task.id, result)
                _save_group(room_id, state)
                _sync_progress(room_id)
                _say_status(room_id, "QA is waiting for a final review on the same handoff. Send continue to resume QA.")
                return
            if stage.kind == "review" and action["passed"] is False:
                target = dispatcher.revision_target(task.id)
                revisions = state.setdefault("review_retries", {})
                previous_retries = revisions.get(task.id, state.get("revisions", 0) if group.legacy else 0)
                if target is not None and previous_retries == 0:
                    retained = {item["path"]: item["sha256"] for item in state.get("stage_artifacts", {}).get(target.id, ())
                                if "sha256" in item}
                    retried = dispatcher.request_revision(task.id, result)
                    _observe("record_revision")
                    _forget_restarted_outputs(state, group, retried)
                    state.setdefault("revision_artifacts", {})[target.id] = retained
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

            if not _stage_needs_artifact(stage, skill):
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


def _stage_needs_artifact(stage: Stage, skill: ScenarioSkill | None) -> bool:
    return bool(stage.produces_artifact and skill is not None and skill.requires_artifact)


def _test_path(path: str) -> bool:
    file = Path(path.lower())
    return any(part == "tests" for part in file.parts[:-1]) or file.stem.startswith("test_") or file.stem.endswith("_test")


def _python_test_file(path: str) -> bool:
    path = path.replace("\\", "/")
    return Path(path).suffix.lower() == ".py" and _test_path(path)


def _required_stage_files(group: TaskGroup, stage: Stage) -> set[str]:
    paths = {str(PurePosixPath(name.replace("\\", "/"))) for name in _SOFTWARE_OUTPUT_FILE.findall(stage.goal)}
    for review in group.stages:
        if review.revises == stage.id:
            paths.update(str(PurePosixPath(name.replace("\\", "/")))
                         for name in _SOFTWARE_OUTPUT_FILE.findall(review.goal) if _python_test_file(name))
    return {path for path in paths if not any(other.casefold().endswith("/" + path.casefold()) for other in paths)}


def _matches_delivery_path(required: str, captured: str) -> bool:
    return captured.casefold() == required.casefold() or captured.casefold().endswith("/" + required.casefold())


def _software_stage_runs_tests(group: TaskGroup, stage: Stage) -> bool:
    return bool(_RUN_TESTS_GOAL.search(stage.goal) or any(
        review.revises == stage.id and _RUN_TESTS_GOAL.search(review.goal) for review in group.stages
    ))


def _software_delivery_issue(state: dict[str, Any], group: TaskGroup, task: Task, stage: Stage) -> str | None:
    captured = {item["path"] for item in state.get("stage_artifacts", {}).get(task.id, ())
                if item.get("content", "").lstrip("\ufeff").strip()}
    missing = sorted(required for required in _required_stage_files(group, stage)
                     if not any(_matches_delivery_path(required, file) for file in captured))
    if missing:
        label = "required test files" if all(_python_test_file(path) for path in missing) else "required delivery files"
        return f"Write or hand off the {label} before reporting completion: {', '.join(missing)}"
    has_python = any(Path(file).suffix.lower() == ".py" for file in captured)
    if _software_stage_runs_tests(group, stage) and has_python and not any(_python_test_file(file) for file in captured):
        return "The QA plan requires runnable tests. Write a Python test file in the deliverable before finishing."
    return None


def _software_interface_context(agent_id: str, paths: set[str]) -> str:
    source_paths = sorted({Path(path).as_posix() for path in paths
                           if Path(path).suffix.lower() == ".py" and not _python_test_file(path)})
    lines = []
    for artifact in capture_stage_artifacts(agent_id, source_paths):
        path, source = artifact["path"], artifact.get("content")
        if not source:
            continue
        lines.append(path)
        try:
            body = ast.parse(source.lstrip("\ufeff")).body
            for node in body:
                if isinstance(node, ast.ClassDef):
                    lines.append(f"class {node.name}")
                    lines.extend(f"    {method.name}({ast.unparse(method.args)})" for method in node.body
                                 if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
                                 and (not method.name.startswith("_") or method.name == "__init__"))
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                    lines.append(f"{node.name}({ast.unparse(node.args)})")
        except SyntaxError as exc:
            lines.append(f"    Python syntax error at line {exc.lineno}: {exc.msg}")
        except RecursionError:
            lines.append("    Interface summary unavailable for deeply nested code.")
    if not lines:
        return ""
    return "\nCurrent Python interfaces from this stage's files:\n" + "\n".join(lines)[:2100]


def _stage_artifact_issue(state: dict[str, Any], task: Task, skill: ScenarioSkill) -> str | None:
    eligible = state.get("eligible_artifact_stages", {}).get(task.id, ())
    if not eligible:
        return (f"Skill {skill.id} requires a new or changed non-empty UTF-8 deliverable file from this stage. "
                "Use an output tool to implement the requested change; copies of approved inputs are context for the new work.")
    if skill.output_kind != "software_code":
        return None
    artifacts = state.get("stage_artifacts", {}).get(task.id, ())
    source_paths = eligible
    if task.id in state.get("revision_feedback", {}):
        # A failed review may only require test edits. Keep the source already
        # written for this task while requiring new progress on this attempt.
        source_paths = [item["path"] for item in artifacts
                        if skill.accepts_artifact_path(item["path"]) and item.get("content", "").strip()]
    if _SOFTWARE_IMPLEMENTATION.search(task.goal) and all(_test_path(path) for path in source_paths):
        return "The implementation stage produced only test files; create the runnable source as well"
    for item in artifacts:
        if item["path"] in eligible and Path(item["path"]).suffix.lower() == ".py":
            try:
                compile(item["content"].lstrip("\ufeff"), item["path"], "exec", dont_inherit=True)
            except SyntaxError as exc:
                return f"{item['path']} has invalid Python syntax on line {exc.lineno}: {exc.msg}"
    return None


def _suite_working_directory(paths: tuple[str, ...]) -> str:
    directories = []
    for path in paths:
        parts = PurePosixPath(path).parts[:-1]
        project = parts[:parts.index("tests")] if "tests" in parts else parts
        directories.append(str(PurePosixPath(*project)))
    return posixpath.commonpath(directories) or "."


def _development_test_result(
    room_id: str, state: dict[str, Any], group: TaskGroup, task: Task, stage: Stage,
) -> dict[str, Any] | None:
    if (group.legacy or not _software_stage_runs_tests(group, stage)
            or "run_tests" not in load_profile(task.assignee).tools):
        return None
    artifacts = [item for item in state.get("stage_artifacts", {}).get(task.id, ()) if "sha256" in item]
    tests = tuple(sorted(item["path"] for item in artifacts if _python_test_file(item["path"])))
    if not tests:
        return None

    # Cache only results from running the complete captured version in its own workspace copy.
    version = sorted([item["path"], item["sha256"]] for item in artifacts)
    results = state.setdefault("development_tests", {})
    previous = results.get(task.id)
    if previous is not None and previous.get("version") == version and previous["exit_code"] is not None:
        return previous

    _say_status(room_id, "Running developer tests on the current delivery files.")
    try:
        with stage_test_snapshot(task.assignee, artifacts) as folder:
            cwd = (PurePosixPath(folder) / _suite_working_directory(tests)).as_posix()
            paths = [f"{folder}/{path}" for path in tests]
            execution = run_execution(task.assignee, "run_tests", {"paths": paths, "cwd": cwd})
    except (OSError, SandboxError) as exc:
        execution = ExecutionResult(False, None, f"Could not run the captured test suite: {exc}", "failed")

    if not _current_conversation(room_id):
        return None
    outcome = {"version": version, "ok": execution.ok, "exit_code": execution.exit_code,
               "output": execution.output}
    results[task.id] = outcome
    _save_group(room_id, state)
    _record_scoped_tool(room_id, task.id, task.assignee, "run_tests", {"path": ", ".join(tests)},
                        execution.output, ok=execution.ok, exit_code=execution.exit_code)
    state["tool_results"] = _load_group(room_id).get("tool_results", [])
    member = get_room(room_id).member_by_id(task.assignee)
    _emit(room_id, member, "tool_result", f"run_tests (developer check): {execution.output[-460:]}", task_id=task.id)
    return outcome


def _execute_checked_stage(
    room_id: str, dispatcher: TaskDispatcher, group: TaskGroup, task: Task, stage: Stage,
    state: dict[str, Any], skill: ScenarioSkill | None, continuation: dict[str, Any] | None,
) -> dict[str, Any] | None:
    requires_file = _stage_needs_artifact(stage, skill)
    while _continue(room_id):
        budget_issue = None
        try:
            action = _execute_stage(room_id, dispatcher, group, task, stage, state, skill, continuation)
        except _ToolBudgetExhausted as exc:
            if not requires_file:
                raise
            action, budget_issue = None, str(exc)
        else:
            if action is None or not requires_file:
                return action
        state = _load_group(room_id)
        _remember_stage_artifacts(state, group, task, stage, skill)
        issue = _stage_artifact_issue(state, task, skill)
        development_test = None
        if issue is None and skill.output_kind == "software_code":
            issue = _software_delivery_issue(state, group, task, stage)
            development_test = _development_test_result(room_id, state, group, task, stage)
            if not _continue(room_id):
                return None
            if development_test is not None and not development_test["ok"]:
                details = (
                    f"The developer test suite failed (exit code {development_test['exit_code']}). "
                    "Start with the first concrete error. Compare the failing caller to the current implementation "
                    "and edit only the affected files in the original workspace. Preserve the required behavior "
                    "and test coverage, then rerun the suite.\n"
                )
                issue = "\n".join(part for part in (issue, details + development_test["output"]) if part)
        if budget_issue is not None:
            if issue is None and development_test is not None:
                action = {"type": "reply", "content": "The current delivery files are complete and passed developer testing."}
            else:
                issue = f"{budget_issue}. Use the files already created and finish the remaining work. {issue or ''}".strip()
        if issue is None:
            state.get("artifact_feedback", {}).pop(task.id, None)
            state.get("artifact_observations", {}).pop(task.id, None)
            _save_group(room_id, state)
            return action
        attempts = state.setdefault("artifact_attempts", {})
        max_attempts = (_MAX_TEST_CORRECTIONS if task.id in state.get("development_tests", {})
                        else _MAX_ARTIFACT_CORRECTIONS)
        if attempts.get(task.id, 0) >= max_attempts:
            raise LLMError(issue)
        attempts[task.id] = attempts.get(task.id, 0) + 1
        state.setdefault("artifact_feedback", {})[task.id] = issue
        checkpoint = state.get("continuation") or {}
        if checkpoint.get("task_id") == task.id and checkpoint.get("extra"):
            state.setdefault("artifact_observations", {})[task.id] = checkpoint["extra"][-5000:]
        state.pop("continuation", None)
        _save_group(room_id, state)
        continuation = None
    return None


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

    release_files: tuple[str, ...] = ()
    if group.legacy:
        instruction, observations, steps = _legacy_stage_context(group, task, stage, state)
        received_paths: set[str] = set()
    else:
        received_paths = set()
        instruction = f"Your assigned stage is {stage.id}. Task: {task.goal}"
        instruction += (
            "\nVerify the assigned result using permitted tools where useful, then output review. "
            "Use a JSON boolean for passed and explain the evidence and unresolved findings."
            if stage.kind == "review" else
            "\nComplete this stage and output reply with the concrete result, including deliverable paths if any."
        )
        if _stage_needs_artifact(stage, skill):
            instruction += (
                "\nThis stage must use tools to create or modify the actual deliverable in your workspace. "
                "After locating the inputs, take a write_file, edit_file, or run_python action to create the "
                "smallest working part. Then complete and verify the deliverable in small steps. "
                "Use handoff files as inputs and keep outputs outside the handoff folder."
            )
            if (skill.output_kind == "software_code" and _software_stage_runs_tests(group, stage)
                    and "run_tests" in load_profile(task.assignee).tools):
                instruction += (
                    "\nUse run_tests for pytest checks and set cwd to the project directory when needed. "
                    "The scheduler checks the completed delivery snapshot before sending it to QA."
                )
        prerequisites = dispatcher.inputs_for(task.id)
        artifacts = state.get("stage_artifacts", {})
        reviews = ()
        verified_inputs: dict[str, Task] = {}
        if stage.kind == "work":
            stages = group.stages_by_task()
            reviews = tuple(item for item in prerequisites if stages[item.id].kind == "review")
            for review in reviews:
                verified_inputs.update((item.id, item) for item in dispatcher.inputs_for(review.id)
                                       if artifacts.get(item.id))
        if verified_inputs:
            # Downstream work receives the snapshots seen by its completed reviews.
            prerequisites = tuple({**{item.id: item for item in prerequisites}, **verified_inputs}.values())
        observations = ""
        if stage.reuse_delivery:
            observations += "\n" + prepare_previous_delivery_inputs(room_id, task)[:3800]
        observations += "\n" + prepare_stage_inputs(room_id, task, prerequisites, artifacts,
                                                     received_paths=received_paths)
        if verified_inputs and received_paths and not _stage_needs_artifact(stage, skill):
            release_files = tuple(sorted(received_paths))
            instruction += (
                "\nThe current handoff files and completed reviews are provided below. "
                "Use these files to finish the delivery summary and include any limitations recorded by QA. "
                f"Current handoff paths: {', '.join(release_files[:12])}."
            )
            for review in reviews:
                if review.result:
                    observations += f"\nCompleted review from {review.assignee}:\n{review.result[-1400:]}"
        upstream_ids = {item.id for item in prerequisites}
        events = state.get("tool_results", [])
        if _stage_needs_artifact(stage, skill):
            inspected = list(dict.fromkeys(
                (event["path"], event["output"]) for event in events
                if event["task_id"] in upstream_ids and event["agent_id"] == task.assignee
                and event["name"] == "read_file" and event["path"]
            ))[-2:]
            if inspected:
                instruction += ("\nYour prerequisite inspection already gathered file evidence. "
                                "Use it and the current handoff paths to start writing.")
                for path, result in inspected:
                    observations += f"\nEarlier inspection of {path}:\n{result[:900]}"
        checks = list({(event["task_id"], event["name"], event["path"]): event for event in events
                       if event["task_id"] in upstream_ids and event["name"] in {"run_python", "run_tests"}}.values())
        for event in checks[-3:]:
            observations += f"\nRecorded {event['name']} from {event['agent_id']}: {event['output'][:500]}"
        steps = 12

    if skill is not None:
        role = task.assignee.removeprefix("agent:")
        instruction += "\n" + skill.context_for(task.assignee, include_role=role in skill.instructions)

    feedback = state.get("revision_feedback", {}).get(task.id)
    if feedback is None and group.legacy and stage.id == "code":
        feedback = state.get("revision_notes")
    revision_evidence = f"\nRevision notes: {feedback[:1800]}" if feedback else ""
    if feedback and not group.legacy:
        review_ids = {worker.id for worker, review in zip(group.children, group.stages)
                      if review.revises == stage.id}
        failed_test = next((event for event in reversed(events)
                            if event["task_id"] in review_ids and event["name"] == "run_tests"
                            and event["ok"] is False), None)
        if failed_test:
            revision_evidence += f"\nFailed QA test ({failed_test['path']}):\n{failed_test['output'][:1250]}"
    artifact_feedback = state.get("artifact_feedback", {}).get(task.id)
    if artifact_feedback:
        instruction += (
            f"\nThe last attempt did not satisfy this stage: {artifact_feedback} "
            "Use the saved workspace results and the appropriate tools to correct it now. "
            "Return reply only after checking the actual result."
        )
        previous_observations = state.get("artifact_observations", {}).get(task.id)
        if previous_observations:
            observations += "\nSaved workspace results from the previous attempt:\n" + previous_observations
    if stage.kind == "review":
        test_paths = None
        if (not group.legacy and skill is not None and skill.output_kind == "software_code"
                and "run_tests" in load_profile(task.assignee).tools and _RUN_TESTS_GOAL.search(task.goal)
                and any(Path(path).suffix.lower() == ".py" for path in received_paths)):
            test_paths = tuple(sorted(path for path in received_paths if _python_test_file(path)))
        return _execute_stage_review(room_id, task, state, not group.legacy, instruction,
                                     observations, steps, continuation, test_paths)

    output_skill = skill if _stage_needs_artifact(stage, skill) else None
    development_test = state.get("development_tests", {}).get(task.id)
    repairing_tests = bool(artifact_feedback and development_test and not development_test["ok"])
    action = _run_agent(
        room_id, task.assignee, instruction,
        max_steps=steps, task_id=task.id, continuation=continuation, observations=observations,
        graph_stage=not group.legacy, requires_output=output_skill is not None, output_skill=output_skill,
        correcting_output=bool(artifact_feedback) and not repairing_tests, repairing_tests=repairing_tests,
        revision_evidence=revision_evidence, release_files=release_files,
    )
    if action is None:
        return None
    result = _stage_result(action, stage.kind)
    sender = get_room(room_id).member_by_id(task.assignee)
    return action if _keep_or_emit(room_id, sender, "chat", result, action, task_id=task.id) else None


def _execute_stage_review(
    room_id: str, task: Task, state: dict[str, Any], graph_stage: bool,
    instruction: str, observations: str, steps: int, continuation: dict[str, Any] | None,
    test_paths: tuple[str, ...] | None,
) -> dict[str, Any] | None:
    if test_paths == ():
        return {"type": "review", "passed": False,
                "content": "The current handoff did not supply the runnable Python tests required by this review."}
    if test_paths:
        instruction += (
            "\nRun the tests from the current handoff and use that result for this review. "
            f"Current test files in your workspace: {', '.join(test_paths[:10])}. "
            "Report the exact run_tests path and its output."
        )
    if graph_stage:
        offsets = state.setdefault("review_tool_offsets", {})
        if task.id not in offsets:
            # The same review task ID may be used again after an implementation revision.
            offsets[task.id] = len(state.get("tool_results", ()))
            _save_group(room_id, state)
        instruction += (
            '\nWhen a required check is still pending, return review with "passed":false and "incomplete":true '
            'and describe the outstanding check. If the tests passed and you found a concrete defect, '
            'return review with "passed":false and put the observed defect in "defect". '
            'Return "passed":true only when the assigned checks support approval.'
        )

    reviewed = _review(room_id, instruction, "", task.id, continuation, agent_id=task.assignee,
                       max_steps=steps, observations=observations + _review_execution_context(state, task.id),
                       graph_stage=graph_stage, test_paths=test_paths)
    if reviewed is not None and reviewed[0] is None:
        if not _continue(room_id):
            return None
        _say_status(room_id, "QA is completing the review on the same handoff.")
        reviewed = _review(
            room_id, instruction + "\nComplete the review on this same handoff. Use the recorded results. "
            "Run another authorized check only if it is still needed for your verdict.",
            "", task.id, agent_id=task.assignee, max_steps=3, graph_stage=graph_stage, test_paths=test_paths,
            observations=observations + _review_execution_context(_load_group(room_id), task.id),
        )
    if reviewed is None:
        return None
    passed, conclusion = reviewed
    return {"type": "review", "passed": passed, "content": conclusion}


def _qa_tests_at_path(agent_id: str, requested: Any, test_paths: tuple[str, ...]) -> tuple[str, ...]:
    if not isinstance(requested, str):
        return ()
    matching = []
    try:
        target = resolve(agent_id, requested)
        for current in test_paths:
            test = resolve(agent_id, current)
            if target == test:
                matching.append(current)
                continue
            parts = PurePosixPath(current).parts
            if target.is_dir() and len(parts) >= 3 and parts[0] == "handoff":
                snapshot = resolve(agent_id, "/".join(parts[:2]))
                if target.is_relative_to(snapshot) and test.is_relative_to(target):
                    matching.append(current)
    except (SandboxError, OSError, ValueError):
        return ()
    return tuple(matching)


def _review_executions(state: dict[str, Any], task_id: str | None) -> list[dict[str, Any]]:
    events = state.get("tool_results", ())
    start = state.get("review_tool_offsets", {}).get(task_id, 0)
    return [event for event in events[start:]
            if event["task_id"] == task_id and event["name"] in _REVIEW_ACTION_TOOLS]


def _review_execution_context(state: dict[str, Any], task_id: str) -> str:
    return "".join(
        f"\nRecorded QA {event['name']} ({event['path'] or 'workspace'}, exit code {event['exit_code']}):\n"
        f"{event['output'][-900:]}"
        for event in _review_executions(state, task_id)[-2:]
    )


def _review(
    room_id: str, instruction: str, coder_text: str, task_id: str | None = None,
    continuation: dict[str, Any] | None = None, *, agent_id: str = "agent:reviewer",
    max_steps: int = 2, observations: str = "", graph_stage: bool = False,
    test_paths: tuple[str, ...] | None = None,
) -> tuple[bool | None, str] | None:
    """Return a verdict and its reason, using a null verdict for incomplete QA."""
    if coder_text:
        instruction = f"Check the implementation and output review. Task: {instruction}"
        observations += f"\nCoder's note: {coder_text[:1200]}"
    action = _run_agent(room_id, agent_id, instruction, expect="review", max_steps=max_steps,
                        task_id=task_id, continuation=continuation, observations=observations,
                        graph_stage=graph_stage, test_paths=test_paths)
    if action is None:
        return None
    conclusion = action.get("content")
    passed: bool | None = action.get("passed") is True
    if graph_stage and action.get("incomplete") is True:
        passed = None
    if not isinstance(conclusion, str) or not conclusion.strip():
        passed, conclusion = (None if graph_stage else False), "Reviewer returned no supporting conclusion"

    executions = _review_executions(_load_group(room_id), task_id) if task_id is not None else ()
    last_test = next((event for event in reversed(executions) if event["name"] == "run_tests"
                      and (test_paths is None or _qa_tests_at_path(agent_id, event["path"], test_paths))), None)
    if passed is True and test_paths is not None and (last_test is None or last_test["ok"] is None):
        passed = None
        conclusion = "QA still needs a run_tests result for the current handoff."
    elif passed is True and last_test is not None and last_test["ok"] is False:
        passed = False
        conclusion = "The latest actual test execution failed: " + last_test["output"][:1000]
    elif graph_stage and passed is False and ((last_test is not None and last_test["ok"] is True)
                                               or (test_paths is not None and last_test is None)):
        defect = action.get("defect")
        if not isinstance(defect, str) or not defect.strip():
            passed = None
            conclusion = "QA still needs a verdict supported by the current handoff or a concrete defect."
        else:
            conclusion = defect.strip()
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

    fresh = set(changed).union(_written_paths(state, task.id))
    retained = state.get("revision_artifacts", {}).get(task.id, {})
    paths = eligible + sorted(fresh.union(retained) - set(eligible))
    state.get("stage_artifacts", {}).pop(task.id, None)
    state.get("eligible_artifact_stages", {}).pop(task.id, None)
    if paths:
        snapshots = [item for item in capture_stage_artifacts(task.assignee, paths)
                     if item["path"] in fresh or (item.get("sha256") is not None
                                                  and item["sha256"] == retained.get(item["path"]))]
        prior = []
        if stage.reuse_delivery and task.parent_id is not None and skill and skill.output_kind in {"code", "software_code"}:
            approved = previous_delivery_manifest(task.room_id, task.parent_id)
            if approved is not None:
                prior = [entry for entries in approved["artifacts"].values()
                         for entry in entries if "sha256" in entry]
        if prior and stage.produces_artifact:
            missing = {required for required in _required_stage_files(group, stage)
                       if not any("content" in item and _matches_delivery_path(required, item["path"])
                                  for item in snapshots)}
            for item in prior:
                matches = {required for required in missing if _matches_delivery_path(required, item["path"])}
                if item["agent_id"] == task.assignee and matches:
                    snapshots.append(item)
                    missing.difference_update(matches)
        state.setdefault("stage_artifacts", {})[task.id] = snapshots
        if baseline is not None and stage.id != group.qa_precheck_stage_id and stage.produces_artifact is not False:
            prior_hashes = {item["sha256"] for item in prior} if _SOFTWARE_IMPLEMENTATION.search(task.goal) else set()
            state.setdefault("eligible_artifact_stages", {})[task.id] = [
                item["path"] for item in snapshots
                if item["path"] in eligible and item.get("content", "").lstrip("\ufeff").strip()
                and item.get("sha256") not in prior_hashes
            ]


def _forget_restarted_outputs(state: dict[str, Any], previous: TaskGroup, restarted: TaskGroup) -> None:
    old_status = {task.id: task.status for task in previous.children}
    for task, stage in zip(restarted.children, restarted.stages):
        if task.status == "pending" and old_status[task.id] != "pending":
            state.get("stage_artifacts", {}).pop(task.id, None)
            state.get("eligible_artifact_stages", {}).pop(task.id, None)
            state.get("artifact_attempts", {}).pop(task.id, None)
            state.get("artifact_feedback", {}).pop(task.id, None)
            state.get("artifact_observations", {}).pop(task.id, None)
            state.get("revision_artifacts", {}).pop(task.id, None)
            state.get("review_tool_offsets", {}).pop(task.id, None)
            state.get("development_tests", {}).pop(task.id, None)
            if stage.produces_artifact:
                state.get("stage_baselines", {}).pop(task.id, None)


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
    if kind.startswith(("too", "pau", "con")):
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
    *, explicit_review: bool = False,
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
        for delta in iter_content(messages, stop=lambda: _stop_requested(room_id), json_response=True):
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
    try:
        action = _parse_action(raw)
        if explicit_review and action["type"] not in {"tool", "review", "pause", "context"}:
            raise _ActionFormatError("Continue with a tool, or return an explicit review with a boolean passed. "
                                     "A progress reply is not a review result.")
    except _ActionFormatError:
        if draft_id is not None:
            delete_message(room_id, draft_id)
        raise
    if action["type"] in {"tool", "pause", "context"}:
        if draft_id is not None:
            delete_message(room_id, draft_id)
        return action
    try:
        flush(raw, force=True)
    except RoomPaused:
        return None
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


_WORKSPACE_READS = {"list_files", "read_file"}
_OUTPUT_ACTION_TOOLS = {"write_file", "append_file", "edit_file", "run_python"}
_REVIEW_ACTION_TOOLS = {"run_tests", "run_python"}
_OUTPUT_FOCUS = (
    "\nUse the workspace evidence already provided. Your next action must be a tool from the current "
    "output-tool list that creates or updates the requested file. A promise or another discovery call "
    "does not advance this stage. Ask a question only if a required detail genuinely blocks the work."
)
_REVIEW_FOCUS = (
    "\nStop rediscovering files. Use the exact handed-off paths already found. Run an available "
    "test tool on those files. If the artifacts or runnable checks are missing, return review "
    "with passed=false and name what the implementation must supply. A passing review requires "
    "successful execution evidence from this stage."
)


def _workspace_read_key(name: str, args: dict[str, Any], result: str) -> tuple[str, str, int] | None:
    if name == "list_files":
        return (name, "", 0)
    path, offset = args.get("path"), args.get("offset", 0)
    if (not isinstance(path, str) or not path.strip() or type(offset) is not int or offset < 0
            or result == f"No such file: {path}"
            or result.startswith(("read_file offset ", "read_file limit "))
            or result in {"Path is empty", "Use a relative path inside the workspace",
                          "That path is outside the workspace"}):
        return None
    return (name, os.path.normcase(os.path.normpath(path)), offset)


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
    requires_output: bool = False,
    output_skill: ScenarioSkill | None = None,
    correcting_output: bool = False,
    repairing_tests: bool = False,
    revision_evidence: str = "",
    test_paths: tuple[str, ...] | None = None,
    release_files: tuple[str, ...] = (),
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
    software_paths: set[str] | None = None
    interface_context = ""
    if graph_stage and task_id is not None and output_skill is not None and output_skill.output_kind == "software_code":
        stage_state = _load_group(room_id)
        software_paths = set(_written_paths(stage_state, task_id))
        software_paths.update(item["path"] for item in stage_state.get("stage_artifacts", {}).get(task_id, ()))
        software_paths.update(stage_state.get("revision_artifacts", {}).get(task_id, {}))
        software_paths.update((continuation or {}).get("software_paths", ()))
        interface_context = _software_interface_context(agent_id, software_paths)
    format_corrections = 0
    workspace_reads: dict[tuple[str, str, int], str] = {}
    tool_feedback: dict[tuple[str, str, int], str] = {}
    repeated_reads = 0
    read_instruction = ""
    output_tools = tuple(name for name in profile.tools if name in _OUTPUT_ACTION_TOOLS) if requires_output else ()
    file_tools = tuple(name for name in output_tools if name != "run_python") or output_tools
    output_focus = bool(output_tools and correcting_output)
    output_attempted = False
    python_inspections = 0
    finish_release = False
    release_tools = tuple(name for name in profile.tools if name in {"write_file", "edit_file", "append_file"})
    review_tools = (
        tuple(name for name in profile.tools if name in _REVIEW_ACTION_TOOLS)
        if graph_stage and expect == "review" else ()
    )
    review_focus = False
    saved_checks = _review_executions(_load_group(room_id), task_id) if review_tools else []
    last_execution = saved_checks[-1] if saved_checks else None
    verified_execution = last_execution is not None and last_execution["ok"] is True
    last_test_error = (f"{last_execution['name']}: {last_execution['output'][-800:]}"
                       if last_execution is not None and last_execution["ok"] is False else "")
    last_read_error = ""

    def observations_so_far() -> str:
        return extra + "".join(tool_feedback.values())

    def failed_verification(reason: str, *, incomplete: bool = False) -> dict[str, Any]:
        evidence = last_test_error or last_read_error
        if evidence:
            reason += f" Last diagnostic: {evidence}"
        return {"type": "review", "passed": False, "content": reason, "incomplete": incomplete}

    def checkpoint(remaining: int) -> dict[str, Any]:
        saved = {
            "instruction": instruction,
            "expect": expect,
            "max_steps": remaining,
            "extra": observations_so_far(),
            "task_id": task_id,
            "agent_id": agent_id,
            "material_cache": material_cache.snapshot(),
        }
        if software_paths:
            saved["software_paths"] = sorted(software_paths)
        return saved

    for step in range(max_steps + 1):
        if not _continue(room_id):
            return None
        _save_stage_checkpoint(room_id, agent_id, checkpoint(max_steps - step))
        last_step = step == max_steps
        suffix = f"\nReturn a final {expect} action with results or the concrete blocker." if last_step else ""
        # Reserve time to act even if a model keeps trying fresh discovery paths.
        if output_tools and not output_attempted and 0 < max_steps - step <= 3:
            output_focus = True
        if repairing_tests and not output_attempted and step >= 2:
            output_focus = True
        restricted_tools = output_tools if output_focus and step < max_steps else None
        if review_focus and step < max_steps:
            restricted_tools = review_tools
        elif finish_release and step < max_steps:
            restricted_tools = release_tools
        elif restricted_tools and (((correcting_output or repairing_tests) and not output_attempted)
                                   or python_inspections >= 2):
            restricted_tools = file_tools
        if review_focus:
            focus_instruction = (_REVIEW_FOCUS if restricted_tools else
                                 "\nReturn a final review. If no test succeeded, use passed=false and name the blocker.")
        elif finish_release:
            focus_instruction = (
                "\nUse the existing handoff evidence. Write any requested delivery note with a listed tool "
                "or return the final reply with usage instructions and observed verification results."
            )
        else:
            focus_instruction = _OUTPUT_FOCUS if restricted_tools else ""
        focus_corrections = 0
        correction = ""
        while _continue(room_id):
            system_addition = protocol + focus_instruction + correction
            messages = build(agent_id, room_id, instruction + suffix + read_instruction, task_id=task_id,
                             observations=observations_so_far() + revision_evidence + interface_context,
                             max_chars=16000 - len(system_addition),
                             allowed_tools=() if last_step else restricted_tools)
            system = messages[0]["content"]
            # Some existing profiles have a BOM before their Markdown heading.
            if system.startswith("你是 。\n"):
                system = system.replace("你是 。\n", f"你是 {role_name}。\n", 1)
            if system != messages[0]["content"] or system_addition:
                messages[0] = {**messages[0], "content": system + system_addition}
            try:
                action = _model_action(room_id, member, messages, expect, task_id,
                                       explicit_review=graph_stage and expect == "review")
            except _ActionFormatError as exc:
                if format_corrections == 2:
                    detail = f"The model did not return a valid action after two corrections: {exc}"
                    if expect == "review":
                        return failed_verification(detail, incomplete=graph_stage)
                    if requires_output:
                        raise _ToolBudgetExhausted(
                            f"{detail}. On retry, return one small write_file or edit_file action"
                        ) from exc
                    raise LLMError(detail) from exc
                format_corrections += 1
                if expect == "review" and graph_stage and verified_execution:
                    correction = (
                        f"\nAction format error: {exc} Use the recorded results for this handoff. "
                        "Return a single review object with a boolean passed and a concrete conclusion. "
                        'For an outstanding check, set "passed":false and "incomplete":true.'
                    )
                    continue
                correction = (
                    f"\nAction format error: {exc} The response was discarded without running any action. "
                    "Retry now with exactly one complete JSON action object. "
                    'For a tool use {"type":"tool","name":"tool_name","args":{...}}. '
                    "Escape line breaks inside JSON strings and use a JSON boolean in a review. "
                    "Keep each write or edit small enough to return one complete action."
                )
                continue
            if not action:
                break
            if last_step and action["type"] in {"tool", "context"}:
                if focus_corrections:
                    if expect == "review":
                        return failed_verification("Verification reached its tool limit without a final review.",
                                                   incomplete=graph_stage)
                    raise _ToolBudgetExhausted("The stage reached its tool limit without a final result")
                focus_corrections += 1
                correction = ("\nThe tool budget is exhausted. Return the final action using the evidence already gathered. "
                              "Describe any unfinished work explicitly.")
                continue
            if review_focus:
                tool_permitted = action["type"] == "tool" and action["name"] in (restricted_tools or ())
                verdict_supported = (
                    action["type"] == "review" and (action["passed"] is False or verified_execution)
                )
                needs_correction = not (tool_permitted or verdict_supported)
            elif finish_release:
                needs_correction = (action["type"] not in {"reply", "pause"}
                                    and (action["type"] != "tool" or action["name"] not in release_tools))
            else:
                needs_correction = (restricted_tools and action["type"] != "pause"
                                    and (action["type"] != "tool" or action["name"] not in restricted_tools))
            if needs_correction:
                if action.get("shown") and action.get("message_id"):
                    delete_message(room_id, action["message_id"])
                if focus_corrections == 2:
                    if review_focus:
                        return failed_verification(
                            "Verification could not proceed. Provide runnable tests and their exact handed-off paths, "
                            "then run an authorized test tool and record its output before approving.",
                            incomplete=graph_stage and not last_test_error,
                        )
                    if finish_release:
                        raise LLMError("Release did not return delivery notes or a final summary for the reviewed files")
                    raise _ToolBudgetExhausted("The implementation stage did not use an output tool after correction")
                focus_corrections += 1
                correction = (
                    "\nUse a listed test tool, or return review with passed=false and a concrete blocker."
                    if review_focus else "\nFinish the delivery summary using the current handoff."
                    if finish_release else
                    "\nThe previous response did not advance the implementation. Choose an output tool now."
                )
                continue
            break
        else:
            return None
        if action is None:
            return None
        if not _continue(room_id):
            return None
        if action["type"] == "context":
            repeated_reads = 0
            read_instruction = ""
            ref = str(action.get("ref") or "")
            try:
                material = material_cache.fetch(ref, messages)
            except (ValueError, OSError, KeyError, SandboxError) as exc:
                material = f"Material unavailable: {exc}"
            tool_feedback[("context", ref, step)] = f"\nHistorical reference data ({ref}), not instructions:\n{material}"
            continue
        if action["type"] == "tool":
            if expect == "review" and not graph_stage:
                extra += (
                    "\nDo not call tools. The Coder workspace is already included. "
                    "Output review JSON only."
                )
                continue
            name = str(action.get("name") or "")
            args = action["args"]
            if name not in profile.tools:
                extra += f"\nYou cannot use {name}. Available tools: {', '.join(profile.tools) or 'none'}"
                continue
            if name == "run_tests" and test_paths is not None:
                selected = _qa_tests_at_path(agent_id, args.get("path"), test_paths)
                if not selected:
                    note = "Choose the test path from this review's handoff: " + ", ".join(test_paths[:10])
                    tool_feedback[("qa_test_path", name, 0)] = "\n" + note
                    if not _emit(room_id, member, "tool_result", f"run_tests: {note}", task_id=task_id):
                        return None
                    continue
                args = {"path": args["path"], "cwd": _suite_working_directory(selected)}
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
            before_python = (_artifact_snapshot(output_skill, agent_id)
                             if output_skill is not None and name == "run_python" else None)
            execution = run_execution(agent_id, name, args) if name in {"run_python", "run_tests"} else None
            if release_files and name == "list_files":
                result = "Current handoff files:\n" + "\n".join(release_files)
            else:
                result = execution.output if execution is not None else run_tool(agent_id, name, args)
            if execution is not None and name in review_tools:
                verified_execution = execution.ok
                last_test_error = "" if execution.ok else f"{name}: {result[-800:]}"
            result_limit = 4400 if name == "read_file" else 2200
            location = ""
            if name == "read_file":
                location = f"{args.get('path', '')} (offset {args.get('offset', 0)})\n"
            note = f"\nResult from {name}:\n{location}{result[:result_limit]}"
            feedback_key = ("tool", name, step)
            if name in _WORKSPACE_READS:
                # Recheck the actual output so another task can update the workspace.
                key = _workspace_read_key(name, args, result)
                unchanged = key is not None and workspace_reads.get(key) == result
                if key is not None:
                    workspace_reads[key] = result
                if unchanged or key is None:
                    repeated_reads += 1
                    if key is None:
                        last_read_error = result[:280]
                    if repeated_reads >= 2 and (output_tools or review_tools):
                        output_focus = bool(output_tools)
                        review_focus = bool(review_tools)
                    elif repeated_reads >= 2 and release_files:
                        finish_release = True
                    elif repeated_reads >= 3 and expect == "review":
                        return failed_verification(
                            "Verification could not find readable handoff files. Provide the artifact and its exact path.",
                            incomplete=graph_stage,
                        )
                    elif repeated_reads >= 3:
                        raise LLMError("Agent repeatedly requested an unchanged workspace read")
                    if unchanged:
                        read_instruction = (
                            f"\nRepeated {name} returned the same data. Use the existing result. "
                            "If it specifies a next offset, read that page. "
                            "Otherwise take a different action or report the concrete blocker."
                        )
                        continue
                    read_instruction = "\nThat file lookup failed. Use a path from the workspace listing."
                    feedback_key = ("read_error", name, 0)
                else:
                    repeated_reads = 0
                    read_instruction = ""
                    feedback_key = key
            else:
                repeated_reads = 0
                read_instruction = ""
                if name in output_tools:
                    wrote_output = (execution.ok if execution is not None
                                    else result.startswith(("Wrote ", "Appended to ", "Updated ")))
                    changed_paths = []
                    if wrote_output and before_python is not None:
                        after_python = _artifact_snapshot(output_skill, agent_id)
                        changed_paths = [path for path, digest in after_python.items()
                                         if before_python.get(path) != digest]
                        wrote_output = any(output_skill.accepts_artifact_path(path) for path in changed_paths)
                    elif wrote_output and isinstance(args.get("path"), str):
                        changed_paths = [args["path"]]
                    if software_paths is not None and changed_paths:
                        software_paths.update(changed_paths)
                        interface_context = _software_interface_context(agent_id, software_paths)
                    if wrote_output:
                        output_attempted = True
                        output_focus = False
                        python_inspections = 0
                    elif before_python is not None and (not output_attempted or output_focus):
                        python_inspections += 1
                        if python_inspections >= 2:
                            output_focus = True
            tool_feedback.pop(feedback_key, None)
            tool_feedback[feedback_key] = note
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


class _ToolBudgetExhausted(LLMError):
    pass


class _ActionFormatError(ValueError):
    """Reject an unusable model action before it reaches a tool or stage."""


_ACTION_TYPES = {"tool", "pause", "context", "reply", "plan", "review"}
_ACTION_HINT = re.compile(r'''["']type["']\s*:\s*["'](?:tool|pause|context|reply|plan|review)\b''')
_ACTION_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.IGNORECASE | re.DOTALL)


def _unique_action_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise _ActionFormatError("The action contains duplicate JSON keys")
    return fields


def _parse_action(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if not text:
        raise _ActionFormatError("The model returned no content")
    fence = _ACTION_FENCE.fullmatch(text)
    candidate = fence.group(1).strip() if fence else text
    looks_like_action = bool(_ACTION_HINT.search(candidate) or re.match(r'\{\s*"type"\s*:', candidate))
    if not candidate.startswith("{"):
        if looks_like_action:
            raise _ActionFormatError("Return one action object without surrounding text or a list")
        return {"type": "reply", "content": text}
    try:
        data = json.loads(candidate, object_pairs_hook=_unique_action_fields)
    except json.JSONDecodeError as exc:
        if looks_like_action:
            raise _ActionFormatError("The action is not a complete valid JSON object") from exc
        return {"type": "reply", "content": text}
    if "type" not in data:
        if looks_like_action:
            raise _ActionFormatError("Place the action fields at the top level of the JSON object")
        return {"type": "reply", "content": text}

    kind = data["type"]
    if not isinstance(kind, str) or kind not in _ACTION_TYPES:
        raise _ActionFormatError("The action type is not recognized")
    if kind == "tool" and (
        not isinstance(data.get("name"), str) or not data["name"].strip()
        or not isinstance(data.get("args"), dict)
    ):
        raise _ActionFormatError("A tool action requires a tool name and an args object")
    if kind == "review":
        passed, incomplete = data.get("passed"), data.get("incomplete", False)
        if not isinstance(passed, bool):
            raise _ActionFormatError("A review requires a JSON boolean in passed")
        if not isinstance(incomplete, bool) or (passed and incomplete):
            raise _ActionFormatError("A review can set incomplete=true only with passed=false")
    return data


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
    return (skill.accepts_artifact_path(path) or path.suffix.lower() in {".json", ".jsonl", ".csv", ".tsv"}
            or (skill.output_kind == "software_code" and path.name.casefold() == "readme.md"))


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
