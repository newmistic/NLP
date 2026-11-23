"""把群里的任务按角色派下去，并在需要人的时候停下来。"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any

from src.agents import load_profile
from src.context import build
from src.evolution import TaskTrace, record_episode, record_failure, record_tool_result, update_memory
from src import llm as llm_api
from src.llm import LLMError, iter_content
from src.materials import MaterialCache
from src.models import Member, Room, Task
from src.sandbox import workspace
from src.session import store
from src.session.api import (
    get_room,
    list_messages,
    list_tasks,
    pause_room,
    post_message,
    set_status,
)
from src.stage_handoffs import capture_stage_artifacts
from src.task_dispatcher import DispatchError, TaskDispatcher
from src.tools import GATED, run as run_tool, run_execution

class _Turn:
    request_id: str | None = None


_turn = _Turn()
_stops: dict[str, threading.Event] = {}
_jobs: dict[str, threading.Thread] = {}
_jobs_lock = threading.Lock()
_live = False
_YES = re.compile(r"\byes\b", re.IGNORECASE)
_NO = re.compile(r"\bno\b", re.IGNORECASE)

_FALLBACK = {
    "software": (
        ("build", "agent:dev", "Build the requested software and explain how to run it.", "work", ()),
        ("check", "agent:qa", "Test the software from the user's point of view and report defects.", "review", ("build",)),
        ("ship", "agent:release", "Write release notes for the runnable version.", "work", ("check",)),
    ),
    "newsroom": (
        ("report", "agent:reporter", "Investigate and write the draft.", "work", ()),
        ("check", "agent:fact_checker", "Check the claims and sources in the draft.", "review", ("report",)),
        ("edit", "agent:editor", "Turn the checked draft into a piece ready to publish.", "work", ("check",)),
    ),
    "fund": (
        ("research", "agent:research", "Research the question and write down the evidence.", "work", ()),
        ("risk", "agent:risk", "Check whether the proposal matches the client's risk tolerance.", "review", ("research",)),
        ("explain", "agent:marketing", "Write an explanation or presentation the client can understand.", "work", ("risk",)),
    ),
}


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
            _status(room_id, get_room(room_id).status, f"Failed: {exc}")

    with _jobs_lock:
        if running(room_id):
            return
        _stops[room_id] = threading.Event()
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
    _stops.setdefault(room_id, threading.Event())
    _turn.request_id = latest.id
    try:
        if latest.kind == "answer":
            _resume(room_id, latest.content)
        elif room.kind == "private":
            _run_private(room_id)
        else:
            _begin_group(room_id)
    except LLMError as exc:
        agent = _agent_id(room)
        if agent:
            record_failure(agent, room_id, str(exc))
        _status(room_id, room.status, f"Failed: {exc}")
    finally:
        _turn.request_id = None
        _stops.pop(room_id, None)


def _run_private(room_id: str) -> None:
    room = get_room(room_id)
    agent = next(member for member in room.members if member.kind == "agent")
    action = _run_agent(
        room_id, agent.id, "Reply to the latest human message. Stay in your role.", post=False,
    )
    if action is None:
        return
    _emit(room_id, agent, "chat", _text(action), None, thought_ms=action.get("_thought_ms"))
    record_episode(room_id, "done")


def _begin_group(room_id: str) -> None:
    room = get_room(room_id)
    if room.status != "active":
        _status(room_id, "active", "Next task")
        room = get_room(room_id)
    if room.scene.split(":")[-1] == "newsroom":
        from src import newsroom_workflow

        if newsroom_workflow.applies_to(room):
            newsroom_workflow.start(room_id)
            return
    coordinator = _coordinator(room)
    plan = _plan(room_id, coordinator)
    if plan is None:
        return
    try:
        group = TaskDispatcher(room_id).create(plan, coordinator_id=coordinator.id)
    except DispatchError as exc:
        _status(room_id, room.status, f"Failed: {exc}")
        return
    state = {
        "parent_id": group.parent.id,
        "revised": False,
        "review_passed": True,
        "recorded": False,
        "wait": None,
        "tool_outputs": [],
        "material_cache": {},
    }
    if plan.get("fund_proposal") is True:
        state.update(fund_proposal=True, review_passed=False, stage_artifacts={}, events={},
                     use_web_sources=plan["use_web_sources"], search_query=plan["search_query"],
                     revision="", revision_count=0)
    _save(room_id, state)
    _emit(room_id, coordinator, "task", str(plan.get("summary") or ""), group.parent.id)
    if state.get("fund_proposal"):
        from src import newsroom_workflow

        newsroom_workflow._drive(room_id, state)
    else:
        _drive(room_id)


def _drive(room_id: str) -> None:
    state = _load(room_id)
    dispatcher = TaskDispatcher.load(room_id, state["parent_id"])
    fund = get_room(room_id).scene.split(":")[-1] == "fund"
    while True:
        if _stopped(room_id):
            _status(room_id, get_room(room_id).status, "Paused.")
            return
        task = dispatcher.start_next()
        if task is None:
            _ask_deliver(room_id, state)
            return
        stage = dispatcher.stage_for(task.id)
        current_files = []
        for upstream in dispatcher.inputs_for(task.id):
            _handoff(upstream.assignee, task.assignee, upstream.id)
            if fund and stage.kind == "review":
                current_files.extend(f'handoff/{upstream.id}/{entry["path"]}'
                                     for entry in _fund_stage_artifacts(room_id, upstream))
        _announce(room_id, task)
        action = _stage_action(room_id, task, stage, current_files=current_files)
        if action is None:
            if get_room(room_id).pause is None and _stopped(room_id):
                dispatcher.block(task.id, "Paused")
                _status(room_id, get_room(room_id).status, "Paused.")
            return
        spoken = _text(action)
        if spoken == "Stopped after the step limit.":
            spoken = ""
        if spoken and not _same_chat(room_id, task.assignee, task.id, spoken):
            _emit(
                room_id, _member(room_id, task.assignee), "chat", spoken, task.id,
                thought_ms=action.get("_thought_ms"),
            )
        if stage.kind == "review" and action.get("type") == "review" and action.get("passed") is not True:
            finding = _text(action)
            if stage.revises and not state.get("revised"):
                target = dispatcher.revision_target(task.id) if fund else None
                reason = finding or "Revise the previous stage"
                dispatcher.request_revision(task.id, reason)
                state = _load(room_id)
                state["revised"] = True
                if target is not None:
                    state["fund_revision"] = {
                        "task_id": target.id,
                        "findings": reason,
                        "versions": {entry["path"]: entry["sha256"] for entry in _fund_stage_artifacts(room_id, target)},
                    }
                _save(room_id, state)
                continue
            dispatcher.fail(task.id, finding or "Review failed")
            _remember(room_id, "failed")
            state = _load(room_id)
            state["recorded"] = True
            state["review_passed"] = False
            _save(room_id, state)
            if fund:
                _status(room_id, "stopped", "Risk review did not pass. See the Risk Manager's findings.")
            else:
                _ask_deliver(room_id, _load(room_id))
            return
        if stage.kind == "review":
            state = _load(room_id)
            explicit = (
                action.get("type") == "review"
                and action.get("passed") is True
                and bool(_text(action).strip())
            )
            # A missing verdict used to veto delivery after the file was already saved.
            state["review_passed"] = explicit or (
                action.get("type") != "review" and _plan_saved_file(room_id)
            )
            _save(room_id, state)
        dispatcher.complete(task.id, _text(action) or "done")
        if fund and state.get("fund_revision", {}).get("task_id") == task.id:
            state = _load(room_id)
            state.pop("fund_revision", None)
            _save(room_id, state)


def _fund_stage_artifacts(room_id: str, task: Task) -> list[dict]:
    paths = []
    for message in list_messages(room_id):
        if message.task_id != task.id or message.kind != "tool_result":
            continue
        for prefix in _FILE_SAVE_PREFIXES:
            if message.content.startswith(prefix):
                paths.append(message.content.removeprefix(prefix).strip())
                break
    return [file for file in capture_stage_artifacts(task.assignee, paths) if file.get("content", "").strip()]


_FILLER = {"got it", "done", "completed"}


def _announce(room_id: str, task: Any) -> None:
    """The assignee says, in their own words, what they are about to do.

    Scripted tests have one action per stage. This extra turn runs only against the live model.
    """
    if llm_api._override is not None or iter_content is not llm_api.iter_content:
        return
    messages = build(
        task.assignee,
        room_id,
        "This turn is one spoken sentence only. "
        'Return {"type":"reply","content":"..."} and nothing else. '
        "Say, as yourself, what you are about to do. Sound like a teammate. "
        "Do not paste the assignment and do not call a tool.\n"
        f"{task.goal}",
        task_id=task.id,
    )
    started = time.perf_counter()
    try:
        raw = "".join(iter_content(messages, lambda: _stopped(room_id)))
    except LLMError:
        return
    thought_ms = max(1, int((time.perf_counter() - started) * 1000))
    action = _parse(raw)
    if action.get("type") != "reply":
        return
    text = _text(action).strip()
    goal = " ".join(str(task.goal).split())
    if (
        not text
        or text.lower() in _FILLER
        or text.lower().startswith("i'll start on this")
        or text == "Stopped after the step limit."
        or (goal and goal[:80] in text)
    ):
        return
    _emit(
        room_id, _member(room_id, task.assignee), "chat", text, task.id, thought_ms=thought_ms,
    )


def _plan_saved_file(room_id: str) -> bool:
    parent = _load(room_id).get("parent_id")
    return any(
        message.kind == "tool_result" and message.content.startswith("Wrote ")
        and message.task_id
        and any(task.id == message.task_id and task.parent_id == parent for task in list_tasks(room_id))
        for message in list_messages(room_id)
    )


def _stage_action(room_id: str, task: Any, stage: Any, *, current_files: list[str] | None = None) -> dict[str, Any] | None:
    if stage.kind == "review":
        instruction = (
            "output review\nCheck this work against what the person asked, and say whether it passes.\n"
            "Read the handed-off work once, then check it with the tools you have.\n"
            "run_python stops after 10 seconds. If a program waits on input(), report that it does not pass.\n"
            "Run one command that does what was asked and then exits. "
            "Judge that output only. Do not add requirements the person did not ask for.\n"
            "Call only names defined in that file. If a name raises AttributeError, "
            "use a def name from the text you already have.\n"
            "Then return one review JSON. Do not read the same page again.\n"
            f"{task.goal}"
        )
        if current_files:
            paths = "\n".join(f"- {path}" for path in current_files)
            instruction += (
                "\nOpen these current handoff files first. Follow each displayed next offset until the file is complete.\n"
                f"{paths}"
            )
        return _run_agent(
            room_id, task.assignee, instruction, expect="review", task_id=task.id, max_steps=8, post=False,
        )
    instruction = (
        "Do this stage and leave the result in your workspace, not inside handoff/.\n"
        "Files from the previous stage are under handoff/. Read each file once. "
        "Do not reopen notes from earlier tasks.\n"
        "If you write a program, include if __name__ == \"__main__\" so python can run it, "
        "using append_file if the first write left that block out.\n"
        "run_python stops a program after 10 seconds. Do not wait on input(). "
        "One command must do what was asked and then exit.\n"
        "If you explain how to use it, name that same command. "
        "Do not describe a menu or a flag the program does not have.\n"
        "Do what the person asked. Do not add requirements they did not ask for.\n"
        "If a tool call is cut off, write a shorter file. Never paste a tool call into the chat.\n"
        f"{task.goal}"
    )
    return _run_agent(room_id, task.assignee, instruction, task_id=task.id, max_steps=12, post=False)


def _ask_deliver(room_id: str, state: dict[str, Any] | None = None) -> None:
    state = _load(room_id)
    if not state.get("outcome_followup"):
        gap = _open_gaps(room_id)
        if gap is not None:
            instruction, worker = gap
            state["outcome_followup"] = True
            _save(room_id, state)
            _continue_same(room_id, instruction, worker)
            return
    room = get_room(room_id)
    asker = _coordinator(room)
    try:
        _recap(room_id, asker)
    except (IndexError, KeyError, OSError, ValueError):
        pass
    state = _load(room_id)
    state["wait"] = "deliver"
    _save(room_id, state)
    pause_room(
        room_id,
        reason="clarify",
        question="Deliver this result?",
        asked_by=asker.id,
        task_id=state.get("parent_id"),
        pending_action={"action": "deliver"},
    )


def _resume(room_id: str, answer: str) -> None:
    state = _load(room_id)
    if state.get("newsroom") or state.get("fund_proposal"):
        from src import newsroom_workflow

        newsroom_workflow.resume(room_id, answer, state)
        return
    kind = state.get("wait")
    state["wait"] = None
    _save(room_id, state)
    if kind == "deliver":
        passed = bool(state.get("review_passed", True))
        intent = _delivery_intent(room_id, answer)
        if intent == "continue":
            _continue_same(room_id, answer)
            return
        _finish(room_id, "yes" if intent == "accept" else "no", passed)
        return
    if kind == "tool":
        if not _approved(answer):
            _status(room_id, "stopped", "Permission refused")
            return
        output = _invoke(state["agent_id"], state["tool"], state.get("args") or {}, approved=True)
        _emit(room_id, _member(room_id, state["agent_id"]), "tool_result", output[:500], state.get("task_id"))
        action = _run_agent(
            room_id,
            state["agent_id"],
            state["instruction"],
            expect=state.get("expect") or "reply",
            task_id=state.get("task_id"),
            observations=f"{state.get('observations', '')}\n{output}",
            post=False,
        )
        if action is None or not state.get("parent_id"):
            if action is not None:
                _emit(
                    room_id, _member(room_id, state["agent_id"]), "chat", _text(action),
                    state.get("task_id"), thought_ms=action.get("_thought_ms"),
                )
            return
        dispatcher = TaskDispatcher.load(room_id, state["parent_id"])
        dispatcher.resume_task(state["task_id"])
        dispatcher.start_next()
        dispatcher.complete(state["task_id"], _text(action) or "done")
        if not _same_chat(room_id, state["agent_id"], state["task_id"], _text(action)):
            _emit(
                room_id, _member(room_id, state["agent_id"]), "chat", _text(action),
                state["task_id"], thought_ms=action.get("_thought_ms"),
            )
        _drive(room_id)
        return
    if kind == "clarify" and state.get("parent_id") and state.get("task_id"):
        dispatcher = TaskDispatcher.load(room_id, state["parent_id"])
        dispatcher.resume_task(state["task_id"])
        task = dispatcher.start_next()
        if task is None:
            return
        action = _run_agent(
            room_id,
            task.assignee,
            state.get("instruction") or task.goal,
            task_id=task.id,
            observations=f"{state.get('observations', '')}\nThe person answered: {answer}",
            post=False,
        )
        if action is None:
            return
        dispatcher.complete(task.id, _text(action) or "done")
        if not _same_chat(room_id, task.assignee, task.id, _text(action)):
            _emit(
                room_id, _member(room_id, task.assignee), "chat", _text(action),
                task.id, thought_ms=action.get("_thought_ms"),
            )
        _drive(room_id)
        return
    if get_room(room_id).kind == "private":
        _run_private(room_id)
    else:
        _begin_group(room_id)


def _recap(room_id: str, lead: Member) -> None:
    """One visible summary from the files and review, before the person decides."""
    parent = _load(room_id).get("parent_id")
    room = get_room(room_id)
    tasks = [task for task in list_tasks(room_id) if task.parent_id == parent and task.assignee]
    messages = list_messages(room_id)
    lines = ["Summary of this task:"]
    reviewers = {"agent:qa", "agent:reviewer", "agent:fact_checker", "agent:risk"}
    for task in tasks:
        if task.assignee == lead.id:
            continue
        member = room.member_by_id(task.assignee or "")
        name = member.name if member is not None else task.assignee
        wrote = [
            message.content.removeprefix("Wrote ").strip()
            for message in messages
            if message.task_id == task.id
            and message.kind == "tool_result"
            and message.content.startswith("Wrote ")
        ]
        if wrote:
            fact = "Saved " + ", ".join(wrote[-3:]) + "."
        elif task.assignee in reviewers:
            result = " ".join((task.result or "").split())
            if result and result not in {"done", "Stopped after the step limit."}:
                fact = result
            else:
                fact = "No pass or fail was recorded."
        elif task.status == "failed":
            fact = "This step failed."
        else:
            fact = "No file was saved."
        lines.append(f"{name}: {fact}")
    if not lines[1:]:
        lines.append("No stage left a file or a verdict.")
    lines.append("Review passed." if _load(room_id).get("review_passed") else "Review did not pass.")
    _emit(room_id, lead, "chat", "\n".join(lines), parent)


def _saved_names(room_id: str, parent_id: str) -> list[str]:
    task_ids = {
        task.id for task in list_tasks(room_id)
        if task.id == parent_id or task.parent_id == parent_id
    }
    names = []
    for message in list_messages(room_id):
        if message.task_id not in task_ids or message.kind != "tool_result":
            continue
        if message.content.startswith("Wrote "):
            names.append(message.content.removeprefix("Wrote ").strip())
    return names


def _open_gaps(room_id: str) -> tuple[str, str] | None:
    """A program was saved this run, but nothing explains how to run it.

    Returns the follow-up instruction and who should write it. No program text.
    """
    parent_id = _load(room_id).get("parent_id")
    if not parent_id:
        return None
    saved = _saved_names(room_id, parent_id)
    wrote_program = any(name.lower().endswith(".py") for name in saved)
    wrote_note = any(name.lower().endswith((".md", ".txt")) for name in saved)
    if not wrote_program or wrote_note:
        return None
    room = get_room(room_id)
    members = {member.id for member in room.members}
    worker = next((agent for agent in (
        "agent:release", "agent:editor", "agent:marketing", "agent:dev", "agent:coder",
    ) if agent in members), None)
    if worker is None:
        worker = next(iter(members), None)
    if worker is None:
        return None
    return (
        "A program was saved in this run, and no note explains how to run it. "
        "Write a short note that names the command which runs that program and then exits. "
        "Use only behavior the program already has.",
        worker,
    )


def _continue_same(room_id: str, answer: str, worker: str | None = None) -> None:
    """The person did not accept or reject. Keep the same task and do what they said."""
    state = _load(room_id)
    parent_id = state.get("parent_id")
    if not parent_id:
        _finish(room_id, answer, bool(state.get("review_passed", True)))
        return
    room = get_room(room_id)
    default_worker, reviewer = _follow_roles(room)
    worker = worker or default_worker
    goal = (
        "Continue this same task. Use the files already in the workspace. "
        "Do what the person just asked, in their own words.\n"
        f"{answer.strip()}"
    )
    try:
        TaskDispatcher.load(room_id, parent_id).continue_with(goal, worker, reviewer)
    except DispatchError as exc:
        _status(room_id, room.status, f"Failed: {exc}")
        return
    state = _load(room_id)
    state["revised"] = False
    state["recorded"] = False
    state["review_passed"] = False
    state["wait"] = None
    _save(room_id, state)
    _status(room_id, "active", "Continuing")
    _drive(room_id)


def _follow_roles(room: Room) -> tuple[str, str | None]:
    members = [member.id for member in room.members if member.kind == "agent"]
    reviewer = next((agent for agent in (
        "agent:qa", "agent:reviewer", "agent:fact_checker", "agent:risk",
    ) if agent in members), None)
    worker = next((agent for agent in (
        "agent:dev", "agent:coder", "agent:reporter", "agent:research", "agent:editor",
    ) if agent in members), None)
    if worker is None:
        worker = next(agent for agent in members if agent != reviewer)
    return worker, reviewer


def _delivery_intent(room_id: str, answer: str) -> str:
    """accept, stop, or continue, from what the person means.

    A bare yes or no stays literal. Any other reply is judged by the live model.
    Scripted tests do not spend an extra model call.
    """
    body = " ".join(answer.lower().split()).strip(" .!")
    if body in {"yes", "y", "ok", "okay"}:
        return "accept"
    if body in {"no", "stop", "stopped", "不", "不要", "不要交付"}:
        return "stop"
    if llm_api._override is not None or iter_content is not llm_api.iter_content:
        if _approved(answer):
            return "accept"
        if _stops_here(answer):
            return "stop"
        return "continue"
    messages = [
        {
            "role": "system",
            "content": (
                "The person was asked whether to deliver the current result. "
                "Judge what they mean in any language. "
                'Return {"type":"reply","content":"accept"} or "stop" or "continue", and nothing else. '
                "accept: they want this result taken as delivered. "
                "stop: they want this task to end without delivery. "
                "continue: they want the same task to keep going, or they added a correction, "
                "requirement, or question about it. "
                "Do not match a fixed phrase."
            ),
        },
        {"role": "user", "content": answer.strip()},
    ]
    try:
        raw = "".join(iter_content(messages, lambda: _stopped(room_id)))
    except LLMError:
        return "continue"
    content = _text(_parse(raw)).strip().lower()
    if content in {"accept", "stop", "continue"}:
        return content
    return "continue"


def _stops_here(text: str) -> bool:
    body = " ".join(text.lower().split())
    if body in {"stop", "stopped", "不", "不要", "不要交付"}:
        return True
    return _NO.search(text) is not None and _YES.search(text) is None


def _finish(room_id: str, answer: str, review_passed: bool) -> None:
    if _load(room_id).get("recorded"):
        if not review_passed:
            _status(room_id, "stopped", "Stopped")
        return
    if _approved(answer) and review_passed:
        _close_parent(room_id, "done", "Delivery confirmed")
        _status(room_id, "done", "Delivery confirmed")
        _remember(room_id, "done")
        return
    status = "stopped" if not _approved(answer) else "failed"
    _close_parent(
        room_id,
        "blocked" if status == "stopped" else "failed",
        "Delivery declined by the human" if status == "stopped" else "Stopped",
    )
    _status(room_id, "stopped", "Stopped")
    _remember(room_id, status)


def _plan(room_id: str, coordinator: Member) -> dict[str, Any] | None:
    room = get_room(room_id)
    if room.scene.split(":")[-1] == "fund":
        from src import fund_workflow

        if fund_workflow.applies_to(room):
            plan = fund_workflow.plan(room_id, coordinator)
            if plan is None or plan.get("mode") != "other" or plan.get("stages"):
                return plan
    roster = "\n".join(
        f"- {member.id} {member.name}: {', '.join(load_profile(member.id).tools) or 'no tools'}"
        for member in room.members
        if member.kind == "agent" and member.id != coordinator.id
    )
    if room.member_by_id("agent:planner"):
        instruction = (
            "output plan\n"
            "Return one JSON object with type plan, summary, research, and code. "
            "research is the Researcher task. code is the Coder task."
        )
    else:
        instruction = (
            "output plan\n"
            "Return one JSON object with type plan, summary, and stages. "
            "Each stage has id, assignee, goal, kind (work or review), and depends_on. "
            "A review stage sets revises to the work stage it checks. "
            "The person's request is the whole requirement. Do not invent extra rules.\n"
            f"Members:\n{roster}"
        )
    action = _run_agent(room_id, coordinator.id, instruction, expect="plan", post=False)
    if action is None:
        if _stopped(room_id):
            _status(room_id, room.status, "Paused.")
        return None
    if action.get("type") == "plan" and (action.get("stages") or action.get("research")):
        return action
    fallback = _fallback(room)
    if fallback is None:
        _status(room_id, room.status, "Failed: the coordinator did not return a plan")
        return None
    return fallback


def _fallback(room: Room) -> dict[str, Any] | None:
    scene = room.scene.split(":")[-1]
    rows = _FALLBACK.get(scene)
    if rows is None:
        return None
    present = {member.id for member in room.members if member.kind == "agent"}
    stages = []
    for stage_id, assignee, goal, kind, depends in rows:
        if assignee not in present:
            continue
        stage = {"id": stage_id, "assignee": assignee, "goal": goal, "kind": kind, "depends_on": list(depends)}
        if kind == "review" and depends:
            stage["revises"] = depends[0]
        stages.append(stage)
    if not stages:
        return None
    return {"type": "plan", "summary": "Complete this task by role.", "stages": stages}


def _run_agent(
    room_id: str,
    agent_id: str,
    instruction: str,
    expect: str = "reply",
    max_steps: int = 4,
    task_id: str | None = None,
    observations: str = "",
    post: bool = True,
) -> dict[str, Any] | None:
    member = _member(room_id, agent_id)
    state = _load(room_id)
    cache = MaterialCache(agent_id, room_id, task_id, state.get("material_cache"))
    limit = max(max_steps, 1)
    thought = 0
    step = 0
    free_reads = 0
    free_cut = True
    software_review = (
        expect == "review" and agent_id == "agent:qa" and get_room(room_id).scene.split(":")[-1] == "software"
    )
    if software_review:
        instruction += (
            "\nFor a long-running program, run the supplied tests or a short smoke test of the handoff. "
            "If testing through a local server, check a real response and stop the server before the test exits."
        )
    timed_out = False
    recovered_execution = False
    fund_stage = (
        task_id is not None and agent_id in {"agent:research", "agent:risk", "agent:marketing"}
        and get_room(room_id).scene.split(":")[-1] == "fund"
    )
    fund_writers = (
        _FUND_WRITE_TOOLS.intersection(load_profile(agent_id).tools)
        if fund_stage and expect == "reply"
        else set()
    )
    fund_review = fund_stage and expect == "review"
    fund_reads = []
    revision = state.get("fund_revision", {}) if fund_writers else {}
    if revision.get("task_id") != task_id:
        revision = {}
    before = revision.get("versions", {})
    fund_write_pending = bool(revision) and not _fund_revision_saved(agent_id, before)
    if revision:
        instruction += f'\nAddress these Risk Manager findings and save the revised proposal.\n{revision["findings"]}'
        if before:
            instruction += "\nUpdate the proposal in the existing workspace path.\n" + "\n".join(before)

    def _say(text: str) -> None:
        nonlocal thought, observations
        text = text.strip()
        if not text or f"\nSaid: {text}" in f"\n{observations}":
            return
        _emit(room_id, member, "chat", text, task_id, thought_ms=thought or None)
        thought = 0
        observations += f"\nSaid: {text}"

    def _spare_read(note: str) -> None:
        """A repeated read is not a new step. Three of these are free, then they count."""
        nonlocal step, free_reads, observations
        observations += note
        if free_reads < 3:
            free_reads += 1
            step -= 1

    while step < limit:
        if _stopped(room_id):
            return None
        step += 1
        revision_save_due = bool(revision) and fund_write_pending and step > limit - 3
        prompt = instruction
        build_options = {}
        if revision_save_due:
            prompt += "\nNow use a listed file-writing tool to save the changed proposal."
            build_options["allowed_tools"] = tuple(sorted(fund_writers))
        messages = build(agent_id, room_id, prompt, task_id=task_id, observations=observations, **build_options)
        if fund_reads:
            messages[-1]["content"] += "\n\nCurrent documents read with tools\n" + "\n\n".join(fund_reads)
        if expect == "plan":
            messages[0]["content"] += (
                "\n本轮规划协议："
                '{"type":"plan","summary":"一句话","stages":'
                '[{"id":"s1","assignee":"agent id","goal":"这一步做什么",'
                '"kind":"work","depends_on":[]}]}'
            )
        try:
            started = time.perf_counter()
            raw = "".join(iter_content(messages, lambda: _stopped(room_id)))
            thought += max(1, int((time.perf_counter() - started) * 1000))
        except LLMError as exc:
            record_failure(agent_id, room_id, str(exc))
            if task_id and _load(room_id).get("parent_id"):
                TaskDispatcher.load(room_id, _load(room_id)["parent_id"]).fail(task_id, str(exc))
            return None
        if _stopped(room_id):
            return None
        parsed = _parse(raw)
        invalid_fund_write = False
        if fund_writers and parsed.get("type") == "reply":
            recovered, attempted = _fund_write_action(raw, fund_writers)
            if not attempted:
                recovered, attempted = _fund_write_action(str(parsed.get("content") or ""), fund_writers)
            if recovered is not None:
                parsed = recovered
            elif attempted:
                invalid_fund_write = fund_write_pending = True
        if invalid_fund_write or _unfinished_tool(raw):
            if invalid_fund_write:
                observations += (
                    "\nReturn a complete JSON file-writing action using one of your listed tools. "
                    "Escape newlines inside strings and keep the file content concise."
                )
            else:
                observations += (
                    "\nThat tool call was cut off before the JSON finished. "
                    "Do not paste it into the chat. "
                    "Save the file in shorter pieces with write_file, then append_file."
                )
            if free_cut:
                free_cut = False
                step -= 1
            continue
        if parsed.get("type") in {"tool", "context", "pause"}:
            action = parsed
        else:
            action = _finish_action(parsed, expect)
        kind = action.get("type")
        if kind == "context":
            ref = str(action.get("ref") or "")
            try:
                body = cache.fetch(ref, messages)
            except (OSError, ValueError) as exc:
                observations += (
                    f"\nCould not read {ref}: {exc}. "
                    "Use a memory id from the catalog, or continue with the files already read."
                )
                continue
            observations += f"\nHistorical reference data ({ref}):\n{body}"
            _stash(room_id, "material_cache", cache.snapshot())
            continue
        if kind == "tool":
            name = str(action.get("name") or "")
            args = action.get("args") if isinstance(action.get("args"), dict) else {}
            if revision_save_due and name not in fund_writers:
                observations += "\nSave the revised proposal with a listed file-writing tool."
                continue
            if name in GATED:
                _hold(room_id, "tool", agent_id, task_id, instruction, observations, expect, name, args)
                return None
            seen = sum(observations.count(f"\nTOOL {tool}:") for tool in _BROWSE_TOOLS)
            if name in _BROWSE_TOOLS and seen >= 4:
                if expect == "review":
                    if timed_out and not recovered_execution:
                        _spare_read("\nUse the current handoff to run a bounded check, then return the review.")
                    else:
                        _spare_read("\nStop reading. Return the review JSON now.")
                else:
                    _spare_read("\nStop reading. Save the deliverable with write_file or edit_file now.")
                continue
            tool_started = time.perf_counter()
            execution = run_execution(agent_id, name, args) if software_review and name in {"run_python", "run_tests"} else None
            output = execution.output if execution is not None else _invoke(agent_id, name, args)
            tool_ms = max(1, int((time.perf_counter() - tool_started) * 1000))
            if task_id:
                try:
                    record_tool_result(room_id, task_id, agent_id, name, output)
                except (OSError, ValueError):
                    pass
            _note_tool(room_id, agent_id, output)
            preview = 4200 if software_review and name == "read_file" else 200
            marker = f"\nTOOL {name}: {output[:preview]}"
            if name in _BROWSE_TOOLS and marker in observations:
                _spare_read(
                    f"\nDo not call {name} again. The result is unchanged. "
                    "Write, run, or return the review."
                )
                continue
            if output.startswith("read_file ") or output.startswith("No such file"):
                observations += f"\n{output} Use offset 0 and limit 4000."
                _emit(room_id, member, "tool_result", output[:500], task_id, thought_ms=tool_ms)
                continue
            _emit(room_id, member, "tool_result", output[:500], task_id, thought_ms=tool_ms)
            observations += marker
            if fund_review and name == "read_file" and output.strip():
                fund_reads.append(f'{args.get("path", "")} (offset {args.get("offset", 0)})\n{output}')
            if name in fund_writers:
                saved = output.startswith(_FILE_SAVE_PREFIXES)
                if saved and revision:
                    saved = _fund_revision_saved(agent_id, before, args.get("path"))
                    if not saved:
                        observations += "\nThe proposal under review is unchanged. Apply the findings to its existing file."
                fund_write_pending = not saved
            if execution is not None and execution.status == "timeout":
                if not timed_out:
                    limit = max(limit, step + 3)
                timed_out, recovered_execution = True, False
                observations += (
                    "\nThe command timed out before checking behavior. For a server, run a supplied test, "
                    "test the handed-off functions without launching the server, or start it briefly, "
                    "check a real response, and shut it down in finally. "
                    "Run a bounded check and base the review verdict on its result."
                )
            elif timed_out and execution is not None:
                recovered_execution = execution.ok
            if output.startswith("Wrote ") and str(args.get("path") or "").endswith(".py"):
                observations += (
                    "\nDo not read this file back. If it has no if __name__ == '__main__' block, "
                    "append_file that block next so python can run it."
                )
            if output.startswith("Wrote ") and str(args.get("path") or "").endswith(".md") and not fund_write_pending:
                observations += "\nThe note is saved. Reply with how to use it. Do not read it back."
            continue
        if kind == "pause":
            question = str(action.get("question") or "Need a decision")
            if task_id:
                try:
                    TaskDispatcher.load(room_id, _load(room_id)["parent_id"]).block(task_id, question)
                except (DispatchError, KeyError):
                    pass
            _hold(room_id, "clarify", agent_id, task_id, instruction, observations, expect)
            pause_room(
                room_id,
                reason="clarify",
                question=question,
                asked_by=agent_id,
                task_id=task_id,
                pending_action={"action": "clarify"},
            )
            return None
        if fund_write_pending:
            observations += "\nUse a listed file-writing tool and wait for a successful save before reporting completion."
            continue
        if expect == "review" and step < limit and not _review_ready(parsed):
            spoken = _text(action).strip()
            verdict = _verdict(spoken)
            looked = "\nTOOL " in observations
            if verdict is None or not looked:
                _say(spoken)
                observations += (
                    "\nCheck the files with your tools, then return one review: "
                    '{"type":"review","passed":true,"content":"one English sentence"} '
                    "or passed false with what is missing. Do not finish before that review."
                )
                continue
            action = {
                "type": "review",
                "passed": verdict,
                "content": spoken,
                "_thought_ms": thought,
            }
        if timed_out and not recovered_execution and action.get("passed") is True:
            observations += "\nA passing verdict needs a successful bounded check after the timeout."
            continue
        if expect == "reply" and kind != "reply" and step < limit:
            observations += (
                "\nKeep working. Save the deliverable with write_file or edit_file, "
                "then send one reply that says what you built."
            )
            continue
        spoken = _text(action).strip()
        if spoken and expect != "plan" and _asks_person(spoken):
            _hold(room_id, "clarify", agent_id, task_id, instruction, observations, expect)
            pause_room(
                room_id,
                reason="clarify",
                question=spoken,
                asked_by=agent_id,
                task_id=task_id,
                pending_action={"action": "clarify"},
            )
            return None
        opening = _opening_line(spoken) and spoken not in observations
        if (
            expect == "reply"
            and kind == "reply"
            and step < limit
            and (not spoken or _only_browsed(observations) or opening)
        ):
            _say(spoken)
            if opening:
                note = (
                    "That sentence does not finish the stage. "
                    "Use write_file or edit_file to save the deliverable, "
                    "then send one reply that says what you built."
                )
            elif _only_browsed(observations):
                note = (
                    "The workspace still has no saved deliverable. "
                    "Use write_file or edit_file next. "
                    "Do not finish with another sentence until the file is saved."
                )
            else:
                note = "The reply was empty. Keep going with a tool, or send one sentence when the file is saved."
            observations += f"\n{note}\nSaid: {spoken}"
            continue
        if expect == "plan" and kind != "plan":
            return action
        action["_thought_ms"] = thought
        if post and kind != "plan":
            _say(_text(action))
        return action
    if fund_write_pending:
        reason = ("The revision did not save a changed proposal." if revision
                  else "The file-writing action did not save the requested document.")
        parent_id = _load(room_id).get("parent_id")
        if parent_id and task_id:
            TaskDispatcher.load(room_id, parent_id).fail(task_id, reason)
        _status(room_id, "stopped", f"Failed: {reason}")
        return None
    if timed_out:
        return {"type": "review", "passed": False,
                "content": "The test run timed out and QA did not record a completed verification."}
    return {"type": "reply", "content": "Stopped after the step limit.", "_thought_ms": thought}


def _hold(
    room_id: str,
    kind: str,
    agent_id: str,
    task_id: str | None,
    instruction: str,
    observations: str,
    expect: str,
    tool: str | None = None,
    args: dict[str, Any] | None = None,
) -> None:
    state = _load(room_id)
    state.update({
        "wait": kind,
        "agent_id": agent_id,
        "task_id": task_id,
        "instruction": instruction,
        "observations": observations,
        "expect": expect,
        "tool": tool,
        "args": args or {},
    })
    if task_id and state.get("parent_id"):
        try:
            TaskDispatcher.load(room_id, state["parent_id"]).block(task_id, kind)
        except DispatchError:
            pass
    if kind == "tool":
        pause_room(
            room_id,
            reason="permission",
            question=f"Allow {tool}?",
            asked_by=agent_id,
            task_id=task_id,
            pending_action={"action": "permission", "tool": tool},
        )
    _save(room_id, state)


def _handoff(source_id: str, target_id: str, label: str) -> None:
    source = workspace(source_id)
    if not source.exists():
        return
    destination = workspace(target_id) / "handoff" / label
    for item in source.rglob("*"):
        relative = item.relative_to(source)
        if not item.is_file() or not relative.parts:
            continue
        if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
            continue
        if item.suffix == ".pyc" or relative.parts[0] == "progress":
            continue
        if relative.parts[0] == "handoff":
            # Pass on the file the previous person received, and skip older nested copies.
            forwarded = relative.parts[2:]
            if len(forwarded) < 1 or "handoff" in forwarded:
                continue
            target = destination.joinpath(*forwarded)
        else:
            target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(item.read_bytes())


def _invoke(agent_id: str, name: str, args: dict[str, Any], approved: bool = False) -> str:
    if name in {"run_python", "run_tests"}:
        return run_execution(agent_id, name, args).output
    return run_tool(agent_id, name, args, approved=approved)


def _remember(room_id: str, status: str) -> None:
    state = _load(room_id)
    parent_id = state.get("parent_id")
    if not parent_id:
        record_episode(room_id, "done" if status == "done" else status)
        return
    try:
        group = TaskDispatcher.load(room_id, parent_id).snapshot()
    except DispatchError:
        record_episode(room_id, "done" if status == "done" else status)
        return
    messages = list_messages(room_id)
    review = ""
    try:
        review = group.review.result or ""
    except DispatchError:
        review = ""
    outputs = state.get("tool_outputs") or []
    for task in (group.parent, *group.children):
        evidence = [
            message.content
            for message in messages
            if message.sender.id == task.assignee and message.kind in {"chat", "task", "tool_result"}
        ]
        if review and review not in evidence:
            evidence.append(review)
        evidence.extend(item["output"] for item in outputs if item.get("agent_id") == task.assignee)
        if not evidence:
            evidence = [task.result or status]
        try:
            update_memory(
                task.assignee,
                TaskTrace(room_id, task.id, task.goal, status, tuple(evidence)),
                event_id=f"plan:{room_id}:{parent_id}:{task.id}:{status}",
            )
        except (OSError, ValueError, KeyError):
            pass


def _close_parent(room_id: str, status: str, result: str) -> None:
    from src.session.api import list_tasks, upsert_task

    parent_id = _load(room_id).get("parent_id")
    if not parent_id:
        return
    parent = next((task for task in list_tasks(room_id) if task.id == parent_id), None)
    if parent is None:
        return
    parent.status = status
    parent.result = result
    upsert_task(parent)


def _stash(room_id: str, key: str, value: Any) -> None:
    state = _load(room_id)
    state[key] = value
    _save(room_id, state)


def _note_tool(room_id: str, agent_id: str, output: str) -> None:
    state = _load(room_id)
    state.setdefault("tool_outputs", []).append({"agent_id": agent_id, "output": output})
    _save(room_id, state)


def _load_pending(room_id: str) -> dict[str, Any]:
    state = _load(room_id)
    return {"continuation": {"material_cache": state.get("material_cache", {})}}


def _review(room_id: str, goal: str, candidate: str) -> tuple[bool, str]:
    action = _run_agent(
        room_id,
        "agent:reviewer",
        f"output review\nGoal: {goal}\nCandidate: {candidate}",
        expect="review",
        max_steps=1,
        post=False,
    )
    if action is None:
        return False, ""
    return action.get("passed") is True, str(action.get("content") or "")


def _finish_action(action: dict[str, Any], expect: str) -> dict[str, Any]:
    if expect != "review":
        return action
    if action.get("type") == "review" and action.get("passed") is True:
        return action
    return {"type": "review", "passed": False, "content": str(action.get("content") or "")}


def _approved(text: str) -> bool:
    return _YES.search(text) is not None


_ACTION_TYPES = {"reply", "tool", "pause", "context", "plan", "review"}
_FUND_WRITE_TOOLS = {"write_file", "append_file", "edit_file"}
_FILE_SAVE_PREFIXES = ("Wrote ", "Appended to ", "Updated ")


def _fund_revision_saved(agent_id: str, before: dict[str, str], written_path: str | None = None) -> bool:
    paths = list(before) if before else [written_path] if written_path else []
    return any(
        entry.get("content", "").strip() and entry["sha256"] != before.get(entry["path"])
        for entry in capture_stage_artifacts(agent_id, paths)
    )


def _fund_write_action(text: str, granted: set[str]) -> tuple[dict[str, Any] | None, bool]:
    payload = text.strip()
    if payload.startswith("```"):
        fence, _, body = payload.partition("\n")
        if fence.strip().casefold() in {"```", "```json"}:
            payload = body.rstrip().removesuffix("```").strip()
    if not payload.startswith("{"):
        return None, False
    try:
        data = json.loads(payload, strict=False)
    except json.JSONDecodeError:
        return None, bool(re.search(r'"(?:name|type)"\s*:\s*"(?:write_file|append_file|edit_file)"', payload))
    if not isinstance(data, dict):
        return None, False
    kind = data.get("type")
    name = data.get("name") if kind == "tool" else kind
    if not isinstance(name, str) or name not in _FUND_WRITE_TOOLS:
        return None, False
    args = data.get("args")
    path = args.get("path") if isinstance(args, dict) else None
    if name not in granted or not isinstance(path, str) or not path.strip() or any(ord(char) < 32 for char in path):
        return None, True
    return {"type": "tool", "name": name, "args": args}, True


def _parse(raw: str) -> dict[str, Any]:
    for data in _json_objects(raw):
        if "type" not in data:
            continue
        kind = str(data.get("type") or "")
        if kind not in _ACTION_TYPES and isinstance(data.get("args"), dict):
            return {"type": "tool", "name": kind, "args": data["args"]}
        return data
    return {"type": "reply", "content": _hide_protocol(raw).strip()}


def _json_objects(raw: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    index = 0
    while index < len(raw):
        start = raw.find("{", index)
        if start < 0:
            break
        end = _brace_end(raw, start)
        if end < 0:
            break
        try:
            data = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            index = start + 1
            continue
        if isinstance(data, dict):
            found.append(data)
        index = end + 1
    return found


def _brace_end(text: str, start: int) -> int:
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
    return -1


def _hide_protocol(text: str) -> str:
    kept: list[str] = []
    index = 0
    while index < len(text):
        start = text.find("{", index)
        if start < 0:
            kept.append(text[index:])
            break
        kept.append(text[index:start])
        end = _brace_end(text, start)
        if end < 0:
            kept.append(text[start:])
            break
        chunk = text[start : end + 1]
        try:
            data = json.loads(chunk)
        except json.JSONDecodeError:
            kept.append("{")
            index = start + 1
            continue
        kind = str(data.get("type") or "") if isinstance(data, dict) else ""
        tool_call = kind not in _ACTION_TYPES and isinstance(data, dict) and isinstance(data.get("args"), dict)
        if kind not in {"tool", "pause", "context", "plan", "review"} and not tool_call:
            kept.append(chunk)
        index = end + 1
    return "\n".join(line for line in "".join(kept).splitlines() if line.strip())


def _text(action: dict[str, Any]) -> str:
    if action.get("type") == "plan":
        return str(action.get("summary") or "")
    return _hide_protocol(str(action.get("content") or action.get("summary") or ""))


def _unfinished_tool(raw: str) -> bool:
    """A tool call whose JSON was cut off must not be spoken as a chat message."""
    start = raw.find("{")
    if start < 0 or _brace_end(raw, start) >= 0:
        return False
    head = raw[start : start + 80].replace(" ", "")
    return any(name in head for name in ('"tool"', '"write_file"', '"append_file"', '"edit_file"'))


def _verdict(text: str) -> bool | None:
    head = " ".join(text.lower().split())[:240]
    if not head:
        return None
    if head.startswith("not passed") or "does not pass" in head or "did not pass" in head:
        return False
    if head.startswith("passed") or "no defects" in head or "review passed" in head:
        return True
    return None


def _opening_line(text: str) -> bool:
    """A promise to start work is not the finished deliverable."""
    head = " ".join(text.lower().split())[:200]
    return any(piece in head for piece in ("i'll", "i will", "i’ll", "let me", "going to"))


def _asks_person(text: str) -> bool:
    """A question to the person stops the room until they answer."""
    body = " ".join(text.split())
    return "?" in body or "please confirm" in body.lower()


def _visible_so_far(raw: str, expect: str) -> str:
    start = raw.find("{")
    if start < 0:
        return "" if expect == "plan" else raw.strip()
    body = raw[start:]
    kind_match = re.search(r'"type"\s*:\s*"([^"]*)', body)
    kind = kind_match.group(1) if kind_match else ""
    if kind.startswith(("too", "pau", "con")):
        return ""
    field = "summary" if expect == "plan" or kind == "plan" or kind.startswith("pla") else "content"
    return _json_string_so_far(body, field)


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


def _coordinator(room: Room) -> Member:
    planner = room.member_by_id("agent:planner")
    if planner is not None:
        return planner
    return next(member for member in room.members if member.kind == "agent")


def _agent_id(room: Room) -> str | None:
    agent = next((member for member in room.members if member.kind == "agent"), None)
    return None if agent is None else agent.id


def _member(room_id: str, agent_id: str) -> Member:
    member = get_room(room_id).member_by_id(agent_id)
    if member is None:
        raise DispatchError(f"Agent {agent_id} is not in this room")
    return member


_BROWSE_TOOLS = {"list_files", "read_file", "search", "fetch_url"}
_PRODUCE_TOOLS = {
    "write_file", "append_file", "edit_file", "delete_file",
    "run_python", "run_tests", "git_commit", "git_push",
}


def _review_ready(action: dict[str, Any]) -> bool:
    if action.get("type") != "review":
        return False
    if action.get("passed") is True:
        return True
    return bool(str(action.get("content") or "").strip())


def _only_browsed(observations: str) -> bool:
    """True when this turn looked around and has not saved or run anything."""
    looked = False
    for name in _PRODUCE_TOOLS:
        if f"\nTOOL {name}:" in observations:
            return False
    for name in _BROWSE_TOOLS:
        if f"\nTOOL {name}:" in observations:
            looked = True
    return looked


def _same_chat(room_id: str, agent_id: str, task_id: str, text: str) -> bool:
    for message in reversed(list_messages(room_id)):
        if message.task_id != task_id or message.sender.id != agent_id or message.kind != "chat":
            continue
        return message.content == text
    return False


def _emit(
    room_id: str,
    member: Member,
    kind: str,
    content: str,
    task_id: str | None,
    thought_ms: int | None = None,
) -> None:
    if not content:
        return
    if thought_ms is None:
        now = time.perf_counter()
        started = _clock.t or now
        _clock.t = now
        elapsed = max(1, int((time.perf_counter() - started) * 1000))
    else:
        elapsed = max(1, int(thought_ms))
        _clock.t = time.perf_counter()
    post_message(
        room_id,
        member,
        kind,
        content,
        task_id=task_id,
        elapsed_ms=elapsed,
    )


class _Clock:
    t = 0.0


_clock = _Clock()


def _status(room_id: str, status: str, note: str) -> None:
    set_status(room_id, status, note)


def _path(room_id: str):
    return store.room_dir(room_id) / "dispatch.json"


def _load(room_id: str) -> dict[str, Any]:
    path = _path(room_id)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _save(room_id: str, state: dict[str, Any]) -> None:
    path = _path(room_id)
    current: dict[str, Any] = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            loaded = {}
        if isinstance(loaded, dict):
            current = loaded
    current.update(state)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, ensure_ascii=False), encoding="utf-8")


def _stopped(room_id: str) -> bool:
    event = _stops.get(room_id)
    return event is not None and event.is_set()
