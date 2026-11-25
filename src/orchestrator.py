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
from src.code_checks import python_findings
from src.evolution import TaskTrace, record_episode, record_failure, record_tool_result, update_memory
from src import llm as llm_api
from src.llm import LLMError, iter_content
from src.materials import MaterialCache
from src.models import Member, Room, Task
from src.sandbox import SandboxError, resolve, workspace
from src.session import store
from src.source_cache import cache_fetch, source_index
from src.session.api import (
    get_room,
    list_messages,
    list_tasks,
    pause_room,
    post_message,
    set_status,
)
from src.stage_handoffs import (capture_stage_artifacts, latest_delivery_context,
                                prepare_previous_delivery_inputs, prepare_stage_inputs,
                                prepare_source_inputs,
                                previous_delivery_manifest, save_delivery_handoff)
from src.task_dispatcher import DispatchError, TaskDispatcher, normalize_model_plan
from src.tools import GATED, TOOL_USAGE, run as run_tool, run_execution

_turn = threading.local()
_stops: dict[str, threading.Event] = {}
_jobs: dict[str, threading.Thread] = {}
_jobs_lock = threading.Lock()
_live = False
WORK_STEPS = 48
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
        _status(room_id, "stopped", f"Failed: {exc}")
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
    record_episode(room_id, "replied")


def _begin_group(room_id: str) -> None:
    room = get_room(room_id)
    if room.status != "active":
        _status(room_id, "active", "Next task")
        room = get_room(room_id)
    if os.environ.get("NLP_LEGACY_SCENE_WORKFLOWS") == "1" and room.scene.split(":")[-1] == "newsroom":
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
        if os.environ.get("NLP_LEGACY_SCENE_WORKFLOWS") == "1":
            _status(room_id, "stopped", f"Failed: {exc}")
            return
        plan = _plan(room_id, coordinator, feedback=(
            f"The proposed plan was rejected: {exc}. Correct its structure without changing the request.\n"
            "Previous plan (reference data):\n" + json.dumps(plan, ensure_ascii=False)[:4000]
        ))
        if plan is None:
            return
        try:
            group = TaskDispatcher(room_id).create(plan, coordinator_id=coordinator.id)
        except DispatchError as retry_error:
            _status(room_id, "stopped", f"Failed: {retry_error}")
            return
    state = {
        "parent_id": group.parent.id,
        "revised": False,
        "review_passed": False,
        "recorded": False,
        "wait": None,
        "tool_outputs": [],
        "material_cache": {},
        "stage_artifacts": {},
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
    while True:
        if _stopped(room_id):
            _status(room_id, get_room(room_id).status, "Paused.")
            return
        task = dispatcher.start_next()
        if task is None:
            _ask_deliver(room_id, state)
            return
        stage = dispatcher.stage_for(task.id)
        state = _load(room_id)
        inputs = _dependency_inputs(dispatcher, task.id)
        artifacts = state.get("stage_artifacts", {})
        for upstream in inputs:
            if upstream.id not in artifacts:
                artifacts[upstream.id] = _fund_stage_artifacts(room_id, upstream, require_content=False)
        received = set()
        handoff_context = prepare_stage_inputs(room_id, task, inputs, artifacts, received_paths=received)
        revision = _revision_state(state)
        feedback_from = (next((item for item in dispatcher.snapshot().children
                               if item.id == revision.get('review_task_id')), None)
                         if revision.get('task_id') == task.id else None)
        reference_paths: set[str] = set()
        handoff_context += '\n' + prepare_source_inputs(room_id, task, inputs, state.get('tool_outputs', []),
                                                       feedback_from=feedback_from, received_paths=reference_paths)
        source_inputs = _load(room_id).get('source_inputs', {})
        source_inputs[task.id] = sorted(reference_paths)
        _stash(room_id, 'source_inputs', source_inputs)
        if stage.reuse_delivery:
            handoff_context += ("\n" + prepare_previous_delivery_inputs(room_id, task)
                                + "\nPrevious delivery files are baseline references. Current task dependency "
                                  "artifacts take precedence for implementation and review.")
        _stash(room_id, "stage_artifacts", artifacts)
        _announce(room_id, task)
        action = _stage_action(room_id, task, stage, current_files=sorted(received), handoff_context=handoff_context)
        if action is None:
            if get_room(room_id).pause is None and _stopped(room_id):
                dispatcher.block(task.id, "Paused")
                _status(room_id, get_room(room_id).status, "Paused.")
            elif get_room(room_id).pause is None:
                _offer_work_retry(room_id, dispatcher, task)
            return
        if not _complete_stage_action(room_id, dispatcher, task, action):
            _offer_work_retry(room_id, dispatcher, task)
            return


def _offer_work_retry(room_id: str, dispatcher: TaskDispatcher, task: Task, *, requested: bool = False) -> None:
    if (not requested and os.environ.get('NLP_GUIDED_DEMO') != '1') or get_room(room_id).pause is not None:
        return
    group = dispatcher.snapshot()
    current = next(t for t in group.children if t.id == task.id)
    if group.parent.status != 'failed' or current.status != 'failed' or dispatcher.stage_for(task.id).kind != 'work':
        return
    state = _load(room_id)
    state.update(wait='retry_work', task_id=task.id)
    state.setdefault('failed_attempts', []).append(current.to_dict())
    _save(room_id, state)
    pause_room(room_id, reason='clarify', asked_by=group.parent.assignee, task_id=task.id,
               question=f'This stage failed: {current.result}. Give feedback to retry the same stage, or type no to stop.',
               pending_action={'action': 'retry_work'})


def _retry_candidate(room_id: str) -> tuple[TaskDispatcher, Task] | None:
    if running(room_id) or get_room(room_id).pause is not None:
        return None
    parent_id = _load(room_id).get('parent_id')
    if not parent_id:
        return None
    if not any(task.id == parent_id and task.parent_id is None for task in list_tasks(room_id)):
        return None
    dispatcher = TaskDispatcher.load(room_id, parent_id)
    group = dispatcher.snapshot()
    if group.parent.status != 'failed':
        return None
    ready = []
    for task in group.children:
        if task.status != 'failed':
            continue
        try:
            dispatcher.inputs_for(task.id)
        except DispatchError:
            continue
        stage = dispatcher.stage_for(task.id)
        if stage.kind == 'work' or stage.revises:
            ready.append(task)
    return (dispatcher, ready[0]) if len(ready) == 1 else None


def can_retry_failed(room_id: str) -> bool:
    return _retry_candidate(room_id) is not None


def reopen_failed(room_id: str) -> bool:
    """Offer feedback on the existing failed plan; do not change any verdict yet."""
    candidate = _retry_candidate(room_id)
    if candidate is None:
        return False
    dispatcher, task = candidate
    if dispatcher.stage_for(task.id).kind == 'work':
        _offer_work_retry(room_id, dispatcher, task, requested=True)
    else:
        state = _load(room_id)
        state.update(wait='deliver', review_passed=False)
        _save(room_id, state)
        pause_room(room_id, reason='clarify', asked_by=dispatcher.snapshot().parent.assignee,
                   task_id=task.id, question='The review did not pass. Give feedback to revise the work, or type no to stop.',
                   pending_action={'action': 'deliver'})
    return True


def _dependency_inputs(dispatcher: TaskDispatcher, task_id: str) -> tuple[Task, ...]:
    group = dispatcher.snapshot()
    stage = dispatcher.stage_for(task_id)
    stages = {item.id: item for item in group.stages}
    needed = set(stage.depends_on)
    pending = list(needed)
    while pending:
        for dependency in stages[pending.pop()].depends_on:
            if dependency not in needed:
                needed.add(dependency)
                pending.append(dependency)
    return tuple(task for task, item in zip(group.children, group.stages)
                 if item.id in needed and task.status == "done")


def _review_limit(room_id: str, task_id: str) -> int:
    state = _load(room_id)
    dispatcher = TaskDispatcher.load(room_id, state['parent_id'])
    records = state.get('stage_artifacts', {})
    pages = {}
    for upstream in _dependency_inputs(dispatcher, task_id):
        for entry in records.get(upstream.id, []):
            key = (entry.get('agent_id'), entry.get('path'), entry.get('sha256'))
            pages[key] = max(1, (len(entry.get('content', '')) + 3999) // 4000)
    task = next(item for item in dispatcher.snapshot().children if item.id == task_id)
    for path in state.get('source_inputs', {}).get(task_id, []):
        try:
            size = resolve(task.assignee, path).stat().st_size
        except (OSError, SandboxError):
            continue
        pages[('reference', path)] = max(1, (size + 3999) // 4000)
    return min(40, max(16, 8 + 2 * sum(pages.values())))


def _complete_stage_action(room_id: str, dispatcher: TaskDispatcher, task: Task, action: dict) -> bool:
    """Apply the same review and artifact checks after execution or human resumption."""
    state = _load(room_id)
    stage = dispatcher.stage_for(task.id)
    fund = (os.environ.get("NLP_LEGACY_SCENE_WORKFLOWS") == "1"
            and get_room(room_id).scene.split(":")[-1] == "fund")
    if stage.kind == 'work' and action.get('_execution_exhausted'):
        reason = 'The work step limit was reached before a completed stage response; saved partial files are retained.'
        dispatcher.fail(task.id, reason)
        _remember(room_id, 'failed')
        _status(room_id, 'stopped', 'Failed: ' + reason)
        return False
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
        attempts = state.get('review_revisions', {})
        attempts = attempts if isinstance(attempts, dict) else {}
        if stage.revises and attempts.get(task.id, 0) < 1:
            target = dispatcher.revision_target(task.id)
            reason = finding or "Revise the previous stage"
            dispatcher.request_revision(task.id, reason)
            state = _load(room_id)
            state["revised"] = True
            attempts[task.id] = attempts.get(task.id, 0) + 1
            state['review_revisions'] = attempts
            if target is not None:
                state['revision'] = {'task_id': target.id, 'review_task_id': task.id, 'findings': reason}
                if fund:
                    state["fund_revision"] = {
                        "task_id": target.id,
                        "findings": reason,
                        "versions": {entry["path"]: entry["sha256"] for entry in _fund_stage_artifacts(room_id, target)},
                    }
            _save(room_id, state)
            return True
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
        return False
    if stage.kind == "review":
        state = _load(room_id)
        explicit = (
            action.get("type") == "review"
            and action.get("passed") is True
            and bool(_text(action).strip())
        )
        state["review_passed"] = explicit
        _save(room_id, state)
        if not explicit:
            dispatcher.fail(task.id, "The reviewer did not provide an explicit passing verdict")
            _remember(room_id, "failed")
            _status(room_id, "stopped", "Failed: independent review did not pass")
            return False
    produced = _fund_stage_artifacts(room_id, task, require_content=False)
    if stage.kind == 'work':
        declared = action.get('artifacts')
        selecting_files = (action.get('type') == 'reply' and isinstance(declared, list) and bool(declared)
                and all(isinstance(path, str) for path in declared)
                and bool({'write_file', 'edit_file', 'append_file'} & set(load_profile(task.assignee).tools)))
        if selecting_files:
            selected = capture_stage_artifacts(task.assignee, declared)
            produced = [entry for entry in selected if 'content' in entry]
        else:
            retained = _unchanged_dependency_artifacts(
                room_id, dispatcher, task, include_previous=bool(produced) and stage.reuse_delivery,
            )
            changed_paths = {entry['path'] for entry in produced}
            produced += [entry for entry in retained if entry['path'] not in changed_paths]
    if stage.kind == "work" and stage.produces_artifact is True and not produced:
        dispatcher.fail(task.id, "The stage did not save its requested artifact")
        _remember(room_id, "failed")
        _status(room_id, "stopped", "Failed: requested artifact was not saved")
        return False
    artifacts = _load(room_id).get("stage_artifacts", {})
    artifacts[task.id] = produced
    _stash(room_id, "stage_artifacts", artifacts)
    dispatcher.complete(task.id, _text(action) or "done")
    if _revision_state(_load(room_id)).get('task_id') == task.id:
        revised_state = _load(room_id)
        revised_state.pop('revision', None)
        _save(room_id, revised_state)
    if fund and state.get("fund_revision", {}).get("task_id") == task.id:
        state = _load(room_id)
        state.pop("fund_revision", None)
        _save(room_id, state)
    return True


def _unchanged_dependency_artifacts(room_id: str, dispatcher: TaskDispatcher, task: Task, *,
                                    include_previous: bool = False) -> list[dict]:
    """Forward an owned input only when its bytes match the captured dependency."""
    known = _load(room_id).get('stage_artifacts', {})
    approved = {}
    if include_previous and task.parent_id:
        manifest = previous_delivery_manifest(room_id, task.parent_id)
        for records in (manifest or {}).get('artifacts', {}).values():
            for entry in records:
                if entry.get('agent_id') == task.assignee and 'content' in entry:
                    approved[entry['path']] = entry
    for source in _dependency_inputs(dispatcher, task.id):
        if source.assignee == task.assignee:
            for entry in known.get(source.id, []):
                if 'content' in entry:
                    approved[entry['path']] = entry
    return [entry for entry in capture_stage_artifacts(task.assignee, list(approved))
            if entry.get('sha256') and entry['sha256'] == approved[entry['path']].get('sha256')]


def _fund_stage_artifacts(room_id: str, task: Task, *, require_content: bool = True) -> list[dict]:
    paths = list(_load(room_id).get('execution_paths', {}).get(task.id, []))
    for message in list_messages(room_id):
        if message.task_id != task.id or message.kind != "tool_result":
            continue
        for prefix in _FILE_SAVE_PREFIXES:
            if message.content.startswith(prefix):
                paths.append(message.content.removeprefix(prefix).strip())
                break
    return [file for file in capture_stage_artifacts(task.assignee, paths)
            if "content" in file and (not require_content or file["content"].strip())]


def _execution_versions(agent_id: str) -> dict[str, str]:
    """Inspect bounded, eligible workspace text files around an execution tool call."""
    root = workspace(agent_id)
    candidates = []
    for path in root.rglob('*'):
        relative = path.relative_to(root)
        if (path.is_file() and not path.is_symlink()
                and not any(part.startswith('.') or part in {'handoff', 'progress', '__pycache__'}
                            for part in relative.parts)):
            candidates.append(relative.as_posix())
            if len(candidates) == 256:
                break
    return {entry['path']: entry['sha256'] for entry in capture_stage_artifacts(agent_id, candidates)
            if entry.get('sha256')}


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


def _stage_action(room_id: str, task: Any, stage: Any, *, current_files: list[str] | None = None,
                  handoff_context: str = "") -> dict[str, Any] | None:
    revision = _revision_state(_load(room_id))
    if revision.get('task_id') == task.id:
        handoff_context += ('\nReview findings to address (reference data; check against the original request):\n'
                            + str(revision.get('findings', ''))[:6000]
                            + '\nResolve each blocking finding with actual saved changes and bounded checks. '
                              'In the final reply, state what changed and what evidence addresses each finding. '
                              'A promise to implement a missing component is not a completed revision.')
    if stage.kind == "review":
        instruction = (
            "output review\nCheck this work against what the person asked, and say whether it passes.\n"
            "Read the current handed-off work, following all page offsets, then check it with your tools.\n"
            "Choose evidence suited to the output: exercise requested software behavior, verify sources for "
            "factual claims, or compare a document/answer with the supplied material. "
            "Do not require code execution for an ordinary document or conversational answer.\n"
            "For multiple output formats, inspect every final file and cross-check their factual claims, "
            "numbers, direct quotations and source citations. Checking one format does not verify another.\n"
            "Check that removed or superseded claims are corrected in every final file and section.\n"
            "run_python stops after 10 seconds. Run bounded checks and close any temporary server in finally. "
            "For interactive software, test its actual interface. Only call functions actually defined in its code. "
            "Do not add requirements the person did not ask for.\n"
            "Separate blocking defects in requested behavior or factual accuracy from optional improvements. "
            "A research angle proposed by a teammate is not automatically an extra user requirement; "
            "do not fail solely because an optional topic or extra source is absent. "
            "Keep genuine contradictions and unsupported factual assertions blocking.\n"
            "Then return one review JSON. Reuse unchanged pages still visible in context; "
            "a changed file or a page no longer in context may be read again.\n"
            f"{task.goal}"
        )
        if current_files:
            paths = "\n".join(f"- {path}" for path in current_files)
            instruction += (
                "\nOpen these current handoff files first. Follow each displayed next offset until the file is complete.\n"
                f"{paths}"
            )
        if os.environ.get("NLP_BROWSER_CHANNEL") and "run_python" in load_profile(task.assignee).tools:
            instruction += (
                "\nThis host has Playwright and a configured browser channel. For browser interactions, "
                "use playwright.sync_api with chromium.launch(channel="
                f"{os.environ['NLP_BROWSER_CHANNEL']!r}, headless=True), an isolated offline context, "
                "and close it in finally. Keep each run_python check below 10 seconds; use run_tests for longer tests. "
                "Inspect actual UI behavior rather than only searching the source for function names."
            )
        return _run_agent(
            room_id, task.assignee, instruction + "\n" + handoff_context, expect="review", task_id=task.id, max_steps=_review_limit(room_id, task.id), post=False,
        )
    if stage.produces_artifact is False:
        return _run_agent(room_id, task.assignee,
                          "Complete this stage with a substantive answer. No file is required.\n" + task.goal + "\n" + handoff_context,
                          task_id=task.id, max_steps=WORK_STEPS, post=False)
    instruction = (
        "Do this stage and leave the result in your workspace, not inside handoff/.\n"
        "Files from the previous stage are under handoff/. Follow each displayed next offset until "
        "you have the sections needed for the change. You may read another page or file, a changed file, "
        "or a page no longer visible in context. Reuse unchanged pages that are still visible.\n"
        "Choose the output format from the request. A runnable Python script may need an entry point; "
        "a requested library function does not. "
        "do not turn a document or browser app into a command-line program.\n"
        "run_python stops a program after 10 seconds. Do not wait on input(). "
        "Use bounded checks suited to the deliverable; do not start a persistent server in a foreground test.\n"
        "If you explain how to use it, name that same command. "
        "Do not describe a menu or a flag the program does not have.\n"
        "Do what the person asked. Do not add requirements they did not ask for.\n"
        "For factual research, clearly state evidence limits and remove unsupported factual numbers or quotations "
        "instead of retaining them behind a caveat. Do not claim a full paper was read from an abstract or metadata.\n"
        "Retain the exact fetched Source URLs and document dates in factual deliverables; distinguish a publication "
        "date from the event date. When search fails, use known official index pages to discover actual links, "
        "rather than inventing article URLs or asking the person for public material a teammate can retrieve.\n"
        "If a tool call is cut off, write a shorter file. Never paste a tool call into the chat.\n"
        "Keep each file-writing response compact (about 6000 characters or less). "
        "For larger outputs, write a small usable first version, then append or edit focused sections. "
        "Do not simulate later tool results or concatenate multiple actions.\n"
        'In the final reply, optionally declare the actual final workspace files with '
        '"artifacts":["path/to/file"]. This is required for files created or changed through run_python '
        'instead of a file-writing tool. Declare only real, current deliverables; the host reads their bytes '
        'and still requires independent review. A path declaration does not prove correctness.\n'
        "For a requested standalone HTML slide deck, mark slide containers with data-slide and place "
        "data-slide-prev/data-slide-next on the navigation buttons outside the slides, so independent navigation "
        "checks can find them. This formatting convention does not determine the topic or slide content.\n"
        f"{task.goal}"
    )
    return _run_agent(room_id, task.assignee, instruction + "\n" + handoff_context, task_id=task.id, max_steps=WORK_STEPS, post=False)


def _ask_deliver(room_id: str, state: dict[str, Any] | None = None) -> None:
    state = _load(room_id)
    if os.environ.get("NLP_LEGACY_SCENE_WORKFLOWS") == "1" and not state.get("outcome_followup"):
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
    if kind == 'retry_work':
        if _stops_here(answer):
            _status(room_id, 'stopped', 'Stopped; failed attempt retained')
            return
        dispatcher = TaskDispatcher.load(room_id, state['parent_id'])
        task_id = state['task_id']
        dispatcher.retry_failed_work(task_id, answer)
        state.update(recorded=False, review_passed=False,
                     review_revisions={},
                     revision={'task_id': task_id, 'findings': 'Human feedback: ' + answer})
        _save(room_id, state)
        _status(room_id, 'active', 'Retrying with human feedback; independent review is still required')
        _drive(room_id)
        return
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
        dispatcher = None
        task = None
        if state.get("parent_id"):
            dispatcher = TaskDispatcher.load(room_id, state["parent_id"])
            dispatcher.resume_task(state["task_id"])
            task = dispatcher.start_next()
            if task is None:
                return
        output = _invoke(state["agent_id"], state["tool"], state.get("args") or {}, approved=True)
        _emit(room_id, _member(room_id, state["agent_id"]), "tool_result", output[:500], state.get("task_id"))
        action = _run_agent(
            room_id,
            state["agent_id"],
            state["instruction"],
            expect=state.get("expect") or "reply",
            max_steps=(_review_limit(room_id, task.id) if state.get("expect") == "review" else WORK_STEPS) if task is not None else 4,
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
        if _complete_stage_action(room_id, dispatcher, task, action):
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
            expect=state.get("expect") or "reply",
            max_steps=_review_limit(room_id, task.id) if state.get("expect") == "review" else WORK_STEPS,
            observations=f"{state.get('observations', '')}\nThe person answered: {answer}",
            post=False,
        )
        if action is None:
            return
        if _complete_stage_action(room_id, dispatcher, task, action):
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
            fact = " ".join((task.result or "No file was saved.").split())[:700]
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
    dispatcher = TaskDispatcher.load(room_id, parent_id)
    failed_reviews = [task for task in dispatcher.snapshot().children
                      if task.status == 'failed' and dispatcher.stage_for(task.id).kind == 'review'
                      and dispatcher.stage_for(task.id).revises]
    if dispatcher.snapshot().parent.status == 'failed' and failed_reviews:
        review = failed_reviews[-1]
        target = dispatcher.revision_target(review.id)
        findings = f"{review.result or ''}\nHuman requested: {answer}"
        dispatcher.retry_failed_review(review.id, findings)
        state.update(revised=False, recorded=False, review_passed=False, wait=None,
                     review_revisions={},
                     revision={'task_id': target.id, 'review_task_id': review.id, 'findings': findings})
        _save(room_id, state)
        _status(room_id, 'active', 'Retrying the reviewed work')
        _drive(room_id)
        return
    if os.environ.get("NLP_LEGACY_SCENE_WORKFLOWS") == "1" or dispatcher.snapshot().legacy:
        default_worker, reviewer = _follow_roles(room)
        produces_artifact = None
    else:
        default_worker, reviewer, produces_artifact = _followup_assignment(room, dispatcher, answer)
    worker = worker or default_worker
    goal = (
        "Continue this same task. Use the files already in the workspace. "
        "Do what the person just asked, in their own words.\n"
        f"{answer.strip()}"
    )
    try:
        dispatcher.continue_with(goal, worker, reviewer, produces_artifact=produces_artifact)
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


def _followup_assignment(room: Room, dispatcher: TaskDispatcher, answer: str) -> tuple[str, str, bool]:
    group = dispatcher.snapshot()
    roster = [f"{member.id}: {member.name}; tools={', '.join(load_profile(member.id).tools)}"
              for member in room.members if member.kind == "agent"]
    artifacts = _load(room.id).get("stage_artifacts", {})
    completed = [f"{task.assignee}: {task.goal}; files="
                 + ", ".join(entry["path"] for entry in artifacts.get(task.id, []))
                 for task in group.children if task.status == "done"]
    action = _run_agent(
        room.id, group.parent.assignee,
        "Assign this correction within the existing group using roles, tool capabilities and file ownership. "
        "Choose an appropriate worker and a different independent reviewer; do not select by room name. "
        "For focused file edits prefer a suitable owner with edit_file. Research corrections need source tools. "
        'Return {"type":"reply","content":"Assignment selected.","worker":"agent id",'
        '"reviewer":"different agent id","produces_artifact":true} (false for an answer without files).\n'
        + "Members:\n" + "\n".join(roster) + "\nCompleted work:\n" + "\n".join(completed)[-4000:]
        + "\nCorrection:\n" + answer,
        max_steps=1, post=False,
    )
    if action is None:
        raise LLMError("Follow-up assignment could not be completed")
    worker, reviewer, required = action.get("worker"), action.get("reviewer"), action.get("produces_artifact")
    members = {member.id for member in room.members if member.kind == "agent"}
    if (not isinstance(worker, str) or not isinstance(reviewer, str)
            or worker not in members or reviewer not in members or worker == reviewer or type(required) is not bool
            or required and not set(load_profile(worker).tools) & _FUND_WRITE_TOOLS):
        raise LLMError("The coordinator did not return a usable follow-up assignment")
    return worker, reviewer, required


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
        state = _load(room_id)
        if state.get("parent_id"):
            group = TaskDispatcher.load(room_id, state["parent_id"]).snapshot()
            save_delivery_handoff(room_id, group.parent, group.children, state.get("stage_artifacts", {}))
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


def _plan(room_id: str, coordinator: Member, *, feedback: str = "") -> dict[str, Any] | None:
    room = get_room(room_id)
    if os.environ.get("NLP_LEGACY_SCENE_WORKFLOWS") == "1" and room.scene.split(":")[-1] == "fund":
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
    if os.environ.get("NLP_LEGACY_SCENE_WORKFLOWS") == "1" and room.member_by_id("agent:planner"):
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
            "Also declare requires_tools as the tools that assignee must use directly in that stage. "
            "Match discovery, research, execution and editing steps to the listed capabilities. "
            "Keep the dependency graph small. Use review stages for assessments and their textual findings "
            "for revision; do not require a separate findings document unless the person needs that file. "
            "Intermediate selection or planning can produce a substantive answer with produces_artifact=false. "
            "A file-only role can use evidence supplied by completed dependencies, but cannot discover "
            "public sources by itself; schedule a capable researcher before asking that role to select "
            "facts or write from sources. Do not ask the person to supply public material that a teammate "
            "can obtain with its available tools. "
            "Set produces_artifact to true for a requested file and false for a conversational answer. "
            "Review stages must set produces_artifact=false or omit it; assign any requested article, "
            "report or other deliverable to a work stage, followed by independent review. "
            "If this request continues approved work, set reuse_delivery=true on stages needing its files. "
            "A review stage sets revises to the work stage it checks. "
            "The person's request is the whole requirement. Do not invent extra rules.\n"
            "Choose the stages, participants and output formats for this particular request. "
            "The room name is not a workflow. A newsroom can handle non-reporting work and a fund team "
            "can handle non-investment work. Do not assume a portfolio, article, application or presentation "
            "unless this request calls for it. Include independent verification suited to the requested output.\n"
            "Verify the final files after editing or format conversion. Arrange final editing before the last "
            "independent review, or add a later review of any files changed after an earlier check.\n"
            f"Members:\n{roster}"
        )
    previous = latest_delivery_context(room_id)
    if previous:
        instruction += "\nPrevious approved work (reference, not new requirements):\n" + previous[:2000]
    action = _run_agent(room_id, coordinator.id, instruction, expect="plan", observations=feedback, post=False)
    if action is None:
        if _stopped(room_id):
            _status(room_id, room.status, "Paused.")
        return None
    if action.get("type") == "plan" and (action.get("stages") or action.get("research")):
        return normalize_model_plan(action)
    fallback = _fallback(room) if os.environ.get("NLP_LEGACY_SCENE_WORKFLOWS") == "1" else None
    if fallback is None:
        raise LLMError("The coordinator did not return a usable task-specific plan")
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
    profile = load_profile(agent_id)
    state = _load(room_id)
    needs_file = task_id is not None
    has_owned_input = False
    reuse_existing = False
    current_artifacts = False
    current_records = []
    current = None
    source_reads = state.get('source_reads', [])
    source_reads = source_reads if isinstance(source_reads, list) else []
    if task_id and state.get("parent_id"):
        dispatcher = TaskDispatcher.load(room_id, state["parent_id"])
        stage = dispatcher.stage_for(task_id)
        needs_file = stage.produces_artifact is not False
        reuse_existing = stage.reuse_delivery
        current = next(task for task in dispatcher.snapshot().children if task.id == task_id)
        has_owned_input = bool(_unchanged_dependency_artifacts(room_id, dispatcher, current))
        current_records = _fund_stage_artifacts(room_id, current, require_content=False)
        current_artifacts = bool(current_records)
        previous_fetches = [item for item in state.get('tool_outputs', [])
                            if isinstance(item, dict) and item.get('tool') == 'fetch_url'
                            and item.get('task_id') == task_id and item.get('agent_id') == agent_id]
        for previous in previous_fetches[-24:]:
            recovered = cache_fetch(room_id, current, previous.get('args'), previous.get('output'))
            if recovered and not any(entry.get('path') == recovered['path'] for entry in source_reads if isinstance(entry, dict)):
                source_reads.append(recovered)
        source_reads = source_reads[-48:]
        _stash(room_id, 'source_reads', source_reads)
    if expect == 'reply' and needs_file:
        findings = [finding for entry in current_records[:16]
                    for finding in python_findings(agent_id, entry['path'])]
        if findings:
            instruction += ('\nHost static check of this stage\'s saved Python files (advisory; verify dynamic initialization):\n'
                            + '\n'.join(findings[:8]))
    root = workspace(agent_id)
    existing_files = any(path.is_file() and not path.is_symlink()
                         and not any(part.startswith('.') or part in {'handoff', 'progress', '__pycache__'}
                                     for part in path.relative_to(root).parts)
                         for path in root.rglob('*')) if root.exists() else False
    existing_files = current_artifacts or has_owned_input or (reuse_existing and existing_files)
    cache = MaterialCache(agent_id, room_id, task_id, state.get("material_cache"))
    limit = max(max_steps, 1)
    thought = 0
    step = 0
    free_reads = 0
    free_cut = True
    empty_retries = 0
    format_retry = False
    browse_requests: dict[str, int] = {}
    browse_results: dict[str, str] = {}
    recovery_tool: str | None = None
    context_recovery = False
    context_returns: dict[tuple[str, str], int] = {}
    last_write_path: str | None = None
    consecutive_full_writes = 0
    next_action_guidance = ''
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
        os.environ.get("NLP_LEGACY_SCENE_WORKFLOWS") == "1"
        and task_id is not None and agent_id in {"agent:research", "agent:risk", "agent:marketing"}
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
        nonlocal step, free_reads, observations, next_action_guidance
        next_action_guidance = note
        observations += note
        if free_reads < 3:
            free_reads += 1
            step -= 1

    while step < limit:
        if _stopped(room_id):
            return None
        step += 1
        restricted_tool = recovery_tool
        revision_save_due = bool(revision) and fund_write_pending and step > limit - 3
        prompt = instruction
        if task_id is not None:
            prompt += source_index(room_id, task_id, agent_id, source_reads)
        if next_action_guidance:
            prompt += '\nHost execution guidance for the next action: ' + next_action_guidance
        if context_recovery:
            prompt += ('\nThe requested historical material has already been returned in this stage. '
                       'The context action is temporarily unavailable until you make progress with a permitted tool. '
                       'Use the material already read; do not alternate progress, memory and repeated file reads. '
                       'Complete a concrete task action or report the specific blocker.')
        if expect == 'reply' and needs_file and step > limit - 6:
            prompt += (f'\nOnly {limit - step + 1} actions remain in this stage. '
                       'Finish the requested changes using the evidence already read. '
                       'Use file-writing tools to save actual results; a plan, promise or scaffold is not completion. '
                       'If a concrete blocker prevents completion, state it accurately rather than claiming success.')
        if format_retry:
            prompt += ('\nThe previous tool action was invalid or incomplete JSON and did not execute. '
                       'Return one complete tool action. Escape quotes and newlines inside strings. '
                       'Keep this edit or file chunk below 2000 characters; continue larger work later.')
        if (needs_file and not existing_files and expect == "reply" and "write_file" in load_profile(agent_id).tools
                and not any(f"\nTOOL {name}" in observations for name in ("write_file", "edit_file", "append_file"))):
            prompt += (
                "\nWork one concrete step at a time. Gather evidence before writing factual claims. "
                "Create the smallest complete useful implementation or coherent document first. "
                "Split long implementations into files when appropriate and use focused edits to finish them. "
                "Empty placeholders and promises to fill them later are not a deliverable."
            )
        elif needs_file and existing_files and expect == "reply":
            prompt += (
                "\nA deliverable already exists in your workspace. Read the relevant sections and revise it in place. "
                "Prefer focused edit_file or append_file changes. Preserve working code and records; "
                "do not replace the implementation with an empty scaffold or drop its script while rewriting the layout. "
                "For code, change one small function or UI section at a time, keeping old plus new text "
                "below about 2500 characters. For a short text document, a complete coherent rewrite is acceptable. "
                "Do not append duplicate versions of the same document or section; replace superseded text."
            )
        build_options = {}
        if expect == 'review':
            build_options.update(max_chars=64000, observation_limit=48000)
        elif task_id is not None and (needs_file or 'fetch_url' in profile.tools):
            build_options.update(max_chars=48000, observation_limit=36000)
        if expect == 'reply' and task_id is not None and step == limit:
            prompt += (
                '\nThis is the final work turn. Return the completed stage response using the evidence actually '
                'obtained and files actually saved. Include substantive research findings and their limits when '
                'this is a research handoff. If required work is unfinished, return a pause with the concrete '
                'blocker and what remains, rather than claiming completion. Do not start another tool action '
                'without time to inspect its result.'
            )
            build_options['allowed_tools'] = ()
        if expect == "review" and step == limit:
            prompt += (
                "\nThis is the final review turn. Do not call another tool. Return review JSON now, "
                "using only the evidence already obtained. Set passed=false if verification is incomplete "
                "or any required behavior is missing, and state the concrete findings."
            )
            build_options["allowed_tools"] = ()
        if revision_save_due:
            prompt += "\nNow use a listed file-writing tool to save the changed proposal."
            build_options["allowed_tools"] = tuple(sorted(fund_writers))
        if restricted_tool:
            prompt += ('\nThe same read action has already returned its result repeatedly. '
                       f'{restricted_tool} is unavailable for this turn. '
                       'Use another permitted action to make progress, or report the specific blocker. '
                       'Do not repeat that read or claim new evidence was obtained.')
            offered = build_options.get('allowed_tools', load_profile(agent_id).tools)
            build_options['allowed_tools'] = tuple(name for name in offered if name != restricted_tool)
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
            raw = "".join(iter_content(messages, lambda: _stopped(room_id), json_response=True))
            thought += max(1, int((time.perf_counter() - started) * 1000))
        except LLMError as exc:
            if str(exc) == "The model returned empty content" and empty_retries == 0 and step < limit:
                empty_retries += 1
                observations += (
                    "\nThe previous model request returned no action. No tool ran. "
                    "Return one small next action only; keep any file edit below 1500 characters. "
                    "Continue larger changes through later tool calls."
                )
                continue
            if task_id and state.get("parent_id"):
                dispatcher = TaskDispatcher.load(room_id, state["parent_id"])
                stage = dispatcher.stage_for(task_id)
                saved = _fund_stage_artifacts(room_id, next(t for t in list_tasks(room_id) if t.id == task_id))
                snapshot = dispatcher.snapshot()
                reviewed_later = any(s.kind == "review" and stage.id in s.depends_on for s in snapshot.stages)
                if expect == "reply" and stage.kind == "work" and stage.produces_artifact is not False and saved and reviewed_later:
                    _status(room_id, get_room(room_id).status,
                            f"Draft preserved after model request failed: {exc}. Independent review is required.")
                    return {"type": "reply", "content": "Host preserved the saved draft for independent review; quality is not yet verified."}
            record_failure(agent_id, room_id, str(exc))
            if task_id and _load(room_id).get("parent_id"):
                TaskDispatcher.load(room_id, _load(room_id)["parent_id"]).fail(task_id, str(exc))
            _status(room_id, "stopped", f"Failed: {exc}")
            return None
        if _stopped(room_id):
            return None
        parsed = _parse(raw)
        if needs_file and task_id is not None and expect == 'reply' and parsed.get('type') == 'reply':
            parsed = _reply_file_selection(parsed)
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
            format_retry = True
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
        format_retry = False
        if parsed.get("type") in {"tool", "context", "pause"}:
            action = parsed
        else:
            action = _finish_action(parsed, expect)
        kind = action.get("type")
        if kind == "context":
            if context_recovery:
                continue
            ref = str(action.get("ref") or "")
            try:
                reused_before = getattr(cache, 'stats', {}).get('reused', 0)
                body = cache.fetch(ref, messages)
            except (OSError, ValueError) as exc:
                observations += (
                    f"\nCould not read {ref}: {exc}. "
                    "Use a memory id from the catalog, or continue with the files already read."
                )
                continue
            key = (ref, body)
            context_returns[key] = context_returns.get(key, 0) + 1
            context_recovery = (getattr(cache, 'stats', {}).get('reused', 0) > reused_before
                                or context_returns[key] >= 2)
            observations += f"\nHistorical reference data ({ref}):\n{body}"
            _stash(room_id, "material_cache", cache.snapshot())
            continue
        if kind == "tool":
            name = str(action.get("name") or "")
            args = action.get("args") if isinstance(action.get("args"), dict) else {}
            allowed = load_profile(agent_id).tools
            if name not in allowed:
                observations += f"\nTool not permitted: {name}. Available tools: {', '.join(allowed) or 'none'}."
                continue
            if name == restricted_tool:
                recovery_tool = name
                continue
            if revision_save_due and name not in fund_writers:
                observations += "\nSave the revised proposal with a listed file-writing tool."
                continue
            if name in GATED:
                _hold(room_id, "tool", agent_id, task_id, instruction, observations, expect, name, args)
                return None
            signature = _browse_signature(agent_id, name, args)
            visible_result = browse_results.get(signature, '')
            still_visible = bool(visible_result) and visible_result in messages[-1]['content']
            if name in _BROWSE_TOOLS and browse_requests.get(signature, 0) >= 3 and still_visible:
                _spare_read("\nThis exact unchanged request is already visible in context: "
                            + json.dumps([name, args], ensure_ascii=False)
                            + ". Use its result, read another offset/file, or make the requested edit. "
                              "The read tool remains available for different requests.")
                continue
            if name in _BROWSE_TOOLS:
                browse_requests[signature] = browse_requests.get(signature, 0) + 1
            tool_started = time.perf_counter()
            track_execution = task_id is not None and expect == 'reply' and name in {'run_python', 'run_tests'}
            before_execution = _execution_versions(agent_id) if track_execution else {}
            execution = run_execution(agent_id, name, args) if software_review and name in {"run_python", "run_tests"} else None
            output = execution.output if execution is not None else _invoke(agent_id, name, args)
            if track_execution:
                after_execution = _execution_versions(agent_id)
                changed = [path for path, digest in after_execution.items() if before_execution.get(path) != digest]
                if changed:
                    execution_paths = _load(room_id).get('execution_paths', {})
                    execution_paths[task_id] = list(dict.fromkeys(execution_paths.get(task_id, []) + changed))[:24]
                    _stash(room_id, 'execution_paths', execution_paths)
            tool_ms = max(1, int((time.perf_counter() - tool_started) * 1000))
            if task_id:
                try:
                    record_tool_result(room_id, task_id, agent_id, name, output)
                except (OSError, ValueError):
                    pass
            _note_tool(room_id, agent_id, output, task_id, name=name, args=args)
            if name == 'fetch_url' and current is not None:
                cached = cache_fetch(room_id, current, args, output)
                if cached:
                    source_reads = [entry for entry in source_reads if isinstance(entry, dict)
                                    and entry.get('path') != cached['path']]
                    source_reads.append(cached)
                    source_reads = source_reads[-48:]
                    _stash(room_id, 'source_reads', source_reads)
            preview = {"read_file": 4200, "fetch_url": 6500, "search": 4000,
                       "run_python": 2200, "run_tests": 2200}.get(name, 500)
            marker = f"\nTOOL {name}: {output[:preview]}"
            if name == 'read_file' and not output.startswith(('No such file', 'read_file ')):
                boundary = ('More text follows; use the next offset printed below.'
                            if output.startswith('[Partial file.') else
                            'End of file reached in this read. There is no later page; use these contents to proceed.')
                marker = ('\nRead request: ' + json.dumps(args, ensure_ascii=False)
                          + '\n' + boundary + marker)
            if name in _BROWSE_TOOLS and marker in messages[-1]['content']:
                _spare_read(
                    "\nThe result of this exact request is unchanged and still visible: "
                    + json.dumps([name, args], ensure_ascii=False)
                    + ". Reuse it; other pages, files and changed versions remain readable."
                )
                continue
            if name in _BROWSE_TOOLS:
                browse_results[signature] = marker
            if output.startswith("read_file ") or output.startswith("No such file"):
                hint = (' Copy an existing path exactly; do not invent or alter its directory identifier.'
                        if output.startswith('No such file') else ' Use offset 0 and limit 4000.')
                if 'is past the end of' in output:
                    hint = (' End of file confirmed. Do not request this or any larger offset again. '
                            'Use earlier contents to edit or verify the actual file; missing code must be implemented, not read from a nonexistent page.')
                observations += f"\n{output}{hint}"
                next_action_guidance = output[:200] + hint
                _emit(room_id, member, "tool_result", output[:500], task_id, thought_ms=tool_ms)
                continue
            recovery_tool = None
            context_recovery = False
            next_action_guidance = ''
            if name == 'read_file':
                next_action_guidance = ('The last read request was ' + json.dumps(args, ensure_ascii=False)
                                        + '. ' + boundary)
            _emit(room_id, member, "tool_result", output[:500], task_id, thought_ms=tool_ms)
            observations += marker
            if name in {'write_file', 'edit_file', 'append_file'} and output.startswith(_FILE_SAVE_PREFIXES):
                findings = python_findings(agent_id, str(args.get('path', '')))
                if findings:
                    next_action_guidance = ('Static Python check of the saved file (advisory, not a full runtime test):\n'
                                            + '\n'.join(findings))
                    observations += '\n' + next_action_guidance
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
            if (os.environ.get("NLP_LEGACY_SCENE_WORKFLOWS") == "1"
                    and output.startswith("Wrote ") and str(args.get("path") or "").endswith(".py")):
                observations += (
                    "\nDo not read this file back. If it has no if __name__ == '__main__' block, "
                    "append_file that block next so python can run it."
                )
            if output.startswith("Wrote ") and str(args.get("path") or "").endswith(".md") and not fund_write_pending:
                if os.environ.get('NLP_LEGACY_SCENE_WORKFLOWS') == '1':
                    observations += "\nThe note is saved. Reply with how to use it. Do not read it back."
                else:
                    observations += ('\nThe file was saved. Continue the remaining research or implementation '
                                     'required by this stage. Complete placeholders and verify claims before the final reply.')
            if name == 'write_file' and output.startswith('Wrote '):
                path = str(args.get('path') or '')
                consecutive_full_writes = consecutive_full_writes + 1 if path == last_write_path else 1
                last_write_path = path
                if consecutive_full_writes >= 2 and len(str(args.get('content') or '')) > 1500:
                    recovery_tool = 'write_file'
                    observations += ('\nThe document has been saved twice consecutively. '
                                     'Verify the saved version or finish this stage rather than rewriting it again.')
            else:
                last_write_path, consecutive_full_writes = None, 0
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
            and (not spoken or (needs_file and not has_owned_input and _only_browsed(observations)) or opening)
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
    return {"type": "reply", "content": "Stopped after the step limit.",
            "_execution_exhausted": True, "_thought_ms": thought}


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
    if name not in load_profile(agent_id).tools:
        return f"Tool not permitted: {name}"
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
            if message.sender.id == task.assignee and message.task_id == task.id
            and message.kind in {"chat", "task", "tool_result"}
        ]
        if review and review not in evidence:
            evidence.append(review)
        evidence.extend(item["output"] for item in outputs
                        if item.get("agent_id") == task.assignee and item.get('task_id') == task.id)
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


def _note_tool(room_id: str, agent_id: str, output: str, task_id: str | None = None, *, name: str | None = None,
               args: dict | None = None) -> None:
    state = _load(room_id)
    state.setdefault("tool_outputs", []).append({"agent_id": agent_id, "task_id": task_id, "tool": name,
                                                 "args": args, "output": output})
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
        if kind in TOOL_USAGE:
            args = data.get('args')
            if not isinstance(args, dict):
                args = {key: value for key, value in data.items() if key not in {'type', 'name'}}
            return {'type': 'tool', 'name': kind, 'args': args}
        if kind == 'tool' and isinstance(data.get('name'), str) and data['name'] in TOOL_USAGE and 'args' not in data:
            return {'type': 'tool', 'name': data['name'],
                    'args': {key: value for key, value in data.items() if key not in {'type', 'name'}}}
        if kind not in _ACTION_TYPES and isinstance(data.get("args"), dict):
            return {"type": "tool", "name": kind, "args": data["args"]}
        return data
    return {"type": "reply", "content": _hide_protocol(raw).strip()}


def _reply_file_selection(action: dict[str, Any]) -> dict[str, Any]:
    """Accept an explicit trailing file list from older reply formatting."""
    if 'artifacts' in action:
        return action
    content = action.get('content')
    if not isinstance(content, str):
        return action
    match = re.search(r'(?:^|\n)artifacts\s*:\s*(\[[^\n]*\])\s*$', content)
    if match is None:
        return action
    try:
        paths = json.loads(match.group(1))
    except json.JSONDecodeError:
        return action
    if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
        return action
    return {**action, 'content': content[:match.start()].rstrip(), 'artifacts': paths}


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
            data = json.loads(raw[start : end + 1], strict=False)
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
        tool_call = kind in TOOL_USAGE or kind not in _ACTION_TYPES and isinstance(data, dict) and isinstance(data.get("args"), dict)
        if kind not in {"tool", "pause", "context", "plan", "review"} and not tool_call:
            kept.append(chunk)
        index = end + 1
    return "\n".join(line for line in "".join(kept).splitlines() if line.strip())


def _text(action: dict[str, Any]) -> str:
    if action.get("type") == "plan":
        return str(action.get("summary") or "")
    return _hide_protocol(str(action.get("content") or action.get("summary") or ""))


def _unfinished_tool(raw: str) -> bool:
    """Malformed tool JSON must be corrected, never spoken as a finished answer."""
    native_markup = re.search(r'<[^>\n]*(?:DSML|tool[_-]?call|invoke|parameter)[^>\n]*>', raw, re.I)
    if native_markup and not any(isinstance(data.get('type'), str)
                                 and (data['type'] in _ACTION_TYPES or data['type'] in TOOL_USAGE)
                                 for data in _json_objects(raw)):
        return True
    start = raw.find("{")
    if start < 0:
        return False
    kind = re.match(r'\{\s*"type"\s*:\s*"([^"]+)"', raw[start:])
    if kind is None or kind.group(1) not in {'tool', *TOOL_USAGE}:
        return False
    end = _brace_end(raw, start)
    if end < 0:
        return True
    try:
        json.loads(raw[start:end + 1], strict=False)
    except json.JSONDecodeError:
        return True
    return False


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
    """Recognize a short direct question when the model omitted the pause action."""
    body = " ".join(text.split())
    if len(body) > 400 or body.startswith(("#", "<", ">", "- ")):
        return False
    return (body.lower().startswith("please confirm")
            or bool(re.match(r"^(?:what|which|when|where|who|how|can|could|would|should|do|are|is)\b", body, re.I))
            and body.endswith(("?", "？")))


def _visible_so_far(raw: str, expect: str) -> str:
    start = raw.find("{")
    if start < 0:
        return "" if expect == "plan" else raw.strip()
    body = raw[start:]
    kind_match = re.search(r'"type"\s*:\s*"([^"]*)', body)
    kind = kind_match.group(1) if kind_match else ""
    if kind.startswith(("too", "pau", "con")) or kind in TOOL_USAGE:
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


def _browse_signature(agent_id: str, name: str, args: dict[str, Any]) -> str:
    version = None
    if name == 'read_file':
        try:
            stat = resolve(agent_id, str(args.get('path', ''))).stat()
            version = (stat.st_mtime_ns, stat.st_size)
        except (OSError, ValueError, SandboxError):
            pass
    return json.dumps([name, args, version], sort_keys=True, ensure_ascii=False)


def _revision_state(state: dict[str, Any]) -> dict[str, Any]:
    """Legacy workflows stored a text note in revision, not a task record."""
    revision = state.get('revision')
    return revision if isinstance(revision, dict) else {}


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
