"""Run the reporting workflow for a newsroom group."""

from __future__ import annotations

import json
import os
import re
from datetime import date
from urllib.parse import unquote

from src import orchestrator as orch, web_sources
from src.agents import load_profile
from src.context import build
from src.evolution import record_tool_result
from src.models import Room, Task
from src.scenario_skills import SkillCatalog
from src.session.api import get_room, list_messages, pause_room
from src.stage_handoffs import (
    MAX_ARTIFACT_BYTES,
    _artifact_path,
    capture_stage_artifacts,
    prepare_previous_delivery_inputs,
    prepare_stage_inputs,
    save_delivery_handoff,
)
from src.task_dispatcher import DispatchError, TaskDispatcher


DRAFT = "draft_report"
CHECK = "check_report"
EDIT = "prepare_publication"
ROLES = {DRAFT: "agent:reporter", CHECK: "agent:fact_checker", EDIT: "agent:editor"}
LIMITS = {DRAFT: 12, CHECK: 9, EDIT: 5}
DRAFT_WRITE_ATTEMPTS = 5
CHECK_VERDICT_ATTEMPTS = 4
BRIEF_SCHEMA = (
    '{"type":"plan","summary":"short title","brief":"scope, audience and formats",'
    '"use_web_sources":true,"search_query":"short public search query when needed",'
    '"source_url":"known primary source or official index URL, or empty","reuse_delivery":false}'
)
BRIEF_PROMPT = (
    "Write a short editorial brief for the current newsroom request. "
    "The application assigns the Reporter to research and write, the Fact-Checker to verify, "
    "and the Editor to prepare the checked copy. Preserve the topic, scope, readers, formats and sourcing constraints. "
    "Set use_web_sources to true if outside evidence is needed, or false if the supplied materials suffice. "
    "For a public search, set search_query to a short query using the requested subject and any named organization or place. "
    "Give a known official publication or research index as source_url when it is relevant; leave it empty if uncertain. "
    "Set reuse_delivery to true only when the request builds on an approved delivery. "
    "Keep editorial defaults within the requested scope. Require a fixed number of sources only when the requester specifies one. "
    "Make delegated editorial choices using reasonable defaults. Return a pause only for an essential decision."
)
_PARTIAL = re.compile(r"^\[Partial file\. Continue with read_file offset=(\d+)\.\]")
_SEARCH_STOP_WORDS = frozenset((
    "about and are announcement announcements article current for from how latest news official recent release "
    "report search site source study the this with www http https com org edu"
).split())


def applies_to(room: Room) -> bool:
    return all(room.member_by_id(role) is not None for role in ROLES.values())


def _ask_model(room_id: str, agent_id: str, instruction: str, *, task_id: str | None = None,
               tools: tuple[str, ...] = (), evidence: str = "", schema: str = "", json_response: bool = True,
               recover_fund_write: bool = False) -> dict:
    messages = build(agent_id, room_id, instruction, task_id=task_id, window=0, memory_limit=0, allowed_tools=tools)
    if schema:
        messages[0]["content"] += "\n\nJSON action format\n" + schema
    if evidence:
        messages[-1]["content"] += "\n\nCurrent handoff and tool data\n" + evidence
    raw = "".join(orch.iter_content(messages, lambda: orch._stopped(room_id), json_response=json_response))
    action = orch._parse(raw)
    if recover_fund_write and action.get("type") == "reply":
        for candidate in (raw, str(action.get("content") or "")):
            recovered, attempted = orch._fund_write_action(candidate, set(tools))
            if recovered is not None:
                return recovered
            if attempted:
                break
    return action


def _pause(room_id: str, agent_id: str, question: str, task_id: str | None = None) -> None:
    orch._hold(room_id, "clarify", agent_id, task_id, "", "", "reply")
    pause_room(room_id, reason="clarify", question=question, asked_by=agent_id, task_id=task_id,
               pending_action={"action": "clarify"})


def start(room_id: str) -> None:
    chief = orch._coordinator(get_room(room_id))
    skill = SkillCatalog.from_directory().select(scene="newsroom")
    state = {"newsroom": True, "review_passed": False, "stage_artifacts": {}, "events": {},
             "revision": "", "revision_count": 0}
    orch._save(room_id, state)
    instruction = f"{BRIEF_PROMPT}\nLocal date for relative dates: {date.today().isoformat()}."
    for _ in range(3):
        if orch._stopped(room_id):
            return
        brief = _ask_model(room_id, chief.id, instruction, schema=BRIEF_SCHEMA)
        if orch._stopped(room_id):
            return
        if brief.get("type") == "pause" and brief.get("question"):
            _pause(room_id, chief.id, str(brief["question"]))
            return
        summary = brief.get("summary")
        guidance = brief.get("brief")
        web = brief.get("use_web_sources")
        reuse = brief.get("reuse_delivery", False)
        if (brief.get("type") == "plan" and isinstance(summary, str) and summary.strip()
                and isinstance(guidance, str) and guidance.strip() and type(web) is bool and type(reuse) is bool):
            break
        instruction = BRIEF_PROMPT + "\nReturn a complete brief with a nonempty summary, scope, and boolean choices."
    else:
        orch._status(room_id, "stopped", "Failed: The newsroom did not receive a usable editorial brief.")
        return
    stages = [
        {"id": DRAFT, "assignee": ROLES[DRAFT], "kind": "work", "depends_on": [],
         "goal": f"{skill.instructions['reporter']}\nEditorial brief: {guidance.strip()[:1600]}",
         "produces_artifact": True, "reuse_delivery": reuse},
        {"id": CHECK, "assignee": ROLES[CHECK], "kind": "review", "depends_on": [DRAFT],
         "goal": skill.instructions["fact_checker"], "revises": DRAFT},
        {"id": EDIT, "assignee": ROLES[EDIT], "kind": "work", "depends_on": [CHECK],
         "goal": skill.instructions["editor"]},
    ]
    try:
        group = TaskDispatcher(room_id).create(
            {"type": "plan", "summary": summary.strip()[:240], "stages": stages}, coordinator_id=chief.id,
        )
    except DispatchError as exc:
        orch._status(room_id, "stopped", f"Failed: {exc}")
        return
    search_query = brief.get("search_query")
    search_query = " ".join(search_query.split())[:200] if isinstance(search_query, str) else ""
    source_url = brief.get("source_url")
    source_url = source_url.strip() if isinstance(source_url, str) else ""
    state.update(
        parent_id=group.parent.id, use_web_sources=web, search_query=search_query or summary.strip()[:200],
        source_url=source_url if web_sources._http_url(source_url) else "",
        requested_source=_requested_url(room_id),
    )
    orch._save(room_id, state)
    orch._emit(room_id, chief, "task", group.parent.goal, group.parent.id)
    _drive(room_id, state)


def resume(room_id: str, answer: str, state: dict) -> None:
    restart = orch._begin_group if state.get("fund_proposal") else start
    wait = state.get("wait")
    state["wait"] = None
    if state.get("review_retry_task") and answer.strip().casefold() in {"stop", "no", "停止"}:
        state.pop("review_retry_task")
        orch._save(room_id, state)
        orch._close_parent(room_id, "blocked", "Fact-check stopped by the requester.")
        orch._status(room_id, "stopped", "Fact-check stopped.")
        return
    orch._save(room_id, state)
    if wait == "deliver":
        intent = orch._delivery_intent(room_id, answer)
        if intent == "continue":
            restart(room_id)
            return
        dispatcher = TaskDispatcher.load(room_id, state["parent_id"])
        group = dispatcher.snapshot()
        orch._finish(room_id, "yes" if intent == "accept" else "no", state["review_passed"])
        if intent == "accept" and state["review_passed"]:
            save_delivery_handoff(room_id, group.parent, group.children, state["stage_artifacts"])
    elif state.get("task_id") and state.get("parent_id"):
        TaskDispatcher.load(room_id, state["parent_id"]).resume_task(state["task_id"])
        _drive(room_id, state)
    else:
        restart(room_id)


def _drive(room_id: str, state: dict) -> None:
    dispatcher = TaskDispatcher.load(room_id, state["parent_id"])
    while not orch._stopped(room_id):
        task = dispatcher.start_next()
        if task is None:
            if all(child.status == "done" for child in dispatcher.snapshot().children):
                state["wait"] = "deliver"
                orch._save(room_id, state)
                pause_room(room_id, reason="clarify", question="Deliver this result?",
                           asked_by=orch._coordinator(get_room(room_id)).id, task_id=state["parent_id"],
                           pending_action={"action": "deliver"})
            return
        stage = dispatcher.stage_for(task.id)
        try:
            action = _run_stage(room_id, dispatcher, task, stage.id, state)
        except orch.LLMError as exc:
            orch.record_failure(task.assignee, room_id, str(exc))
            action = {"type": "incomplete", "content": str(exc)}
        if action is None:
            if get_room(room_id).pause is None and orch._stopped(room_id):
                dispatcher.block(task.id, "Paused")
            return
        result = action["content"]
        revision_count = state.get("revision_count", int(bool(state.get("revision"))))
        revision_limit = 2 if state.get("fund_proposal") else 1
        if action["type"] == "review" and action["passed"] is False and revision_count < revision_limit:
            target = dispatcher.revision_target(task.id)
            if target is None:
                raise DispatchError("The newsroom check has no draft to revise")
            dispatcher.request_revision(task.id, result)
            state["revision"] = result
            state["revision_count"] = revision_count + 1
            source_terms = _draft_source_terms(state)
            state["events"][target.id] = [
                event for event in state["events"].get(target.id, [])
                if _is_source(event, source_terms)
                or (state.get("fund_proposal") and event["name"] in {"search", "fetch_url"})
            ]
            state["events"].pop(task.id, None)
            orch._save(room_id, state)
            orch._emit(room_id, orch._member(room_id, task.assignee), "chat", result, task.id)
            continue
        if action["type"] == "incomplete" or action.get("passed") is False:
            dispatcher.fail(task.id, result)
            state["review_passed"] = False
            state["recorded"] = True
            orch._save(room_id, state)
            orch._status(room_id, "stopped", f"Failed: {result}")
            return
        if stage.id == CHECK:
            state["review_passed"] = True
        orch._save(room_id, state)
        orch._emit(room_id, orch._member(room_id, task.assignee), "chat", result, task.id)
        dispatcher.complete(task.id, result)


def _readable(output: str) -> bool:
    return bool(output.strip()) and not output.startswith(("No such file:", "read_file ", "Path "))


def _pending_reads(events: list[dict], paths: set[str], *, pages: dict[str, list[str]] | None = None) -> dict[str, int]:
    remaining = dict.fromkeys(paths, 0)
    for event in events:
        path, output = event["path"], event["output"]
        if (event["name"] != "read_file" or path not in remaining or event["offset"] != remaining[path]
                or not _readable(output)):
            continue
        partial = _PARTIAL.match(output)
        if pages is not None:
            pages.setdefault(path, []).append(output.partition("\n")[2] if partial else output)
        if partial:
            remaining[path] = int(partial[1])
        else:
            remaining.pop(path)
    return remaining


def _read_all(events: list[dict], paths: set[str]) -> bool:
    return not _pending_reads(events, paths)


def _handoff_text(events: list[dict], paths: set[str]) -> str:
    pages: dict[str, list[str]] = {}
    _pending_reads(events, paths, pages=pages)
    return "\n\n".join(f"{path}\n{''.join(pages[path])}" for path in sorted(pages))


def _read_handoff(room_id: str, task: Task, stage_id: str, paths: dict[str, str], events: list[dict]) -> None:
    """Read all pages of the current handoff before requesting the model's judgment or note."""
    for path, offset in sorted(_pending_reads(events, set(paths.values())).items()):
        while offset <= MAX_ARTIFACT_BYTES and not orch._stopped(room_id):
            action = {"type": "tool", "name": "read_file", "args": {"path": path, "offset": offset}}
            event, _ = _tool(room_id, task, stage_id, action, paths, events)
            if event is None or not _readable(event["output"]):
                break
            events.append(event)
            partial = _PARTIAL.match(event["output"])
            if not partial or int(partial[1]) <= offset:
                break
            offset = int(partial[1])


def _proposal_path(events: list[dict]) -> str:
    for event in events:
        if event["saved"]:
            path = _artifact_path(event["path"])
            if path is not None:
                return path
    return ""


def _draft_files(task: Task, events: list[dict], previous: list[dict], *, fund_proposal: bool) -> list[dict]:
    if fund_proposal:
        proposal = _proposal_path(events)
        written = [proposal] if proposal else []
    else:
        written = [event["path"] for event in events if event["saved"]]
    if not written:
        return []
    previous_paths = [] if fund_proposal else [entry["path"] for entry in previous]
    files = capture_stage_artifacts(task.assignee, list(dict.fromkeys(written + previous_paths)))
    readable = [entry for entry in files if entry.get("content", "").strip()]
    if fund_proposal:
        before = {entry["sha256"] for entry in previous}
        return readable if any(entry["sha256"] not in before for entry in readable) else []
    before = {(entry["path"], entry["sha256"]) for entry in previous}
    return readable if any((entry["path"], entry["sha256"]) not in before for entry in readable) else []


def _topic_words(text: str) -> set[str]:
    return {word for word in re.findall(r"[^\W_]+", unquote(text).casefold())
            if len(word) > 1 and not word.isdecimal() and word not in _SEARCH_STOP_WORDS}


def _topic_score(terms: set[str], text: str) -> int:
    words = _topic_words(text)
    folded = unquote(text).casefold()
    return sum(term in words or (not term.isascii() and term in folded) for term in terms)


def _draft_source_terms(state: dict) -> set[str]:
    if state.get("fund_proposal") or state.get("requested_source"):
        return set()
    return _topic_words(state.get("search_query", ""))


def _is_source(event: dict, terms: set[str] | None) -> bool:
    return (event["name"] == "fetch_url" and web_sources.has_source_text(event["output"])
            and (not terms or _topic_score(terms, event["output"]) > 0))


def _source_ready(events: list[dict], terms: set[str] | None = None) -> bool:
    return any(_is_source(event, terms) for event in events)


def _retrieved_source_text(events: list[dict], terms: set[str] | None = None) -> str:
    pages = {
        event["output"].splitlines()[0]: event["output"]
        for event in events
        if _is_source(event, terms)
    }
    return "\n\n".join(reversed(pages.values()))


def _finish_draft(room_id: str, task: Task, context: str, tools: tuple[str, ...], handoff: str, state: dict) -> dict | None:
    events = state["events"][task.id]
    artifacts = state["stage_artifacts"]
    previous = artifacts.get(task.id, [])
    writers = tuple(tool for tool in tools if tool in {"write_file", "append_file"})
    source_text = _retrieved_source_text(events, _draft_source_terms(state))
    file_text = "\n\n".join(event["output"] for event in events if event["name"] == "read_file")
    evidence = f"{handoff}\n\nRetrieved source text\n{source_text[:14500]}\n\nFiles already read\n{file_text[-4000:]}"
    fund = state.get("fund_proposal") is True
    if fund and state["use_web_sources"] and not source_text:
        evidence += "\n\nThe public lookup produced no verified source text. Disclose this limit beside the illustrative inputs."
    note = ""
    structured = True
    for _ in range(DRAFT_WRITE_ATTEMPTS):
        if orch._stopped(room_id):
            return None
        files = _draft_files(task, events, previous, fund_proposal=fund)
        if files:
            if fund:
                instruction = (
                    f"The proposal is saved at {files[0]['path']}. "
                    "Finish any missing sections in this file, then reply with the saved path."
                )
            else:
                instruction = "Reply with the saved paths once all requested versions are ready. Save any remaining sections if needed."
            schema = ""
        elif writers:
            instruction = (
                "Save the complete report and requested channel versions now, using the retrieved source text. "
                "Return a complete JSON write action with the actual file content. "
                "Keep the copy concise and cite the specific sources. For longer files, write in sections and then append. "
                "Ask a concrete question if essential evidence is still missing."
            )
            if fund:
                instruction = (
                    "Save the complete simulated proposal now, including the plain-language introduction and the "
                    "risk disclosures. Return a complete JSON file-writing action with the full text. "
                    "Use supported evidence and explicitly label illustrative inputs."
                )
            schema = json.dumps({"type": "tool", "name": writers[0],
                                 "args": {"path": "reports/report.md", "content": "Full Markdown content"}})
        else:
            break
        action = _ask_model(room_id, task.assignee, f"{context}\n{instruction}{note}", task_id=task.id,
                            tools=writers, evidence=evidence, schema=schema, json_response=structured,
                            recover_fund_write=fund)
        if orch._stopped(room_id):
            return None
        kind = action.get("type")
        if kind == "pause" and action.get("question"):
            _pause(room_id, task.assignee, str(action["question"]), task.id)
            return None
        if kind == "tool" and action.get("name") in writers:
            event, note = _tool(room_id, task, DRAFT, action, {}, events, fund_proposal=fund)
            if event is not None:
                events.append(event)
                orch._save(room_id, state)
            continue
        if kind == "reply" and files:
            artifacts[task.id] = files
            return {"type": "reply", "content": orch._text(action).strip() or "Saved the report for fact-checking."}
        if not orch._text(action).strip():
            structured = False
        note = "\nThe previous response saved no file. Return a complete JSON action from the listed tools."
    files = _draft_files(task, events, previous, fund_proposal=fund)
    if files:
        artifacts[task.id] = files
        return {"type": "reply", "content": "Saved the report for independent fact-checking."}
    return {"type": "incomplete", "content": "The Reporter did not save a readable report during the writing attempts."}


def _review_result(action: dict) -> dict | None:
    content = orch._text(action).strip()
    if action.get("type") == "review" and type(action.get("passed")) is bool and content:
        return {"type": "review", "passed": action["passed"], "content": content}
    if action.get("type") != "reply":
        return None
    text = content.replace("**", "").replace("__", "")
    verdict = re.match(r"^(?:verdict:[ \t]*)?(PASS|FAIL)(?:[ \t]*[:.\-—]|\r?\n)\s*(\S.*)$", text, re.I | re.S)
    if verdict:
        return {"type": "review", "passed": verdict[1].upper() == "PASS", "content": content}
    return None


def _finish_review(room_id: str, task: Task, context: str, handoff: str, paths: set[str], state: dict) -> dict | None:
    state.pop("review_retry_task", None)
    events = state["events"][task.id]
    if state.get("fund_proposal"):
        draft = _handoff_text(events, paths)
    else:
        draft = "\n\n".join(
            f'{event["path"]} (offset {event["offset"]})\n{event["output"]}'
            for event in events if event["name"] == "read_file" and event["path"] in paths
        )[:26000]
    sources = _retrieved_source_text(events)
    evidence = f"{handoff}\n\nCurrent draft as read\n{draft}\n\nSources independently opened\n{sources[:14500]}"
    instruction = (
        f"{context}\nGive the independent verdict from the current draft and the evidence already read. "
        "A passing verdict needs a concrete finding about what the evidence supports. "
        "Give a failing verdict with a specific correction if a material claim or requested output is unsupported."
    )
    schema = '{"type":"review","passed":true,"content":"Concrete fact-check finding"}'
    for attempt in range(CHECK_VERDICT_ATTEMPTS):
        if orch._stopped(room_id):
            return None
        prompt = instruction
        if attempt:
            prompt += "\nReturn a review action, or start your reply with PASS: or FAIL: followed by the reason."
        action = _ask_model(room_id, task.assignee, prompt, task_id=task.id, evidence=evidence,
                            schema=schema if attempt == 0 else "", json_response=attempt == 0)
        if orch._stopped(room_id):
            return None
        verdict = _review_result(action)
        if verdict is not None:
            return verdict
        if action.get("type") == "pause" and action.get("question"):
            orch._save(room_id, state)
            _pause(room_id, task.assignee, str(action["question"]), task.id)
            return None
    state["review_retry_task"] = task.id
    orch._save(room_id, state)
    review_name = "risk review" if state.get("fund_proposal") else "fact-check"
    _pause(room_id, task.assignee,
           f"The draft and source evidence are saved. Reply retry to continue this {review_name}, or stop to end the task.",
           task.id)
    return None


def _requested_url(room_id: str) -> str:
    request = next((message.content for message in reversed(list_messages(room_id))
                    if message.sender.kind == "human" and message.kind != "answer"), "")
    link = re.search(r'https?://[^\s<>{}\[\]"\x60]+', request, re.I)
    return link[0].rstrip(").,;") if link else ""


def _first_lookup(room_id: str, query: str, tools: tuple[str, ...], source_url: str = "") -> dict | None:
    link = _requested_url(room_id) or source_url
    if link and "fetch_url" in tools:
        return {"type": "tool", "name": "fetch_url", "args": {"url": link}}
    if query and "search" in tools:
        return {"type": "tool", "name": "search", "args": {"query": query}}
    return None


def _result_to_open(events: list[dict], topic: set[str] | None = None) -> str:
    last_lookup = next((event for event in reversed(events) if event["name"] in {"search", "fetch_url"}), None)
    links = web_sources.discovery_links(last_lookup["output"]) if last_lookup else []
    if not links:
        return ""

    opened = set()
    for event in events:
        if event["name"] == "fetch_url":
            opened.add(str(json.loads(event["key"][1]).get("url", "")).strip().split("#", 1)[0])
            if event["output"].startswith("Source: "):
                opened.add(event["output"].splitlines()[0].removeprefix("Source: ").split("#", 1)[0])
    last_search = next((event for event in reversed(events) if event["name"] == "search"), None)
    query = str(json.loads(last_search["key"][1]).get("query", "")) if last_search else ""
    terms = topic or _topic_words(query)
    candidates = [(title, url) for title, url in links if url.split("#", 1)[0] not in opened]
    ranked = ((_topic_score(terms, f"{title} {url}"), url) for title, url in candidates)
    score, url = max(ranked, key=lambda result: result[0], default=(0, ""))
    return url if not topic or score else ""


def _run_stage(room_id: str, dispatcher: TaskDispatcher, task: Task, stage_id: str, state: dict) -> dict | None:
    artifacts = state["stage_artifacts"]
    events = state["events"].setdefault(task.id, [])
    fund = state.get("fund_proposal") is True
    fund_review = fund and stage_id == CHECK
    inputs = dispatcher.inputs_for(task.id)
    if stage_id == EDIT:
        inputs += dispatcher.inputs_for(inputs[0].id)
    paths: set[str] = set()
    handoff = prepare_stage_inputs(room_id, task, inputs, artifacts, received_paths=paths)
    if fund_review:
        source_text = _retrieved_source_text(state["events"].get(inputs[0].id, []))
        handoff += "\n\nPublic source text retrieved by the Research Analyst\n"
        handoff += source_text[:14500] or "No public source text was verified by the Analyst."
    if stage_id != DRAFT and not paths:
        return {"type": "incomplete", "content": "The current report was unavailable for independent checking or delivery."}
    if dispatcher.stage_for(task.id).reuse_delivery:
        handoff += "\n" + prepare_previous_delivery_inputs(room_id, task)
    expected_paths = {os.path.normcase(os.path.normpath(path)): path for path in paths}
    web = state["use_web_sources"] and (stage_id == DRAFT if fund else stage_id != EDIT)
    allowed = {"read_file"}
    if stage_id == DRAFT:
        allowed.update(("list_files", "write_file", "append_file"))
    if web:
        allowed.update(("search", "fetch_url"))
    tools = tuple(name for name in load_profile(task.assignee).tools if name in allowed)
    if (stage_id == EDIT or fund_review) and "read_file" in tools:
        _read_handoff(room_id, task, stage_id, expected_paths, events)
        orch._save(room_id, state)
    if fund_review and _read_all(events, paths):
        return _finish_review(room_id, task, task.goal, handoff, paths, state)
    topic = _draft_source_terms(state) if stage_id == DRAFT else set()
    newsroom_research = stage_id == DRAFT and web and not fund
    first_lookup = None
    if stage_id == DRAFT and web:
        query = state.get("search_query") or dispatcher.snapshot().parent.goal
        first_lookup = _first_lookup(room_id, query, tools, state.get("source_url", "") if not fund else "")
        if newsroom_research and not events and first_lookup and first_lookup["name"] == "fetch_url":
            event, _ = _tool(room_id, task, DRAFT, first_lookup, expected_paths, events)
            if event is not None:
                events.append(event)
                orch._save(room_id, state)
    context = f"{task.goal}\nLocal date for relative dates: {date.today().isoformat()}."
    if stage_id == DRAFT and state.get("revision"):
        names = ", ".join(entry["path"] for entry in artifacts.get(task.id, []))
        findings = "Risk review findings" if fund else "Fact-check findings"
        context += f"\nRevise these draft files: {names}\n{findings}: {state['revision']}"
        if fund:
            context += (
                "\nApply the requested corrections to the saved proposal and keep the complete client introduction. "
                "Reconcile the final figures and remove working notes before saving."
            )
            previous_text = "\n\n".join(entry["content"] for entry in artifacts.get(task.id, []) if "content" in entry)
            if previous_text:
                handoff += "\n\nProposal to revise\n" + previous_text[:12000]
    draft_context = context
    if web:
        if stage_id == CHECK:
            context += "\nOpen the specific pages cited in the current draft. Use search when a citation needs corroboration or an accessible copy."
        else:
            context += (
                "\nOpen relevant search results and follow specific links from any index. If results are off-topic, "
                "try a focused query or open a known official publication or research index. "
                "Use the listed lookup tools for these retries before asking the requester for a source."
            )
    if stage_id == EDIT:
        context += "\nUse the current handoff text provided below and return the final handoff note."
    elif stage_id == CHECK:
        context += "\nRead the current handoff, following the displayed offsets until each file is complete."
    note = ""
    structured = True
    for step in range(LIMITS[stage_id]):
        if orch._stopped(room_id):
            return None
        sources_ready = not web or _source_ready(events, topic)
        next_url = _result_to_open(events, topic) if stage_id == DRAFT and not sources_ready and "fetch_url" in tools else ""
        lookup_attempted = any(event["name"] in {"search", "fetch_url"} for event in events)
        if fund and lookup_attempted and not next_url:
            sources_ready = True
        if stage_id == DRAFT and sources_ready and step >= LIMITS[DRAFT] - 3:
            return _finish_draft(room_id, task, draft_context, tools, handoff, state)
        read = _read_all(events, paths)
        can_finish_review = stage_id == CHECK and read and sources_ready
        if can_finish_review and (step >= LIMITS[CHECK] - 2 or state.get("review_retry_task") == task.id):
            return _finish_review(room_id, task, task.goal, handoff, paths, state)
        prompt = context + note
        available = (
            tuple(name for name in tools if name not in {"write_file", "append_file"})
            if newsroom_research and not sources_ready else tools
        )
        fallback = None
        if next_url:
            prompt += (
                "\nOpen a relevant link from the current results with fetch_url. "
                "If it is a homepage or an index, follow a specific source link from it."
            )
            available = ("fetch_url",)
            fallback = {"type": "tool", "name": "fetch_url", "args": {"url": next_url}}
        elif first_lookup and not lookup_attempted:
            prompt += "\nBegin with a concrete search or fetch_url tool action."
            fallback = first_lookup
        elif fund and stage_id == DRAFT and sources_ready:
            prompt += (
                "\nSave the full simulated proposal once its assumptions and rationale are clear. "
                "Describe what the public lookup verified and what remains illustrative."
            )
            saved_proposal = _proposal_path(events)
            if saved_proposal:
                prompt += f"\nKeep the proposal and its client introduction in {saved_proposal}."
        elif stage_id == DRAFT and web and sources_ready:
            prompt += "\nUse a retrieved article for the draft once it covers the requested story. Open more pages for essential missing evidence."
        elif can_finish_review:
            prompt += "\nRecord your verdict now if the current draft and source evidence are sufficient."
        if fund and stage_id == EDIT:
            evidence = _handoff_text(events, paths)
        else:
            evidence = "\n\n".join(f'{event["name"]} {event["path"]}\n{event["output"]}' for event in events)[-14500:]
        action = _ask_model(room_id, task.assignee, prompt, task_id=task.id,
                            tools=available, evidence=handoff + "\n" + evidence, json_response=structured,
                            recover_fund_write=fund and stage_id == DRAFT)
        if orch._stopped(room_id):
            return None
        kind = action.get("type")
        if kind == "reply" and not orch._text(action).strip():
            structured = False
        if kind == "pause" and action.get("question"):
            orch._save(room_id, state)
            _pause(room_id, task.assignee, str(action["question"]), task.id)
            return None
        if fallback and (kind != "tool" or action.get("name") not in available):
            action = fallback
            kind = "tool"
        if kind == "tool":
            if action.get("name") not in available:
                if can_finish_review:
                    return _finish_review(room_id, task, task.goal, handoff, paths, state)
                note = "\nUse a listed tool or record the required verdict."
                continue
            event, note = _tool(room_id, task, stage_id, action, expected_paths, events, fund_proposal=fund)
            if event is None and fallback and action != fallback:
                event, note = _tool(room_id, task, stage_id, fallback, expected_paths, events, fund_proposal=fund)
            if event is not None:
                events.append(event)
                orch._save(room_id, state)
            elif can_finish_review:
                return _finish_review(room_id, task, task.goal, handoff, paths, state)
            continue
        result = orch._text(action).strip()
        if stage_id == CHECK and read:
            verdict = _review_result(action)
            if verdict and (sources_ready or not verdict["passed"]):
                return verdict
            if can_finish_review:
                return _finish_review(room_id, task, task.goal, handoff, paths, state)
        if stage_id == EDIT and kind == "reply" and read and result:
            return {"type": "reply", "content": result}
        if stage_id == DRAFT and kind == "reply" and sources_ready:
            files = _draft_files(task, events, artifacts.get(task.id, []), fund_proposal=fund)
            if files:
                artifacts[task.id] = files
                return {"type": "reply", "content": result or "Saved the report for independent fact-checking."}
            return _finish_draft(room_id, task, draft_context, tools, handoff, state)
        note = "\nFinish the required source and file checks before reporting the result."
    if stage_id == DRAFT and (
        not web or _source_ready(events, topic) or (fund and any(event["name"] in {"search", "fetch_url"} for event in events))
    ):
        return _finish_draft(room_id, task, draft_context, tools, handoff, state)
    if stage_id == CHECK and _read_all(events, paths) and (not web or _source_ready(events)):
        return _finish_review(room_id, task, task.goal, handoff, paths, state)
    if stage_id == EDIT and _read_all(events, paths):
        return {"type": "reply", "content": "The checked report is ready for delivery."}
    if stage_id == DRAFT and web and not _source_ready(events, topic):
        reason = ("The Reporter did not run a valid source lookup."
                  if not any(event["name"] in {"search", "fetch_url"} for event in events)
                  else "The sources opened by the Reporter did not provide usable page text for this topic.")
        return {"type": "incomplete", "content": reason}
    if fund_review:
        return {"type": "incomplete", "content": "Risk review could not read the complete current proposal."}
    return {"type": "incomplete", "content": {
        DRAFT: "No report was saved by the Reporter.",
        CHECK: "Fact-checking ended without a completed verdict on the current report.",
        EDIT: "The Editor did not finish reading the checked report.",
    }[stage_id]}


def _tool(room_id: str, task: Task, stage_id: str, action: dict, paths: dict[str, str],
          events: list[dict], *, fund_proposal: bool = False) -> tuple[dict | None, str]:
    name = action["name"]
    args = action.get("args")
    if not isinstance(args, dict):
        return None, "\nFill in the tool arguments."
    if name in {"search", "fetch_url"}:
        argument = "query" if name == "search" else "url"
        value = args.get(argument)
        if not isinstance(value, str) or not value.strip():
            return None, f"\nProvide a non-empty {argument} for {name}."
    path = str(args.get("path", ""))
    if fund_proposal and stage_id == DRAFT and name in {"write_file", "append_file"}:
        proposal = _artifact_path(path)
        if proposal is None:
            return None, "\nSave the proposal to a regular file in your workspace."
        current = _proposal_path(events)
        if current and os.path.normcase(current) != os.path.normcase(proposal):
            return None, f"\nContinue the current proposal at {current}. Put the remaining sections in that file."
    if name == "read_file" and stage_id != DRAFT:
        path = paths.get(os.path.normcase(os.path.normpath(path)), "")
        if not path:
            return None, "\nUse the exact file path in the current stage handoff."
        args = {**args, "path": path}
    key = [name, json.dumps(args, sort_keys=True)]
    if name not in {"write_file", "append_file"} and any(event["key"] == key for event in events):
        return None, "\nUse the result already returned or continue at the next displayed offset."
    if name == "search":
        output = web_sources.search(str(args.get("query", "")))
    elif name == "fetch_url":
        output = web_sources.fetch(str(args.get("url", "")))
    else:
        output = orch.run_tool(task.assignee, name, args)
    try:
        record_tool_result(room_id, task.id, task.assignee, name, output)
    except (OSError, ValueError):
        pass
    orch._emit(room_id, orch._member(room_id, task.assignee), "tool_result", output[:500], task.id)
    saved = ((name == "write_file" and output == f"Wrote {path}")
             or (name == "append_file" and output == f"Appended to {path}"))
    offset = args.get("offset", 0)
    if isinstance(offset, str) and offset.isdecimal():
        offset = int(offset)
    return {"name": name, "path": path, "offset": offset, "output": output, "key": key, "saved": saved}, ""
