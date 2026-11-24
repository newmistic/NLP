"""Run the supplied classroom example with a human and the shared provider."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import llm
from src.agents import load_profile
from src.evaluation import EvaluationError, load_reports
from src.models import CONTENT_LIMIT, Member, Message
from src.sandbox import set_agent_root
from src.scenario_skills import SkillCatalog, SkillConfigError
from src.session import api, store
from src.memory import memory_changes
from scripts.memory_trace import access_summary, trace_memory_access


@dataclass(frozen=True)
class ExampleLayout:
    folder: str
    roster: tuple[str, ...]
    slide_tasks: tuple[int, ...] = ()


SCENARIOS = {
    "software": ExampleLayout("scenario_1_software_engineering", api.SOFTWARE),
    "newsroom": ExampleLayout("scenario_2_newsroom", api.NEWSROOM),
    "fund": ExampleLayout("scenario_3_securities_fund", api.FUND, slide_tasks=(2,)),
}
FILES = ("01_role_initialization.md", "02_task_1.md", "03_task_2.md")
MAX_MARKDOWN_BYTES = 64 * 1024
_TEXT_BLOCK = r"^```text[ \t]*\n(.*?)\n```[ \t]*$"


class MaterialsError(ValueError):
    """The supplied test materials do not match the registered scene roles."""


@dataclass(frozen=True)
class CaseTask:
    title: str
    text: str
    verify_slides: bool = False


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    agents: tuple[Member, ...]
    tasks: tuple[CaseTask, CaseTask]


def _scenario_key(folder: str) -> str | None:
    return next((key for key, layout in SCENARIOS.items()
                 if re.fullmatch(re.escape(layout.folder) + r"(?: \d+)?", folder)), None)


def _decode(data: bytes, filename: str) -> str:
    if len(data) > MAX_MARKDOWN_BYTES:
        raise MaterialsError(f"Midtest material is too large: {filename}")
    try:
        return data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError as exc:
        raise MaterialsError(f"Midtest material is not UTF-8: {filename}") from exc


def _read_materials(source: Path) -> dict[tuple[str, str], str]:
    documents: dict[tuple[str, str], str] = {}

    def add(key: str, name: str, data: bytes) -> None:
        if (key, name) in documents:
            raise MaterialsError(f"Duplicate midtest material: {key}/{name}")
        documents[key, name] = _decode(data, name)

    if source.is_dir():
        for folder in source.iterdir():
            key = _scenario_key(folder.name)
            if key is None or not folder.is_dir() or folder.resolve().parent != source.resolve():
                continue
            for name in FILES:
                document = folder / name
                if document.is_file() and document.resolve().parent == folder.resolve():
                    with document.open("rb") as stream:
                        add(key, name, stream.read(MAX_MARKDOWN_BYTES + 1))
    else:
        with ZipFile(source) as archive:
            for entry in archive.infolist():
                parts = PurePosixPath(entry.filename).parts
                if (len(parts) < 2 or parts[-1] not in FILES or "__MACOSX" in parts
                        or any(part.startswith(".") for part in parts)):
                    continue
                key = _scenario_key(parts[-2])
                if key is None:
                    continue
                if entry.file_size > MAX_MARKDOWN_BYTES:
                    raise MaterialsError(f"Midtest material is too large: {entry.filename}")
                with archive.open(entry) as stream:
                    add(key, parts[-1], stream.read(MAX_MARKDOWN_BYTES + 1))
    return documents


def _heading(document: str) -> str:
    title = re.search(r"^# (.+)$", document, re.MULTILINE)
    if title is None:
        raise MaterialsError("Midtest Markdown needs a level-one title")
    return title.group(1).strip()


def _read_scenario(key: str, documents: dict[tuple[str, str], str]) -> Scenario:
    layout = SCENARIOS[key]
    try:
        roles, first, second = (documents[key, name] for name in FILES)
    except KeyError as exc:
        raise MaterialsError(f"Missing midtest material: {'/'.join(exc.args[0])}") from exc
    roster = re.findall(r"^\|\s*`([a-z_]+)`\s*\|\s*([^|\n]+)\|\s*$", roles, re.MULTILINE)
    headings = list(re.finditer(r"^## (.+?) \(([a-z_]+)\)[ \t]*$", roles, re.MULTILINE))
    if tuple(f"agent:{agent_id}" for agent_id, _ in roster) != layout.roster:
        raise MaterialsError(f"Teacher roster does not match the Session roster for {key}")
    if tuple(item.group(2) for item in headings) != tuple(agent_id for agent_id, _ in roster):
        raise MaterialsError(f"Expected one teacher prompt per role in {key}")
    agents = []
    for index, (agent_id, name) in enumerate(roster):
        begin = headings[index].end()
        end = headings[index + 1].start() if index + 1 < len(headings) else len(roles)
        blocks = re.findall(_TEXT_BLOCK, roles[begin:end], re.MULTILINE | re.DOTALL)
        shared = load_profile(f"agent:{agent_id}")
        shared_name, shared_body = shared.name, shared.body
        if not shared_name and shared_body.startswith("\ufeff# "):
            first_line, _, shared_body = shared_body.partition("\n")
            shared_name = first_line.removeprefix("\ufeff# ").strip()
        if (len(blocks) != 1 or name.strip() != shared_name or headings[index].group(1) != shared_name
                or " ".join(blocks[0].split()) != " ".join(shared_body.split())):
            raise MaterialsError(f"Teacher identity does not match the shared profile for {agent_id}")
        agents.append(Member(shared.id, "agent", shared_name))

    def read_task(document: str, number: int) -> CaseTask:
        blocks = re.findall(_TEXT_BLOCK, document, re.MULTILINE | re.DOTALL)
        if len(blocks) != 1 or not blocks[0].strip() or len(blocks[0]) > CONTENT_LIMIT:
            raise MaterialsError(f"Expected one non-empty task that fits Session in {key}")
        return CaseTask(_heading(document), blocks[0], verify_slides=number in layout.slide_tasks)

    return Scenario(key, _heading(roles), tuple(agents), (read_task(first, 1), read_task(second, 2)))


def load_scenarios(source: Path, selected: str = "all") -> tuple[Scenario, ...]:
    """Read the original task text and validate it against the shared roster."""
    if selected != "all" and selected not in SCENARIOS:
        raise MaterialsError(f"Unknown midtest scenario: {selected}")
    documents = _read_materials(source)
    return tuple(_read_scenario(key, documents) for key in (SCENARIOS if selected == "all" else (selected,)))


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    store._replace(temporary, path)


def _matching_report(directory: Path, request: Message) -> dict | None:
    if not directory.is_dir():
        return None
    return next((report for report in load_reports(directory)
                 if (report["room_id"] == request.room_id and report["request_id"] == request.id
                     and report["assigned_at"] == request.created_at)), None)


def _snapshot_outputs(
    run_root: Path, scenario: Scenario, index: int, room_id: str, parent_id: str, credential: str,
) -> list[dict] | None:
    from src.stage_handoffs import delivery_manifest

    manifest = delivery_manifest(room_id, parent_id)
    if not manifest:
        return None
    members = {agent.id for agent in scenario.agents}
    snapshots = []
    for stage_number, (task_id, files) in enumerate(manifest.get("artifacts", {}).items(), start=1):
        for artifact in files:
            owner, name = artifact["agent_id"], artifact["path"]
            if owner not in members:
                continue
            if credential and credential in name:
                snapshots.append({"task_id": task_id, "agent_id": owner,
                                  "unavailable": "Artifact path contains a configured credential"})
                continue
            relative = PurePosixPath(name)
            windows = PureWindowsPath(name)
            if relative.is_absolute() or windows.drive or "\\" in name or ".." in relative.parts or not relative.name:
                continue
            record = {"task_id": task_id, "agent_id": owner, "path": name}
            content = artifact.get("content")
            if not isinstance(content, str):
                snapshots.append({**record, "unavailable": artifact.get("unavailable", "No saved bytes")})
                continue
            if credential and credential in content:
                snapshots.append({**record, "unavailable": "Snapshot contains a configured credential"})
                continue
            body = content.encode("utf-8")
            digest = hashlib.sha256(body).hexdigest()
            if digest != artifact.get("sha256") or len(body) != artifact.get("size_bytes"):
                snapshots.append({**record, "unavailable": "Snapshot digests do not match"})
                continue
            stage_root = run_root / scenario.id / "artifacts" / f"task_{index}" / f"stage_{stage_number}"
            destination = stage_root / Path(*relative.parts)
            if not destination.resolve().is_relative_to(stage_root.resolve()):
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(body)
            snapshots.append({**record, "size_bytes": len(body), "sha256": digest,
                              "snapshot": destination.relative_to(run_root).as_posix()})
    return snapshots


def _html_checks(run_root: Path, snapshots: list[dict] | None) -> dict:
    from src.slide_validation import verify_html_slides

    files = [record["snapshot"] for record in (snapshots or ())
             if record.get("snapshot") and Path(record["path"]).suffix.lower() == ".html"]
    if not files:
        if snapshots is not None and all(record.get("snapshot") for record in snapshots):
            return {"status": "failed", "reason": "The approved delivery contains no HTML file", "candidates": []}
        return {"status": "unverified", "reason": "No approved HTML snapshot was available", "candidates": []}
    candidates = [{"path": name, **verify_html_slides(run_root / name)} for name in files]
    states = {item["status"] for item in candidates}
    status = "passed" if "passed" in states else "unverified" if "unverified" in states else "failed"
    return {"status": status, "candidates": candidates}


def _room_evidence(run_root: Path, scenario: Scenario, index: int, request: Message, result: dict,
                   credential: str = "") -> dict:
    """Record finish, wait, and written files when the long evaluation report is absent."""
    room = api.get_room(request.room_id)
    parents = [task for task in api.list_tasks(request.room_id) if task.parent_id is None]
    messages = api.list_messages(request.room_id)
    begin = next(i for i, message in enumerate(messages) if message.id == request.id)
    scoped = []
    for message in messages[begin + 1:]:
        if message.sender.kind == "human" and message.kind == "task":
            break
        scoped.append(message)
    task_refs = {message.task_id for message in scoped}
    parent = next((task for task in parents if task.id in task_refs), None)
    waiting = room.pause is not None and "Deliver" in (room.pause.question or "")
    if parent is None or (waiting and parent.status != "done"):
        result["workflow_status"] = "awaiting_delivery" if waiting else result["workflow_status"]
        if parent is None and room.status == "stopped":
            result.update(workflow_status="failed", workflow_success=False)
        return result
    if parent.status != "done":
        result["workflow_status"] = parent.status
        result["workflow_success"] = False
        return result
    artifacts = _snapshot_outputs(run_root, scenario, index, request.room_id, parent.id, credential) or []
    report_path = run_root / "evaluations" / request.room_id / f"live_{index}.json"
    _write_json(report_path, {
        "request_id": request.id,
        "room_id": request.room_id,
        "parent_id": parent.id,
        "status": "done",
        "overall_success": True,
    })
    result.update(
        workflow_status="done",
        workflow_success=True,
        workflow_report=report_path.relative_to(run_root).as_posix(),
        artifacts=artifacts,
    )
    return result


def _task_evidence(run_root: Path, scenario: Scenario, index: int, request: Message, credential: str) -> dict:
    directory = run_root / "evaluations"
    task = scenario.tasks[index - 1]
    result = {"task_number": index, "title": task.title, "request_id": request.id,
              "workflow_status": "unrecorded", "workflow_success": None, "artifacts": [],
              "quality_status": "unverified"}
    result['guided_mode'] = os.environ.get('NLP_GUIDED_DEMO') == '1'
    try:
        report = _matching_report(directory, request)
    except EvaluationError as exc:
        result["workflow_report_error"] = str(exc)
        return result
    if report is None:
        result = _room_evidence(run_root, scenario, index, request, result, credential)
        if task.verify_slides:
            snapshots = result["artifacts"] if result["workflow_success"] is True else None
            result["independent_checks"] = {"html_slides": _html_checks(run_root, snapshots)}
        return result
    report_path = directory / request.room_id / f"{report['run_id']}.json"
    skill_id = report["skill_id"]
    result.update(workflow_status=report["status"], workflow_success=report["overall_success"],
                  workflow_report=report_path.relative_to(run_root).as_posix(), skill_id=skill_id)
    snapshots = None
    if report["overall_success"] is True:
        try:
            snapshots = _snapshot_outputs(
                run_root, scenario, index, request.room_id, report["parent_id"], credential,
            )
            result["artifacts"] = snapshots or []
        except OSError as exc:
            result["artifact_export_error"] = str(exc)
    verify_slides = task.verify_slides
    if not verify_slides and skill_id is not None:
        try:
            verify_slides = SkillCatalog.from_directory().select(skill_id).output_kind == "html_slides"
        except SkillConfigError as exc:
            result["independent_check_setup_error"] = str(exc)
    if verify_slides:
        result["independent_checks"] = {"html_slides": _html_checks(run_root, snapshots)}
    return result


def _redact(text: str, credential: str) -> str:
    return text.replace(credential, "[credential removed]") if credential else text


def _show_messages(room_id: str, shown: int, credential: str) -> int:
    messages = api.list_messages(room_id)
    for message in messages[shown:]:
        print(_redact(f"[{message.kind}] {message.sender.name}: {message.content}", credential))
    return len(messages)


def run_scenario(scenario: Scenario, run_root: Path, human: Member, *, credential: str = "",
                 preferences: str = "") -> list[dict]:
    """Run two requests in one Session room without automatic answers."""
    from src import orchestrator

    room = api.create_room("group", scenario.title, [human, *scenario.agents], f"plan:{scenario.id}")
    evidence_path = run_root / scenario.id / "evidence.json"
    tasks: list[dict] = []
    shown = 0
    for index, task in enumerate(scenario.tasks, start=1):
        if preferences.strip():
            api.post_message(room.id, human, "chat", preferences)
        before = {(agent.id, row["id"], row["version"]) for agent in scenario.agents
                  for row in memory_changes(agent.id)}
        print(f"\n{task.title}")
        request = api.post_message(room.id, human, "task", task.text)
        try:
            orchestrator.handle_turn(room.id)
            shown = _show_messages(room.id, shown, credential)
            while (pause := api.get_room(room.id).pause) is not None:
                print(_redact(f"{pause.asked_by} is waiting: {pause.question}", credential))
                response = input("Your answer: ")
                api.resume_room(room.id, human.id, response)
                orchestrator.handle_turn(room.id)
                shown = _show_messages(room.id, shown, credential)
        finally:
            tasks.append(_task_evidence(run_root, scenario, index, request, credential))
            tasks[-1]["memory_changes"] = [
                {"agent_id": agent.id, **row} for agent in scenario.agents
                for row in memory_changes(agent.id)
                if (agent.id, row["id"], row["version"]) not in before
            ]
            tasks[-1]["memory_access"] = access_summary(
                run_root / "memory_access.jsonl", room.id, request.id,
            )
            dialogue = [message.to_dict() for message in api.list_messages(room.id)]
            for message in dialogue:
                message["content"] = _redact(message["content"], credential)
            _write_json(evidence_path, {"schema_version": 1, "scenario": scenario.id, "room_id": room.id,
                        "members": [member.to_dict() for member in room.members], "tasks": tasks,
                        "dialogue": dialogue})
    return tasks


def _configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, 'reconfigure', None)
        if reconfigure is not None:
            reconfigure(encoding='utf-8', errors='replace')


def main(argv: list[str] | None = None) -> int:
    _configure_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("materials", type=Path, help="teacher's ZIP or extracted materials folder")
    parser.add_argument("--scenario", choices=("all", *SCENARIOS), default="all")
    parser.add_argument("--check-materials", action="store_true", help="check the example files and list role tools offline")
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "results" / "midtest")
    parser.add_argument("--preferences", type=Path, help="JSON mapping scenario IDs to user-confirmed preferences")
    parser.add_argument('--guided', action='store_true', help='offer human feedback and retry after a failed work stage; retain the failed attempt')
    args = parser.parse_args(argv)
    if args.guided:
        os.environ['NLP_GUIDED_DEMO'] = '1'
    try:
        scenarios = load_scenarios(args.materials, args.scenario)
        preferences = json.loads(args.preferences.read_text(encoding="utf-8")) if args.preferences else {}
        if (not isinstance(preferences, dict) or any(key not in SCENARIOS or not isinstance(value, str)
                or not value.strip() or len(value) > CONTENT_LIMIT for key, value in preferences.items())):
            raise ValueError("Preferences must map scenario IDs to non-empty bounded text")
    except (OSError, ValueError, BadZipFile) as exc:
        parser.exit(2, f"Materials error: {exc}\n")
    for scenario in scenarios:
        print(f"{scenario.id}: {len(scenario.tasks)} tasks")
        capabilities = [load_profile(agent.id).tools for agent in scenario.agents]
        for agent, tools in zip(scenario.agents, capabilities):
            print(f"  {agent.name} [{agent.id}] tools: {', '.join(tools) or 'none'}")
        if not any(capabilities):
            print("  These roles need tool permissions to verify criteria that require tools.")
    if args.check_materials:
        return 0
    if llm._override is not None:
        parser.exit(2, "Live midtest cannot use a model override\n")
    try:
        provider, credential, _, _ = llm._active()
    except llm.LLMError as exc:
        parser.exit(2, f"Configuration error: {exc}\n")
    run_root = args.root.resolve() / f"run_{uuid4().hex[:12]}"
    run_root.mkdir(parents=True)
    print(f"Provider {provider}. Run directory {run_root}")
    print("Dialogue, workflow records and delivered evidence will be saved here.")
    store.set_data_root(run_root / "rooms")
    set_agent_root(run_root / "agents")
    results = []
    try:
        human = Member(api.DEFAULT_HUMAN_ID, "human", "Midtest requester")
        with trace_memory_access(run_root / "memory_access.jsonl"):
            for scenario in scenarios:
                results.extend(run_scenario(scenario, run_root, human, credential=credential,
                                            preferences=preferences.get(scenario.id, "")))
    except (EOFError, KeyboardInterrupt):
        print("Stopped awaiting human input. The partial dialogue is in the run directory.")
        return 1
    finally:
        store.set_data_root(None)
        set_agent_root(None)
    print("Run complete. The evidence files contain workflow results and any independent checks.")
    failed_checks = any(check["status"] != "passed" for result in results
                        for check in result.get("independent_checks", {}).values())
    return 0 if all(result["workflow_success"] is True for result in results) and not failed_checks else 1


if __name__ == "__main__":
    raise SystemExit(main())
