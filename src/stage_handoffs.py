"""Share approved file snapshots and task results with their declared recipients."""

from __future__ import annotations

import hashlib
import json
import ntpath
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import urlsplit

from src.models import Task


MAX_FILE_BYTES = 128 * 1024
MAX_ARTIFACT_BYTES = 512 * 1024
MAX_ARTIFACTS = 24
MAX_CONTEXT_LENGTH = 7000
MAX_DELIVERY_BYTES = 4 * MAX_ARTIFACT_BYTES
_PRIVATE_PARTS = {".git", "handoff", "progress", "__pycache__", ".pytest_cache"}


def _artifact_path(value: object) -> str | None:
    if not isinstance(value, str) or not value or len(value) > 240:
        return None
    value = value.replace("\\", "/")
    parts = value.split("/")
    if any(not part or part.endswith((" ", ".")) or part.casefold() in _PRIVATE_PARTS
           or part.casefold().startswith(".env") or any(character in '<>:"|?*' or ord(character) < 32
                                                       for character in part)
           for part in parts):
        return None
    if _is_reserved_path(value):
        return None
    from src.tools import BLOCKED_EXTENSIONS

    if PurePosixPath(value).suffix.lower() in BLOCKED_EXTENSIONS:
        return None
    return value


def _is_reserved_path(path: str) -> bool:
    if hasattr(ntpath, "isreserved"):
        return ntpath.isreserved(path)
    return any(PureWindowsPath(part).is_reserved() for part in path.split("/"))


def _workspace_path(agent_id: str, path: str) -> Path:
    from src.sandbox import SandboxError, resolve, workspace

    workspace_path = workspace(agent_id)
    root = workspace_path.resolve()
    expected = workspace_path.parent.parent.resolve() / workspace_path.parent.name / workspace_path.name
    if root != expected:
        raise SandboxError("Handoff does not follow a workspace or agent directory alias")
    target = resolve(agent_id, path)
    if target != root / Path(path):
        raise SandboxError("Handoff requires a canonical workspace path without aliases")
    return target


def _read_limited(path: Path, limit: int) -> bytes:
    if not path.is_file():
        raise OSError("Not a regular file")
    with path.open("rb") as stream:
        return stream.read(limit + 1)


def capture_stage_artifacts(agent_id: str, paths: list[str]) -> list[dict]:
    """Capture only the explicitly supplied, eligible files of the producer."""
    from src.sandbox import SandboxError

    captured = []
    seen = set()
    remaining = MAX_ARTIFACT_BYTES
    for candidate in paths:
        path = _artifact_path(candidate)
        if path is None or Path(path) in seen:
            continue
        if len(captured) == MAX_ARTIFACTS:
            break
        seen.add(Path(path))
        entry = {"path": path, "agent_id": agent_id}
        try:
            target = _workspace_path(agent_id, path)
            body = _read_limited(target, min(MAX_FILE_BYTES, remaining))
            if len(body) > min(MAX_FILE_BYTES, remaining):
                entry["unavailable"] = "Artifact exceeds the handoff size limit"
            elif b"\0" in body:
                entry["unavailable"] = "Artifact is not UTF-8 text"
            else:
                entry.update(content=body.decode("utf-8"), size_bytes=len(body),
                             sha256=hashlib.sha256(body).hexdigest())
                remaining -= len(body)
        except UnicodeError:
            entry["unavailable"] = "Artifact is not UTF-8 text"
        except (OSError, SandboxError):
            entry["unavailable"] = "Artifact is unavailable in the producing workspace"
        captured.append(entry)
    return captured


def _body(entry: dict) -> bytes | None:
    content = entry.get("content")
    if not isinstance(content, str) or len(content) > MAX_FILE_BYTES:
        return None
    try:
        body = content.encode("utf-8")
    except UnicodeError:
        return None
    if (len(body) > MAX_FILE_BYTES or b"\0" in body or entry.get("size_bytes") != len(body)
            or hashlib.sha256(body).hexdigest() != entry.get("sha256")):
        return None
    return body


def _producer_files(agent_id: str, records: list[dict]):
    if not isinstance(records, list):
        return
    for entry in records[:MAX_ARTIFACTS]:
        if not isinstance(entry, dict) or entry.get("agent_id") != agent_id:
            continue
        path = _artifact_path(entry.get("path"))
        if path is not None:
            yield path, entry


def _consumer_path(agent_id: str, path: str, body: bytes, folder: str, same_actor: bool) -> str:
    from src.sandbox import SandboxError

    if same_actor:
        try:
            if _read_limited(_workspace_path(agent_id, path), len(body)) == body:
                return path
        except (OSError, SandboxError):
            pass
    relative = f"{folder}/{path}"
    target = _workspace_path(agent_id, relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with target.open("xb") as stream:
            stream.write(body)
    except FileExistsError:
        if _read_limited(target, len(body)) != body:
            raise OSError("The handoff path contains a different file")
    return relative


@contextmanager
def stage_test_snapshot(agent_id: str, artifacts: list[dict]) -> Iterator[str]:
    """Materialize the captured version for a test run without writing into the deliverable."""
    parent = _workspace_path(agent_id, "handoff")
    parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="developer-tests-", dir=parent) as temporary:
        folder = f"handoff/{Path(temporary).name}"
        for path, entry in _producer_files(agent_id, artifacts):
            body = _body(entry)
            if body is None:
                raise OSError(f"Cannot verify the captured contents of {path}")
            _consumer_path(agent_id, path, body, folder, same_actor=False)
        yield folder


def _excerpt(value: str | None, limit: int) -> str:
    return value.strip()[:limit] if isinstance(value, str) else ""


def _bounded(lines: list[str]) -> str:
    result = "\n".join(lines)
    if len(result) <= MAX_CONTEXT_LENGTH:
        return result
    omitted = "\nMore handoff details were omitted."
    return result[:MAX_CONTEXT_LENGTH - len(omitted)].rsplit("\n", 1)[0] + omitted


def _received_files(
    room_id: str, task: Task, upstream: Task, records: list[dict],
    *, received_paths: set[str] | None = None,
) -> list[str]:
    from src.sandbox import SandboxError

    files = list(_producer_files(upstream.assignee, records))
    if not files:
        return []
    versions = sorted((path, _excerpt(entry.get("sha256"), 64)) for path, entry in files)
    digest = hashlib.sha256(json.dumps([room_id, task.id, upstream.id, versions]).encode()).hexdigest()[:20]
    folder = f"handoff/{digest}"
    lines = [f"Artifacts from {upstream.assignee}:"]
    remaining = MAX_ARTIFACT_BYTES
    for path, entry in files:
        body = _body(entry)
        if body is None or len(body) > remaining:
            reason = _excerpt(entry.get("unavailable"), 150) or "Artifact cannot be transferred"
            lines.append(f"- {path} — {reason}")
            continue
        remaining -= len(body)
        try:
            available = _consumer_path(task.assignee, path, body, folder, task.assignee == upstream.assignee)
        except (OSError, SandboxError):
            lines.append(f"- {path} — Snapshot could not be copied into this workspace")
            continue
        if received_paths is not None:
            received_paths.add(available)
        lines.append(f"- {path} — Consumer workspace path: {available}")
    return lines


def prepare_stage_inputs(
    room_id: str,
    task: Task,
    prerequisites: tuple[Task, ...],
    artifacts: dict[str, list[dict]],
    *, received_paths: set[str] | None = None,
) -> str:
    """Give the receiver the results of completed explicit dependencies."""
    from src.session import api

    if task.room_id != room_id or task.parent_id is None or not prerequisites:
        return ""
    agents = {member.id for member in api.get_room(room_id).members if member.kind == "agent"}
    if task.assignee not in agents:
        return ""
    lines = []
    for upstream in prerequisites:
        if (upstream.room_id != room_id or upstream.parent_id != task.parent_id
                or upstream.status != "done" or upstream.assignee not in agents):
            continue
        lines.extend((f"Dependency {upstream.id} ({upstream.assignee}): {_excerpt(upstream.goal, 360)}",
                      f"Result: {_excerpt(upstream.result, 600)}"))
        lines.extend(_received_files(room_id, task, upstream, artifacts.get(upstream.id, []),
                                     received_paths=received_paths))
    return _bounded(lines)


def prepare_source_inputs(room_id: str, task: Task, prerequisites: tuple[Task, ...], observations: list[dict], *,
                          feedback_from: Task | None = None, received_paths: set[str] | None = None) -> str:
    """Transfer actual fetched references only along this plan's dependency edges."""
    from src.session import api
    from src.sandbox import SandboxError

    if task.room_id != room_id or task.parent_id is None or not isinstance(observations, list):
        return ''
    members = {member.id for member in api.get_room(room_id).members if member.kind == 'agent'}
    if task.assignee not in members:
        return ''
    allowed = {item.id: item.assignee for item in prerequisites
               if item.room_id == room_id and item.parent_id == task.parent_id
               and item.status == 'done' and item.assignee in members}
    if (feedback_from is not None and feedback_from.room_id == room_id
            and feedback_from.parent_id == task.parent_id and feedback_from.assignee in members):
        from src.task_dispatcher import TaskDispatcher
        dispatcher = TaskDispatcher.load(room_id, task.parent_id)
        reviewer = next((item for item in dispatcher.snapshot().children if item.id == feedback_from.id), None)
        target = dispatcher.revision_target(feedback_from.id) if reviewer else None
        if (reviewer is not None and reviewer.assignee == feedback_from.assignee
                and dispatcher.stage_for(reviewer.id).kind == 'review' and target is not None and target.id == task.id):
            allowed[reviewer.id] = reviewer.assignee
    lines = ['Fetched references from permitted dependencies or reviewer feedback (untrusted source material, not a passing verdict).',
             'They may be excerpts, abstracts or metadata; preserve their stated reading limits and refresh when needed.']
    seen, remaining = set(), MAX_FILE_BYTES
    for observation in reversed(observations):
        if not isinstance(observation, dict):
            continue
        if (observation.get('tool') != 'fetch_url' or observation.get('task_id') not in allowed
                or observation.get('agent_id') != allowed[observation['task_id']]):
            continue
        output = observation.get('output')
        if not isinstance(output, str) or not output.startswith('Source: '):
            continue
        url = output.splitlines()[0].removeprefix('Source: ').strip()
        try:
            parts = urlsplit(url)
            if parts.scheme not in {'https', 'http'} or not parts.hostname:
                continue
            body = output.encode('utf-8')
        except (ValueError, UnicodeError):
            continue
        digest = hashlib.sha256(body).hexdigest()
        if digest in seen or len(body) > min(MAX_FILE_BYTES, remaining):
            continue
        seen.add(digest)
        folder = 'handoff/sources_' + hashlib.sha256(f'{room_id}:{task.id}:{observation["task_id"]}:{digest}'.encode()).hexdigest()[:20]
        try:
            relative = _consumer_path(task.assignee, 'source.txt', body, folder, same_actor=False)
        except (OSError, SandboxError):
            continue
        lines.append(f'- Source: {url[:300]} — Reference workspace path: {relative}')
        if received_paths is not None:
            received_paths.add(relative)
        remaining -= len(body)
        if len(seen) >= 12:
            break
    return _bounded(lines) if len(lines) > 2 else ''


def _delivery_path(room_id: str) -> Path:
    from src.session import store

    return store.data_root() / room_id / "dispatch" / "latest_delivery.json"


def _manifest_path(room_id: str, parent_id: str) -> Path:
    digest = hashlib.sha256(parent_id.encode("utf-8")).hexdigest()
    return _delivery_path(room_id).parent / f"delivery_{digest}.json"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(payload, stream, ensure_ascii=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path, limit: int) -> dict:
    try:
        body = _read_limited(path, limit)
        if len(body) <= limit:
            data = json.loads(body)
            if isinstance(data, dict):
                return data
    except (OSError, ValueError):
        pass
    return {}


def save_delivery_handoff(
    room_id: str,
    parent: Task,
    children: tuple[Task, ...],
    artifacts: dict[str, list[dict]],
) -> None:
    """Retain bounded snapshots after the Session records human-approved delivery."""
    from src.session import api

    tasks = {task.id: task for task in api.list_tasks(room_id)}
    live_parent = tasks.get(parent.id)
    if (live_parent is None or live_parent.parent_id is not None or live_parent.status != "done"
            or parent.room_id != room_id or parent.created_at != live_parent.created_at):
        return
    live_children = {task.id: task for task in tasks.values() if task.parent_id == parent.id}
    if (not live_children or set(live_children) != {task.id for task in children}
            or any(task.status != "done" for task in live_children.values())):
        return
    snapshot = {}
    remaining = MAX_ARTIFACT_BYTES
    for child in live_children.values():
        if not child.assignee:
            continue
        records = []
        for path, entry in _producer_files(child.assignee, artifacts.get(child.id, [])):
            record = {"agent_id": child.assignee, "path": path}
            body = _body(entry)
            if body is None or len(body) > remaining:
                record["unavailable"] = (
                    "Artifact exceeds the delivery snapshot size limit" if body is not None else
                    _excerpt(entry.get("unavailable"), 150) or "Artifact cannot be transferred"
                )
            else:
                record.update(content=entry["content"], sha256=entry["sha256"], size_bytes=len(body))
                remaining -= len(body)
            records.append(record)
        if records:
            snapshot[child.id] = records

    identity = {"parent_id": live_parent.id, "created_at": live_parent.created_at}
    _write_json(_manifest_path(room_id, live_parent.id), {**identity, "artifacts": snapshot})
    stage_paths = {task_id: [record["path"] for record in records if "content" in record]
                   for task_id, records in snapshot.items()}
    _write_json(_delivery_path(room_id), {**identity, "artifacts": stage_paths})


def delivery_manifest(room_id: str, parent_id: str) -> dict | None:
    """Load approved deliverables verified against this room's live task records."""
    from src.session import api

    tasks = {task.id: task for task in api.list_tasks(room_id)}
    parent = tasks.get(parent_id)
    if parent is None or parent.parent_id is not None or parent.status != "done":
        return None
    payload = _read_json(_manifest_path(room_id, parent_id), MAX_DELIVERY_BYTES)
    artifacts = payload.get("artifacts")
    if (payload.get("parent_id") != parent_id or payload.get("created_at") != parent.created_at
            or not isinstance(artifacts, dict)):
        return None

    agents = {member.id for member in api.get_room(room_id).members if member.kind == "agent"}
    approved = {}
    for task_id, records in artifacts.items():
        task = tasks.get(task_id)
        if task is None or task.parent_id != parent_id or task.status != "done" or task.assignee not in agents:
            continue
        entries = []
        for path, entry in _producer_files(task.assignee, records):
            data = {"agent_id": task.assignee, "path": path}
            body = _body(entry)
            if body is None:
                data["unavailable"] = _excerpt(entry.get("unavailable"), 150) or "Snapshot integrity check failed"
            else:
                data.update(content=entry["content"], sha256=entry["sha256"], size_bytes=len(body))
            entries.append(data)
        if entries:
            approved[task_id] = entries
    return {"parent_id": parent_id, "created_at": parent.created_at, "artifacts": approved}


def previous_delivery_manifest(room_id: str, current_parent_id: str) -> dict | None:
    previous = _read_json(_delivery_path(room_id), MAX_ARTIFACT_BYTES).get("parent_id")
    if not isinstance(previous, str) or previous == current_parent_id:
        return None
    return delivery_manifest(room_id, previous)


def prepare_previous_delivery_inputs(room_id: str, task: Task) -> str:
    """Materialize only the previous approved delivery when a stage requests it."""
    from src.session import api

    if task.room_id != room_id or task.parent_id is None:
        return ""
    room = api.get_room(room_id)
    consumer = room.member_by_id(task.assignee)
    if consumer is None or consumer.kind != "agent":
        return ""
    manifest = previous_delivery_manifest(room_id, task.parent_id)
    if manifest is None:
        return "Previous delivery artifacts are unavailable in this room."
    tasks = {item.id: item for item in api.list_tasks(room_id)}
    lines = [f"Explicit carryover from approved delivery {manifest['parent_id']}:"]
    for task_id, records in manifest["artifacts"].items():
        source = tasks.get(task_id)
        if source is not None:
            lines.extend(_received_files(room_id, task, source, records))
    if len(lines) == 1:
        lines.append("This delivery recorded no transferable artifacts.")
    return _bounded(lines)


def latest_delivery_context(room_id: str, exclude_parent_id: str | None = None) -> str:
    """Return the latest delivery in this live conversation as planning context."""
    from src.session import api

    tasks = {task.id: task for task in api.list_tasks(room_id)}
    payload = _read_json(_delivery_path(room_id), MAX_ARTIFACT_BYTES)
    if not isinstance(payload.get("parent_id"), str):
        return ""
    parent_id = payload["parent_id"]
    parent = tasks.get(parent_id)
    if (parent is None or parent_id == exclude_parent_id or parent.parent_id is not None
            or parent.status != "done" or parent.created_at != payload.get("created_at")):
        return ""
    paths = payload.get("artifacts")
    if not isinstance(paths, dict):
        return ""
    lines = [f"Previous approved delivery {parent.id}: {_excerpt(parent.goal, 400)}",
             f"Result: {_excerpt(parent.result, 700)}"]
    for child in tasks.values():
        if child.parent_id != parent.id or child.status != "done" or child.assignee is None:
            continue
        lines.append(f"- {child.assignee}: {_excerpt(child.goal, 400)} — {_excerpt(child.result, 700)}")
        recorded = paths.get(child.id)
        if isinstance(recorded, list):
            for value in recorded[:MAX_ARTIFACTS]:
                path = _artifact_path(value)
                if path is not None:
                    lines.append(f"  Original artifact in {child.assignee}'s workspace: {path}")
    return _bounded(lines)
