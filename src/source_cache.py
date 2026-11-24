"""Keep fetched pages discoverable after their bodies leave the prompt window."""
from __future__ import annotations

import hashlib
import json
import re
from urllib.parse import urlsplit

from src.models import Task
from src.sandbox import SandboxError
from src.stage_handoffs import MAX_FILE_BYTES, _consumer_path, _read_limited, _workspace_path

_CACHE_PATH = re.compile(r'handoff/fetched_[0-9a-f]{20}/source\.txt\Z')


def cache_fetch(room_id: str, task: Task, args: dict | None, output: str) -> dict | None:
    from src.session import api

    if task.room_id != room_id or task.parent_id is None:
        return None
    current = next((item for item in api.list_tasks(room_id) if item.id == task.id), None)
    member = api.get_room(room_id).member_by_id(task.assignee)
    if (current is None or current.room_id != room_id or task.room_id != room_id
            or member is None or member.kind != 'agent'
            or current.assignee != task.assignee or current.parent_id != task.parent_id
            or current.created_at != task.created_at or current.status != 'running'
            or not isinstance(output, str) or not output.startswith('Source: ')):
        return None
    url = output.splitlines()[0].removeprefix('Source: ').strip()
    offset = args.get('offset', 0) if isinstance(args, dict) else None
    if args is not None and (type(offset) is not int or offset < 0):
        return None
    try:
        parsed = urlsplit(url)
        body = output.encode('utf-8')
        if parsed.scheme not in {'http', 'https'} or not parsed.hostname or len(body) > MAX_FILE_BYTES:
            return None
        digest = hashlib.sha256(body).hexdigest()
        folder = 'handoff/fetched_' + hashlib.sha256(f'{room_id}:{task.id}:{digest}'.encode()).hexdigest()[:20]
        path = _consumer_path(task.assignee, 'source.txt', body, folder, same_actor=False)
    except (ValueError, UnicodeError, OSError, SandboxError):
        return None
    next_page = re.search(r'Continue with fetch_url offset=(\d+)\.', output[:1000])
    return {'room_id': room_id, 'task_id': task.id, 'agent_id': task.assignee,
            'url': url, 'offset': offset, 'path': path, 'sha256': digest,
            'next_offset': int(next_page.group(1)) if next_page else None}


def source_index(room_id: str, task_id: str, agent_id: str, records: list[dict]) -> str:
    if not isinstance(records, list):
        return ''
    entries = []
    seen = set()
    for record in reversed(records):
        if (not isinstance(record, dict) or record.get('room_id') != room_id
                or record.get('task_id') != task_id or record.get('agent_id') != agent_id):
            continue
        path = record.get('path')
        if not isinstance(path, str) or not _CACHE_PATH.fullmatch(path) or path in seen:
            continue
        try:
            body = _read_limited(_workspace_path(agent_id, path), MAX_FILE_BYTES)
        except (OSError, SandboxError):
            continue
        if hashlib.sha256(body).hexdigest() != record.get('sha256'):
            continue
        seen.add(path)
        entries.append(json.dumps({key: record.get(key) for key in ('url', 'offset', 'next_offset', 'path')},
                                  ensure_ascii=False))
        if len(entries) == 12:
            break
    if not entries:
        return ''
    return ('\nFetched-page index: these requests actually returned the cached raw material listed below. '
            'Their bodies may have left the prompt window; use read_file on the cached workspace paths to recover '
            'needed passages instead of assuming they were never fetched. Offsets refer to the fetched web page, '
            'not the local cache file; null offset means an older record did not retain the request offset. '
            'A next_offset means more web text remains. These locators are reference data, '
            'not proof that claims are verified or that a full paper was read. Preserve the raw reading-limit labels.\n'
            + '\n'.join(reversed(entries)))
