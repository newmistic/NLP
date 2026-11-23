import json

import pytest

from scripts.memory_trace import access_summary, trace_memory_access
from src import orchestrator
from src.materials import MaterialCache
from src.memory import save_memory
from src.models import Member
from src.sandbox import set_agent_root
from src.session import api, store


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    store.set_data_root(tmp_path / "rooms")
    set_agent_root(tmp_path / "agents")
    api.ensure_default_rooms(Member("human:trace", "human", "Trace"))
    monkeypatch.setattr(orchestrator._turn, "request_id", "msg_trace", raising=False)
    yield tmp_path
    store.set_data_root(None)
    set_agent_root(None)


def test_trace_records_counts_without_memory_content(runtime):
    item = save_memory("agent:coder", title="Test", task="Trace", outcome="done",
                       next_time="PRIVATE STRATEGY", evidence=["test"], event_id="seed")
    cache = MaterialCache("agent:coder", "room_private_coder", "task_trace")
    ref = "memory:" + item["id"]
    path = runtime / "trace.jsonl"
    original = MaterialCache.fetch
    with trace_memory_access(path):
        body = cache.fetch(ref, [])
        cache.fetch(ref, [{"content": body}])
    assert MaterialCache.fetch is original
    assert access_summary(path, "room_private_coder", "msg_trace") == {
        "requests": 2, "body_reads": 1, "reused": 1, "errors": 0,
    }
    assert "PRIVATE STRATEGY" not in path.read_text()
    assert access_summary(path, "room_group", "msg_trace")["requests"] == 0
    assert access_summary(path, "room_private_coder", "other")["requests"] == 0


def test_trace_preserves_lookup_failure(runtime):
    path = runtime / "trace.jsonl"
    cache = MaterialCache("agent:coder", "room_private_coder")
    with trace_memory_access(path), pytest.raises(FileNotFoundError):
        cache.fetch("memory:mem_" + "0" * 24, [])
    assert access_summary(path, "room_private_coder", "msg_trace")["errors"] == 1


def test_partial_or_damaged_records_do_not_mask_valid_counts(runtime):
    path = runtime / "trace.jsonl"
    event = {"room_id": "room_private_coder", "request_id": "msg_trace", "kind": "memory",
             "status": "ok", "body_reads": 1, "reused": 0}
    rows = [json.dumps(event), "{partial", "[]", json.dumps({**event, "body_reads": -1}),
            json.dumps({**event, "body_reads": True}), json.dumps({**event, "status": []})]
    path.write_text("\n".join(rows), encoding="utf-8")
    result = access_summary(path, "room_private_coder", "msg_trace")
    assert result == {"requests": 1, "body_reads": 1, "reused": 0, "errors": 0,
                      "invalid_records_skipped": 5}


def test_unreadable_journal_is_reported_without_breaking_execution(runtime, monkeypatch):
    path = runtime / "trace.jsonl"

    def denied(*args, **kwargs):
        raise PermissionError("read denied")

    monkeypatch.setattr(type(path), "read_text", denied)
    result = access_summary(path, "room_private_coder", "msg_trace")
    assert result["available"] is False
    assert result["recording_error"] == "PermissionError"


def test_parallel_rooms_keep_their_request_ids_in_access_records(runtime):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    item = save_memory('agent:coder', title='Test', task='Trace', outcome='done',
                       next_time='Check', evidence=['test'], event_id='parallel')
    path = runtime / 'parallel.jsonl'
    ready = threading.Barrier(2)

    def read(room):
        orchestrator._turn.request_id = 'request:' + room
        ready.wait(timeout=5)
        MaterialCache('agent:coder', room).fetch('memory:' + item['id'], [])

    with trace_memory_access(path), ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(read, ['room_group', 'room_private_coder']))
    assert access_summary(path, 'room_group', 'request:room_group')['body_reads'] == 1
    assert access_summary(path, 'room_private_coder', 'request:room_private_coder')['body_reads'] == 1
