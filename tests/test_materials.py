import json

import pytest

from src import materials
from src.context import build
from src.materials import MaterialCache
from src.memory import save_memory
from src.models import Member, NotMember
from src.sandbox import set_agent_root
from src.session import store
from src.session.api import ensure_default_rooms, post_message

AGENT, ROOM = "agent:coder", "room_private_coder"
HUMAN = Member("human:test", "human", "Test")


@pytest.fixture(autouse=True)
def isolated(tmp_path):
    store.set_data_root(tmp_path / "rooms")
    set_agent_root(tmp_path / "agents")
    ensure_default_rooms(HUMAN)
    post_message(ROOM, HUMAN, "task", "CSV task")
    yield
    store.set_data_root(None)
    set_agent_root(None)


def save(event="first", strategy="Check CSV input"):
    return save_memory(AGENT, title="CSV", task="CSV task", outcome="done",
                       next_time=strategy, evidence=["test passed"], event_id=event)


def test_duplicate_does_not_reread_or_append_body(monkeypatch):
    ref = "memory:" + save()["id"]
    cache = MaterialCache(AGENT, ROOM)
    original, calls = materials.read_material, []

    def read(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(materials, "read_material", read)
    body = cache.fetch(ref, build(AGENT, ROOM, "CSV"))
    prompt = build(AGENT, ROOM, "CSV", observations=body)
    response = cache.fetch(ref, prompt)
    assert "already read" in response
    assert "Check CSV input" not in response
    assert len(calls) == 1
    assert cache.stats == {"body_reads": 1, "reused": 1}


def test_cropped_body_is_disclosed_again():
    ref = "memory:" + save()["id"]
    cache = MaterialCache(AGENT, ROOM)
    body = cache.fetch(ref, [])
    prompt = build(AGENT, ROOM, "CSV", observations=body + "x" * 20000)
    assert body not in str(prompt)
    assert "Check CSV input" in cache.fetch(ref, prompt)
    assert cache.stats["body_reads"] == 2


def test_updated_version_refreshes_even_with_old_body_visible():
    ref = "memory:" + save()["id"]
    cache = MaterialCache(AGENT, ROOM)
    body = cache.fetch(ref, [])
    save("second", "New CSV strategy")
    updated = cache.fetch(ref, [{"role": "user", "content": body}])
    assert "v2" in updated
    assert "New CSV strategy" in updated
    assert cache.stats["body_reads"] == 2


def test_checkpoint_round_trip_and_scope_isolation():
    ref = "memory:" + save()["id"]
    cache = MaterialCache(AGENT, ROOM, "task_a")
    body = cache.fetch(ref, [])
    state = json.loads(json.dumps(cache.snapshot()))
    restored = MaterialCache(AGENT, ROOM, "task_a", state=state)
    assert "already read" in restored.fetch(ref, [{"content": body}])
    assert restored.stats == {"body_reads": 1, "reused": 1}
    for agent, room, task in [(AGENT, ROOM, "task_b"),
                               (AGENT, "room_group", "task_a"),
                               ("agent:planner", "room_group", "task_a")]:
        assert MaterialCache(agent, room, task, state=state).entries == {}


def test_membership_and_missing_document_are_checked_even_on_hit():
    item = save()
    ref = "memory:" + item["id"]
    cache = MaterialCache(AGENT, ROOM)
    body = cache.fetch(ref, [])
    from src.sandbox import agent_home
    (agent_home(AGENT) / "memory" / f"{item['id']}.md").unlink()
    with pytest.raises(FileNotFoundError):
        cache.fetch(ref, [{"content": body}])
    with pytest.raises(NotMember):
        MaterialCache("agent:planner", ROOM).fetch(ref, [])


def test_cache_is_bounded_and_malformed_state_is_ignored():
    cache = MaterialCache(AGENT, ROOM)
    for i in range(6):
        item = save_memory(AGENT, title=str(i), task=str(i), outcome="done",
                           next_time="check", evidence=["test"], event_id=str(i))
        cache.fetch("memory:" + item["id"], [])
    assert len(cache.entries) == 3
    restored = MaterialCache(AGENT, ROOM, state={"scope": [AGENT, ROOM, None], "stats": []})
    assert restored.stats == {"body_reads": 0, "reused": 0}


def test_catalog_does_not_reload_unchanged_documents(monkeypatch):
    from src import memory
    save()
    original, calls = memory._decode, []

    def decode(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(memory, "_decode", decode)
    build(AGENT, ROOM, "CSV")
    count = len(calls)
    assert count >= 1
    build(AGENT, ROOM, "CSV")
    assert len(calls) == count
    save("new", "Updated catalog strategy")
    build(AGENT, ROOM, "CSV")
    assert len(calls) > count
