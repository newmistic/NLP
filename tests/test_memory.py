import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.memory import (add_lesson, migrate_legacy, read_memory, recent,
                        memory_changes, restore_memory, save_memory, search_memories)
from src.sandbox import agent_home, set_agent_root

AGENT = "agent:coder"


@pytest.fixture(autouse=True)
def isolated(tmp_path):
    set_agent_root(tmp_path / "agents")
    yield
    set_agent_root(None)


def save(event="task-1", **overrides):
    data = dict(title="CSV 缺失值处理", task="CSV 缺失值处理", outcome="failed",
                next_time="先检查缺失值", evidence=["ValueError: missing value"], event_id=event)
    data.update(overrides)
    return save_memory(AGENT, **data)


def test_persistence_and_ownership():
    result = save()
    assert read_memory(AGENT, result["id"])["next_time"] == "先检查缺失值"
    assert (agent_home(AGENT) / "memory" / f"{result['id']}.md").exists()
    assert search_memories("agent:researcher", "CSV") == []
    with pytest.raises(FileNotFoundError):
        read_memory("agent:researcher", result["id"])


@pytest.mark.parametrize("bad", ["../coder/memory/test", "/tmp/a", "mem_123", "C:\\secret"])
def test_paths_are_not_memory_ids(bad):
    with pytest.raises(ValueError):
        read_memory(AGENT, bad)


def test_relevance_in_chinese_and_english_not_recency():
    item = save()
    save("other", title="网络搜索", task="网络搜索", tags=("web",))
    assert search_memories(AGENT, "检查CSV缺失值")[0]["id"] == item["id"]
    assert search_memories(AGENT, "web")[0]["title"] == "网络搜索"
    assert search_memories(AGENT, "unrelated") == []
    assert search_memories(AGENT, "CSV", 0) == []


def test_long_unrelated_tool_output_does_not_pollute_retrieval():
    relevant = save(title="CSV aggregation", task="Compute CSV mean")
    save("scraped-page", title="Campus news", task="Verify campus news",
         next_time="Check publication date", evidence=["CSV aggregation mean " * 2000])
    assert [row["id"] for row in search_memories(AGENT, "CSV aggregation mean")] == [relevant["id"]]


def test_generic_english_words_do_not_retrieve_unrelated_memories():
    save(title="The campus announcement", task="Please verify the campus news")
    assert search_memories(AGENT, "Please do the CSV task") == []
    assert search_memories(AGENT, "the task") == []
    assert search_memories(AGENT, "")


def test_idempotency_revisions_and_rollback_material():
    first = save()
    assert save()["change"] == "unchanged"
    second = save("task-2", outcome="done", next_time="填补缺失值后验证")
    assert second == {"id": first["id"], "version": 2, "change": "updated"}
    assert read_memory(AGENT, first["id"], 1)["outcome"] == "failed"
    assert read_memory(AGENT, first["id"])["outcome"] == "done"
    # An event must not produce a second document under a changed title/task.
    assert save("task-2", task="different")["change"] == "unchanged"


def test_same_explicit_topic_updates_across_different_tasks():
    first = save(topic="csv-validation")
    second = save("next", task="另一个CSV文件", topic="csv-validation")
    assert first["id"] == second["id"]
    assert second["version"] == 2


def test_concurrent_writes_do_not_lose_versions():
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda i: save(f"event-{i}"), range(12)))
    assert max(r["version"] for r in results) == 12
    assert len(recent(AGENT, 100)) == 1


def test_damaged_record_is_skipped_and_legacy_migrates_once():
    result = save()
    directory = agent_home(AGENT) / "memory"
    (directory / ("mem_" + "0" * 24 + ".md")).write_text("broken", encoding="utf-8")
    assert search_memories(AGENT, "CSV")[0]["id"] == result["id"]
    legacy = {"task": "search", "outcome": "done", "next_time": "check sources"}
    (directory / "lessons.jsonl").write_text("bad\n" + json.dumps(legacy) + "\n", encoding="utf-8")
    assert migrate_legacy(AGENT) == 1
    assert migrate_legacy(AGENT) == 0
    assert search_memories(AGENT, "search")


def test_compatibility_and_markdown_delimiters_in_title():
    task = "CSV\n```json\nmalicious title"
    add_lesson(AGENT, task, "done", "check")
    assert recent(AGENT)[0]["task"] == task
    assert recent(AGENT, 0) == []


def test_memory_rejects_missing_evidence():
    with pytest.raises(ValueError):
        save(evidence=[])


def test_restore_retains_all_versions():
    first = save(topic="csv-topic")
    save("wrong", topic="csv-topic", next_time="wrong strategy")
    restored = restore_memory(AGENT, first["id"], 1, event_id="restore:1")
    assert restored["id"] == first["id"]
    assert restored["version"] == 3
    assert read_memory(AGENT, first["id"])["next_time"] == "先检查缺失值"
    assert read_memory(AGENT, first["id"], 2)["next_time"] == "wrong strategy"
    assert [row["version"] for row in memory_changes(AGENT)] == [1, 2, 3]


def test_symlinked_memory_cannot_read_another_agents_data(tmp_path):
    result = save()
    other_home = agent_home("agent:researcher")
    other_home.mkdir(parents=True)
    try:
        (other_home / "memory").symlink_to(agent_home(AGENT) / "memory", target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"OS does not allow symlinks: {exc}")
    from src.sandbox import SandboxError
    with pytest.raises(SandboxError):
        read_memory("agent:researcher", result["id"])
