"""The live-check workflow can be tested without network or credentials."""
import json

import pytest

from scripts.verify_memory import run_check
from src import llm


def test_controlled_check_evaluates_results_and_observes_memory_read(monkeypatch):
    monkeypatch.setattr(llm, "_active", lambda: ("test", "unused", "unused", "test-model"))

    def model(messages):
        text = messages[1]["content"]
        if text.startswith("CSV mean task. Values: [10, null"):
            return json.dumps({"type": "reply", "content": "15"})
        if "记忆目录" in text and "Historical reference (memory:" not in text:
            import re
            memory_id = re.search(r"memory:mem_[0-9a-f]+", text).group()
            return json.dumps({"type": "context", "ref": memory_id})
        return json.dumps({"type": "reply", "content": "6"})

    monkeypatch.setattr(llm, "complete", model)
    report = run_check()
    assert report["retrieval_verified"]
    assert all(row["success"] for row in report["runs"])
    assert report["runs"][1]["material_reads"] == []
    assert report["runs"][2]["model_calls"] == 2
    assert report["memory_changes"][0]["task_id"] == "task_seed"


@pytest.mark.parametrize("answer", ["12", "NaN", "True", "explanation"])
def test_wrong_or_invalid_answers_do_not_pass(monkeypatch, answer):
    monkeypatch.setattr(llm, "_active", lambda: ("test", "unused", "unused", "test-model"))
    monkeypatch.setattr(llm, "complete", lambda messages:
                        json.dumps({"type": "reply", "content": answer}))
    report = run_check()
    assert not any(row["success"] for row in report["runs"])
    assert not report["retrieval_verified"]


def test_duplicate_requests_are_separate_from_body_reads(monkeypatch):
    monkeypatch.setattr(llm, "_active", lambda: ("test", "unused", "unused", "test-model"))

    def model(messages):
        import re
        text = messages[1]["content"]
        if text.startswith("CSV mean task. Values: [10, null"):
            return json.dumps({"type": "reply", "content": "15"})
        if "记忆目录" in text and "do not request the same memory again" not in text:
            ref = re.search(r"memory:mem_[0-9a-f]+", text).group()
            return json.dumps({"type": "context", "ref": ref})
        return json.dumps({"type": "reply", "content": "6"})

    monkeypatch.setattr(llm, "complete", model)
    report = run_check()
    result = report["runs"][2]
    assert result["memory_access"] == {"body_reads": 1, "reused": 1}
    assert len(result["material_reads"]) == 1
    assert len(result["material_requests"]) == 2
