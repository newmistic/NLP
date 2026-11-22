import json
import re

import pytest

from scripts.verify_recovery import run_check
from src import llm, sandbox
from src.session import store


@pytest.fixture(autouse=True)
def model_config(monkeypatch):
    monkeypatch.setattr(llm, "_active", lambda: ("test", "unused", "unused", "test-model"))
    yield
    llm.set_complete(None)


def test_failure_memory_is_reused_with_a_real_successful_execution():
    calls = []
    marker = None
    previous_roots = store._root, sandbox._root

    def model(messages):
        nonlocal marker
        text = messages[1]["content"]
        calls.append(text)
        if len(calls) == 1:
            assert "Project convention:" not in text
            ref = re.search(r"memory:mem_[0-9a-f]+", text).group()
            return json.dumps({"type": "context", "ref": ref})
        if len(calls) == 2:
            marker = int(re.search(r"Project convention: the numeric value (-\d+)", text).group(1))
            return json.dumps({"type": "tool", "name": "run_python", "args": {"code": (
                "import csv, json\n"
                "with open('next.csv', encoding='utf-8') as f:\n"
                f"    values = [float(r['value']) for r in csv.DictReader(f) if float(r['value']) != {marker}]\n"
                f"print(json.dumps({{'mean': sum(values) / len(values), 'missing_marker': {marker}}}))\n"
            )}})
        assert '"mean": 13.0' in text
        return json.dumps({"type": "reply", "content": json.dumps({"mean": 13, "missing_marker": marker})})

    llm.set_complete(model)
    report = run_check()
    assert report["baseline_failed_as_expected"]
    assert report["memory_access"] == {"requests": 1, "body_reads": 1, "reused": 0, "errors": 0}
    assert report["tool_result_correct"]
    assert report["answer_correct"] and report["success"]
    assert (store._root, sandbox._root) == previous_roots


@pytest.mark.parametrize("answer", ["not JSON", '{"mean": true, "missing_marker": 0}'])
def test_replies_without_retrieval_and_tool_evidence_cannot_pass(answer):
    llm.set_complete(lambda _: json.dumps({"type": "reply", "content": answer}))
    report = run_check()
    assert report["baseline_failed_as_expected"]
    assert not report["success"]
    assert not report["tool_result_correct"]
    assert report["memory_access"]["body_reads"] == 0


def test_printing_a_correct_answer_before_a_nonzero_exit_does_not_pass():
    calls = []
    marker = None

    def model(messages):
        nonlocal marker
        text = messages[1]["content"]
        calls.append(text)
        if len(calls) == 1:
            ref = re.search(r"memory:mem_[0-9a-f]+", text).group()
            return json.dumps({"type": "context", "ref": ref})
        if len(calls) == 2:
            marker = int(re.search(r"Project convention: the numeric value (-\d+)", text).group(1))
            return json.dumps({"type": "tool", "name": "run_python", "args": {"code": (
                "import json, sys\n"
                f"print(json.dumps({{'mean': 13, 'missing_marker': {marker}}}))\n"
                "sys.exit(1)\n"
            )}})
        return json.dumps({"type": "reply", "content": json.dumps({"mean": 13, "missing_marker": marker})})

    llm.set_complete(model)
    report = run_check()
    assert report["answer_correct"]
    assert report["memory_access"]["body_reads"] == 1
    assert not report["tool_result_correct"]
    assert not report["success"]
