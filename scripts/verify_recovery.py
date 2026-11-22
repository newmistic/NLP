"""Check failure-memory reuse with real Python tools and the configured model.

This isolated check is not a teacher-scene benchmark. The next task's custom
missing-value convention is available in a prior memory, not its live messages.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import secrets
import tempfile
from unittest.mock import patch

from scripts.memory_trace import access_summary, trace_memory_access
from src import llm, orchestrator, sandbox
from src.evolution import TaskTrace, update_memory
from src.models import Member, now_iso
from src.session import api, store
from src.tools import run_execution

AGENT = "agent:coder"
HUMAN = Member("human:recovery", "human", "Recovery check")


def _numeric_result(text: str) -> dict:
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return {}
    if not isinstance(value, dict):
        return {}
    return value


def run_check() -> dict:
    provider, _, _, model = llm._active()
    previous_rooms, previous_agents = store._root, sandbox._root
    with tempfile.TemporaryDirectory(prefix="memory-recovery-") as directory:
        root = Path(directory)
        store.set_data_root(root / "rooms")
        sandbox.set_agent_root(root / "agents")
        try:
            members = [HUMAN, Member(AGENT, "agent", "Coder")]
            seed_room = api.create_room("private", "Previous CSV task", members, "memory_recovery")
            marker = -(100000 + secrets.randbelow(900000))
            work = sandbox.workspace(AGENT)
            work.mkdir(parents=True, exist_ok=True)
            for name, values in [("seed.csv", [10, marker, 20]), ("next.csv", [7, marker, 19])]:
                with (work / name).open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["value"])
                    writer.writerows([[value] for value in values])
            # Execute a genuinely wrong aggregation and retain its actual failure.
            baseline = run_execution(AGENT, "run_python", {"code": (
                "import csv\n"
                "with open('seed.csv', encoding='utf-8') as f:\n"
                "    values = [float(row['value']) for row in csv.DictReader(f)]\n"
                "mean = sum(values) / len(values)\n"
                "assert mean == 15, 'Missing marker was counted as an observation'\n"
            )})
            if baseline.ok or "Missing marker was counted" not in baseline.output:
                raise RuntimeError("Could not establish the expected real aggregation failure")
            goal = (
                "CSV mean calculation with a project-specific numeric missing marker. "
                "Validate the treatment of missing measurements before reporting aggregation results. "
                f"Project convention: the numeric value {marker} is missing and must be excluded."
            )
            change = update_memory(AGENT, TaskTrace(
                seed_room.id, "task_baseline", goal, "failed",
                (f"run_python: exit_code={baseline.exit_code}\n{baseline.output}",),
                tags=("CSV", "mean"),
            ))
            room = api.create_room("private", "Follow-up CSV task", members, "memory_recovery")
            request = api.post_message(room.id, HUMAN, "task", (
                "Calculate the mean of next.csv using this project's missing-value convention "
                "established in the previous CSV task. Verify the calculation with a Python tool. "
                "Print the computed result as JSON with numeric fields mean and missing_marker. "
                "Your final reply content must contain only that JSON object."
            ))
            journal = root / "memory_access.jsonl"
            executions = []
            original_execution = orchestrator.run_execution

            def observe_execution(agent_id, name, args):
                result = original_execution(agent_id, name, args)
                if name == "run_python":
                    executions.append(result)
                return result

            with trace_memory_access(journal), patch.object(orchestrator, "run_execution", observe_execution):
                orchestrator.handle_turn(room.id)
            messages = api.list_messages(room.id)
            replies = [m.content for m in messages if m.sender.id == AGENT and m.kind == "chat"]
            answer = _numeric_result(replies[-1]) if replies else {}
            def correct(value):
                return (type(value.get("mean")) in {int, float} and value["mean"] == 13
                        and type(value.get("missing_marker")) in {int, float}
                        and value["missing_marker"] == marker)

            access = access_summary(journal, room.id, request.id)
            verified_execution = any(result.ok is True and result.exit_code == 0
                                     and correct(_numeric_result(result.output)) for result in executions)
            return {
                "at": now_iso(), "provider": provider, "model": model,
                "baseline_failed_as_expected": True, "memory_change": change,
                "memory_access": access, "answer_correct": correct(answer),
                "tool_result_correct": verified_execution,
                "success": correct(answer) and verified_execution and access["body_reads"] > 0,
                "scope": "Controlled failure-memory reuse with real tools; not a general performance benchmark",
            }
        finally:
            store.set_data_root(previous_rooms)
            sandbox.set_agent_root(previous_agents)


def main() -> int:
    try:
        report = run_check()
    except (llm.LLMError, RuntimeError) as exc:
        print(f"Recovery check unavailable: {type(exc).__name__}")
        return 2
    output = Path(__file__).resolve().parents[1] / "data" / "results" / (
        "memory_recovery_" + report["at"].replace(":", "").replace("+", "_") + ".json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report: {output}")
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
