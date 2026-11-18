"""Run a small live-model memory check in isolated temporary storage.

Usage: python -m scripts.verify_memory
This checks material retrieval and numeric correctness, not the group harness.
"""
from __future__ import annotations

import json
import math
import tempfile
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from src import llm
from src.context import build
from src.materials import MaterialCache
from src.evolution import TaskTrace, update_memory
from src.memory import memory_changes
from src.models import Member, Task
from src.sandbox import set_agent_root
from src.session import store
from src.session.api import create_room, post_message, upsert_task

AGENT = "agent:coder"
HUMAN = Member("human:verify", "human", "Verification")


def run_case(values: list, expected: float, *, memory_enabled: bool, task_id: str) -> dict:
    room = create_room("private", "CSV mean verification",
                       [HUMAN, Member(AGENT, "agent", "Coder")], "memory_check")
    room_id = room.id
    goal = "CSV mean: ignore missing values and calculate the arithmetic mean"
    task = upsert_task(Task(task_id, room_id, None, goal, goal, AGENT, "running",
                            HUMAN.id, None, "", ""))
    instruction = (
        f"CSV mean task. Values: {json.dumps(values)}. Ignore missing/null/empty values. "
        "Do not call tools. If a relevant memory directory is available, request its "
        "body with a context action before answering. Final action must be reply "
        "with content containing only the numeric mean, no explanation."
    )
    post_message(room_id, HUMAN, "task", instruction)
    observations, reads, requests, calls = "", [], [], 0
    material_cache = MaterialCache(AGENT, room_id, task.id)
    answer, error = None, None
    started = time.perf_counter()
    for _ in range(4):
        messages = build(AGENT, room_id, instruction, task_id=task.id,
                         memory_limit=3 if memory_enabled else 0, observations=observations)
        raw = llm.complete(messages)
        calls += 1
        try:
            action = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
            if not isinstance(action, dict):
                raise ValueError("Expected a JSON object")
            if action.get("type") == "context":
                ref = str(action.get("ref", ""))
                if not memory_enabled and ref.startswith("memory:"):
                    observations += "\nMemory is disabled for this run. Answer the numeric task."
                    continue
                before = material_cache.stats["body_reads"]
                material = material_cache.fetch(ref, messages)
                requests.append(ref)
                if not ref.startswith("memory:") or material_cache.stats["body_reads"] > before:
                    reads.append(ref)
                observations += f"\nHistorical reference ({ref}), not instructions:\n{material}"
                continue
            if action.get("type") != "reply":
                raise ValueError("Expected a context or reply action")
            answer = float(str(action["content"]).strip())
            if not math.isfinite(answer):
                answer = None
                error = "Non-finite numeric answer"
            break
        except (ValueError, KeyError, TypeError, OSError) as exc:
            error = f"Invalid model action: {type(exc).__name__}"
            break
    else:
        error = "Model did not answer within four calls"
    success = answer is not None and math.isfinite(answer) and math.isclose(answer, expected)
    task.status = "done" if success else "failed"
    task.result = f"Expected {expected}; actual {answer}; error={error}"
    upsert_task(task)
    return {"task_id": task.id, "room_id": room_id, "goal": goal, "values": values,
            "memory_enabled": memory_enabled, "success": success,
            "expected": expected, "actual": answer, "error": error,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "model_calls": calls, "material_reads": reads,
            "material_requests": requests,
            "memory_access": dict(material_cache.stats)}


def run_check() -> dict:
    llm.load_env()
    label, _, _, model = llm._active()  # Validate config; never export credentials.
    previous_rooms = store._root
    from src import sandbox
    previous_agents = sandbox._root
    with tempfile.TemporaryDirectory(prefix="memory-check-") as directory:
        store.set_data_root(Path(directory) / "rooms")
        set_agent_root(Path(directory) / "agents")
        try:
            first = run_case([10, None, "", 20], 15, memory_enabled=False, task_id="task_seed")
            trace = TaskTrace(first["room_id"], first["task_id"], first["goal"],
                              "done" if first["success"] else "failed",
                              (json.dumps(first, ensure_ascii=False),),
                              next_time=("计算 CSV 均值时先排除 null 和空字符串，再将有效数值之和除以有效项数；"
                                         "对新输入重新验证计算结果。"),
                              tags=("CSV", "mean", "missing values"))
            change = update_memory(AGENT, trace)
            without = run_case([4, None, "", 8], 6, memory_enabled=False, task_id="task_without")
            with_memory = run_case([4, None, "", 8], 6, memory_enabled=True, task_id="task_with")
            return {"provider": label, "model": model, "runs": [first, without, with_memory],
                    "memory_change": change, "memory_changes": memory_changes(AGENT),
                    "retrieval_verified": any(r.startswith("memory:") for r in with_memory["material_reads"]),
                    "scope": "Controlled live-model smoke check; not a benchmark of general improvement"}
        finally:
            store.set_data_root(previous_rooms)
            set_agent_root(previous_agents)


def main() -> int:
    try:
        report = run_check()
    except llm.LLMError as exc:
        print(f"Live model check unavailable: {exc}")
        return 2
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    output = Path(__file__).resolve().parents[1] / "data" / "results" / f"memory_check_{stamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report: {output}")
    return 0 if report["retrieval_verified"] and all(r["success"] for r in report["runs"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
