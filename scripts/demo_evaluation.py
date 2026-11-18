"""Run a fully offline example and show the resulting evaluation record."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tests" / "fixtures"))

from d_test_runtime import OfflineRuntime
from src.evaluation import load_reports, summarize_reports
from src.models import SHANGHAI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline four-agent orchestration and metrics demo")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "demo_evaluations")
    args = parser.parse_args(argv)
    directory = args.output_dir / ("demo_" + uuid.uuid4().hex[:12])
    with OfflineRuntime(directory) as runtime:
        # Use a precise clock to make the simulated stages visible in the report.
        runtime.api.now_iso = lambda: datetime.now(SHANGHAI).isoformat(timespec="microseconds")
        runtime.queue("planner", {
            "type": "plan", "summary": "Offline example greeting", "skill": "general",
            "research": "Identify the greeting and line break", "code": "Draft the example greeting",
        })
        runtime.queue("researcher", {"type": "reply", "content": "Simulated research: use the greeting Hello."})
        runtime.queue("coder", {"type": "reply", "content": "Hello"})
        runtime.queue("reviewer", {"type": "review", "passed": True, "content": "Simulated review passed."})
        runtime.send("Demonstrate the four-role task flow and its metrics")
        # The confirmation is part of the simulated example only.
        runtime.answer("yes")
        reports = load_reports(directory / "evaluations")
        report = reports[0]
        print("Offline demonstration with simulated model, tools, memory, and storage.")
        print("Timing applies to this local simulation.")
        for task in report["subtasks"]:
            print(f"{task['assignee']}: {task['status']} | active_time_ms={task['active_time_ms']}")
        print(json.dumps(summarize_reports(reports), ensure_ascii=False, indent=2))
        print(f"Metrics directory: {(directory / 'evaluations').resolve()}")
    return 0 if report["overall_success"] is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
