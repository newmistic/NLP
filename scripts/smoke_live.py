"""Run a small task through the configured HKGAI/DeepSeek API and verify files.

This is a smoke test, not the unseen course benchmark. It uses normal production
modules. Tool permissions and delivery confirmation still require human input.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import llm, orchestrator
from src.evaluation import EvaluationError, load_reports, summarize_reports
from src.models import Member
from src.sandbox import SandboxError, resolve, set_agent_root, workspace
from src.session import api, store

TASK = (
    "Use the code_task scenario. Write hello.py in the Coder workspace so that "
    "running it prints exactly Hello on one line. Also write test_hello.py with "
    "at least one pytest test asserting that behavior. Run hello.py and the tests "
    "with the available tools and report the actual results. Do not use Git, "
    "delete files, or install packages. Ask if anything necessary is unclear."
)


def verify_artifacts() -> dict:
    try:
        root = workspace("agent:coder")
        program_path = resolve("agent:coder", "hello.py")
        tests_path = resolve("agent:coder", "test_hello.py")
        if not all(path.is_file() and path.stat().st_size > 0 for path in (program_path, tests_path)):
            return {"ok": False, "error": "Required hello.py and test_hello.py are missing or empty"}
    except (OSError, SandboxError) as exc:
        return {"ok": False, "error": f"Cannot access required smoke artifacts: {exc}"}
    child_env = {
        name: value
        for name, value in os.environ.items()
        if name not in {"DEEPSEEK_API_KEY", "HKGAI_API_KEY"} and not name.startswith("PYTEST_")
    }
    child_env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    try:
        program = subprocess.run(
            [sys.executable, str(program_path)], cwd=root, env=child_env, capture_output=True,
            text=True, timeout=10, check=False,
        )
    except (OSError, UnicodeError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": f"Independent program check failed: {exc}"}
    # Keep the generated tests independent of repository pytest settings and plugins.
    try:
        with tempfile.TemporaryDirectory(prefix="nlp-smoke-") as directory:
            config = Path(directory) / "pytest.ini"
            config.write_text("[pytest]\n", encoding="utf-8")
            tests = subprocess.run(
                [sys.executable, "-I", "-m", "pytest", "-q", "--noconftest", "-c", str(config),
                 "--rootdir", str(root), str(tests_path)],
                cwd=root, env=child_env, capture_output=True, text=True, timeout=60, check=False,
            )
    except (OSError, UnicodeError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": f"Independent pytest check failed: {exc}",
                "program_output": program.stdout, "program_exit_code": program.returncode}
    return {"ok": program.returncode == 0 and program.stdout == "Hello\n" and tests.returncode == 0,
            "program_output": program.stdout, "program_stderr": program.stderr,
            "program_exit_code": program.returncode, "test_output": tests.stdout + tests.stderr,
            "test_exit_code": tests.returncode}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "live_smoke")
    args = parser.parse_args(argv)
    if llm._override is not None:
        parser.exit(2, "Live smoke testing cannot use set_complete overrides\n")
    try:
        # Validate the normal provider configuration without printing credentials.
        llm._active()
    except llm.LLMError as exc:
        parser.exit(2, f"Configuration error: {exc}\n")
    run_root = args.root.resolve() / ("smoke_" + uuid.uuid4().hex[:12])
    store.set_data_root(run_root / "rooms")
    set_agent_root(run_root / "agents")
    human = Member("human:yan", "human", "Smoke test")
    try:
        api.ensure_default_rooms(human)
        api.post_message("room_group", human, "task", TASK)
        print("Using the configured model endpoint and a separate directory for this run.")
        print(f"Run directory: {run_root}")
        orchestrator.handle_turn("room_group")
        rounds = 0
        while api.get_room("room_group").pause is not None:
            pause = api.get_room("room_group").pause
            print(pause.question)
            if (pause.pending_action or {}).get("action") == "deliver":
                print("Independent artifact checks:")
                print(json.dumps(verify_artifacts(), ensure_ascii=False, indent=2))
            if rounds >= 10:
                print("The run is unfinished after ten requests for human input.")
                break
            response = input("Your answer (no action is approved automatically): ")
            api.resume_room("room_group", human.id, response)
            orchestrator.handle_turn("room_group")
            rounds += 1
        checks = verify_artifacts()
        report_error = None
        try:
            reports = load_reports(run_root / "evaluations")
        except EvaluationError as exc:
            reports = []
            report_error = str(exc)
        workflow_success = len(reports) == 1 and reports[0]["overall_success"] is True
        result = {"workflow_success": workflow_success, "artifact_checks": checks,
                  "verified_smoke_success": workflow_success and checks["ok"]}
        if report_error is not None:
            result["evaluation_error"] = report_error
        (run_root / "smoke_check.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        print(json.dumps(summarize_reports(reports), ensure_ascii=False, indent=2))
        return 0 if result["verified_smoke_success"] else 1
    except (EOFError, KeyboardInterrupt):
        print("Stopped without automatically answering or approving anything.")
        return 1
    finally:
        set_agent_root(None)
        store.set_data_root(None)


if __name__ == "__main__":
    raise SystemExit(main())
