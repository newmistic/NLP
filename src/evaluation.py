"""Record group workflow outcomes, timing, and scheduling decisions.

Independent assessments can be attached by run ID when comparing results.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import tempfile
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

from src.models import SHANGHAI

TERMINAL_STATUSES = {"done", "failed", "declined", "interrupted"}
_QA_STRATEGIES = ("standard", "early")
_QA_SOURCES = ("default", "feedback", "override")
_SAFE_ID = re.compile(r"[A-Za-z0-9_-]+\Z")


class EvaluationError(ValueError):
    pass


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(SHANGHAI)

    def monotonic(self) -> float:
        return time.perf_counter()


def _parse_time(value: str) -> datetime:
    try:
        result = datetime.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise EvaluationError(f"Invalid evaluation timestamp: {value!r}") from exc
    if result.tzinfo is None or result.utcoffset() is None:
        raise EvaluationError("Evaluation timestamps must include a timezone")
    return result


def _milliseconds(start: str, end: str) -> float:
    duration = (_parse_time(end) - _parse_time(start)).total_seconds()
    if duration < 0:
        raise EvaluationError("Evaluation timestamps are out of order")
    return round(duration * 1000, 3)


def _safe_id(value: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise EvaluationError("Invalid evaluation room or run id")
    return value


def _request_run_id(room_id: str, request_id: str, assigned_at: str) -> str:
    return "eval_" + uuid.uuid5(uuid.NAMESPACE_URL, f"nlp-evaluation/{room_id}/{request_id}/{assigned_at}").hex


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EvaluationError(f"Cannot read evaluation file {path.name}: {exc}") from exc
    if not isinstance(result, dict):
        raise EvaluationError(f"Evaluation file {path.name} must contain an object")
    return result


class EvaluationRecorder:
    def __init__(self, data: dict[str, Any], directory: Path, backend: Any, clock: Any) -> None:
        self.data = data
        self.directory = directory
        self.api = backend
        self.clock = clock
        self._turn_started: float | None = None
        self._stages_started: dict[str, float] = {}

    @classmethod
    def open_for_turn(
        cls, room_id: str, latest_message: Any, *, backend: Any = None,
        directory: str | Path | None = None, clock: Any = None, request_id: str | None = None,
    ) -> EvaluationRecorder | None:
        """Use the original request identity from the orchestrator on a resume."""
        if backend is None:
            from src.session import api
            backend = api
        if directory is None:
            from src.session import store
            directory = store.data_root().parent / "evaluations"
        clock = clock or SystemClock()
        directory = Path(directory) / _safe_id(room_id)
        room = backend.get_room(room_id)
        if room.kind != "group":
            return None
        if request_id is None and latest_message.kind == "answer":
            return None
        request_id = request_id if request_id is not None else latest_message.id
        new_request = latest_message.kind != "answer" and request_id == latest_message.id
        pointer = directory / "active.json"
        if pointer.exists():
            reference = _read_json(pointer)
            run_id = _safe_id(reference.get("run_id"))
            data = _read_json(directory / f"{run_id}.json")
            _validate_report(data, room_id=room_id, run_id=run_id)
            recorder = cls(data, directory, backend, clock)
            request_present = any(
                message.id == data["request_id"] and message.created_at == data["assigned_at"]
                for message in backend.list_messages(room_id)
            )
            parent_present = (data["parent_id"] is None or any(
                task.id == data["parent_id"] for task in backend.list_tasks(room_id)))
            if (request_present and parent_present and request_id == data["request_id"]
                    and (data["overall_success"] is None or latest_message.kind == "answer")):
                recorder._recover_timing()
                return recorder
            if not new_request:
                return None
            if data["overall_success"] is None:
                data.update(status="interrupted", overall_success=False, timing_incomplete=True,
                            finished_at=None, execution_time_ms=None, turn_running=False,
                            error="Conversation was replaced before this plan finished")
                for metric in data["stage_metrics"].values():
                    metric["running"] = False
                recorder.save()
            pointer.unlink(missing_ok=True)
        if not new_request:
            return None
        observed = clock.now().isoformat(timespec="microseconds")
        assigned = latest_message.created_at
        _parse_time(assigned)
        fraction = re.search(r"\d{2}:\d{2}:\d{2}\.(\d+)", assigned)
        resolution = 1000 / (10 ** len(fraction[1])) if fraction else 1000
        run_id = _request_run_id(room_id, request_id, assigned)
        path = directory / f"{run_id}.json"
        if path.exists():
            data = _read_json(path)
            _validate_report(data, room_id=room_id, run_id=run_id)
            if data["overall_success"] is not None:
                return None
            recorder = cls(data, directory, backend, clock)
            recorder._recover_timing()
            _write_json(pointer, {"run_id": run_id})
            return recorder
        data = {
            "schema_version": 1, "run_id": run_id, "room_id": room_id,
            "completion_basis": "workflow_status", "tool_results": [],
            "request_id": request_id, "parent_id": None, "skill_id": None,
            "assigned_at": assigned, "handler_started_at": observed,
            "assignment_time_resolution_ms": resolution,
            "output_ready_at": None, "finished_at": None, "last_updated_at": observed,
            "status": "running", "overall_success": None, "error": None,
            "fatal_error": False, "timing_incomplete": False, "turn_running": False,
            "active_time_ms": 0.0, "execution_time_ms": 0.0,
            "delivery_approved": None, "delivery_decided_at": None, "delivery_wait_ms": None,
            "parent_status": None, "subtasks": [],
            "task_counts": {name: 0 for name in ("total", "pending", "running", "blocked", "done", "failed")},
            "subtask_completion_rate_pct": None, "stage_metrics": {}, "revision_count": 0,
        }
        recorder = cls(data, directory, backend, clock)
        recorder.save()
        _write_json(pointer, {"run_id": run_id})
        return recorder

    @property
    def path(self) -> Path:
        return self.directory / f"{_safe_id(self.data['run_id'])}.json"

    def begin_turn(self) -> None:
        if self._turn_started is not None:
            raise EvaluationError("This evaluation turn has already started")
        self._turn_started = self.clock.monotonic()
        self.data["turn_running"] = True
        self.save()

    def bind_parent(self, parent_id: str, *, skill_id: str | None = None) -> None:
        if self.data["parent_id"] not in (None, parent_id):
            raise EvaluationError("An evaluation run cannot switch parent tasks")
        room_id = self.data["room_id"]
        parents = [task for task in self.api.list_tasks(room_id) if task.id == parent_id]
        if len(parents) != 1 or parents[0].parent_id is not None or parents[0].room_id != room_id:
            raise EvaluationError("Evaluation parent must be a root task in this room")
        assignee = parents[0].assignee
        coordinator = self.api.get_room(room_id).member_by_id(assignee) if assignee else None
        if coordinator is None or coordinator.kind != "agent":
            raise EvaluationError("Evaluation parent must be assigned to an agent in this room")
        if self.data["parent_id"] is None and "planner" not in self.data["stage_metrics"]:
            self.data["timing_incomplete"] = True
        self.data["parent_id"] = parent_id
        self.data["skill_id"] = skill_id
        self.sync()
        self.save()

    def set_qa_timing(self, requested: str, applied: str | None, source: str) -> None:
        """Record the strategy requested and the variant used by this plan."""
        timing = {"requested": requested, "applied": applied, "source": source}
        _validate_qa_timing(timing)
        if self.data.get("qa_timing", timing) != timing:
            raise EvaluationError("A run keeps its original QA timing decision")
        self.data["qa_timing"] = timing
        self.save()

    def record_revision(self) -> None:
        """Count a revision the dispatcher accepted."""
        count = self.data.get("revision_count")
        if count is not None:
            self.data["revision_count"] = count + 1
            self.save()

    def begin_stage(self, key: str) -> None:
        if key in self._stages_started:
            raise EvaluationError("This evaluation stage is already running")
        metric = self.data["stage_metrics"].setdefault(key, {"active_time_ms": 0.0, "execution_count": 0})
        metric["execution_count"] += 1
        metric["last_started_at"] = self._now()
        metric["running"] = True
        self._stages_started[key] = self.clock.monotonic()
        self.save()

    def end_stage(self, key: str) -> None:
        start = self._stages_started.pop(key, None)
        if start is None:
            return
        metric = self.data["stage_metrics"][key]
        metric["active_time_ms"] = round(metric["active_time_ms"] + max(0, self.clock.monotonic() - start) * 1000, 3)
        metric["last_finished_at"] = self._now()
        metric["running"] = False
        self.sync()
        self.save()

    def output_ready(self) -> None:
        if self.data["output_ready_at"] is None:
            self.data["output_ready_at"] = self._now()
        self.sync()
        self.save()

    def delivery_decision(self, approved: bool) -> None:
        if type(approved) is not bool:
            raise EvaluationError("Delivery decisions must be boolean")
        self.data["delivery_approved"] = approved
        self.data["delivery_decided_at"] = self._now()
        self.save()

    def fail(self, error: str) -> None:
        self.data["fatal_error"] = True
        self.data["error"] = str(error)

    def tool_result(self, event: Mapping[str, Any]) -> None:
        self.data.setdefault("tool_results", []).append(dict(event))
        self.save()

    def finish_turn(self, *, interrupted: bool = False) -> dict[str, Any]:
        for key in list(self._stages_started):
            self.end_stage(key)
        if self._turn_started is not None:
            self.data["active_time_ms"] = round(
                self.data["active_time_ms"] + max(0, self.clock.monotonic() - self._turn_started) * 1000, 3,
            )
            self._turn_started = None
            self.data["turn_running"] = False
        self.sync()
        if interrupted and self.data["status"] == "running":
            self.data["status"] = "interrupted"
            # A UI stop is resumable, not a completed failed benchmark run.
            self.data["overall_success"] = None
        self.save()
        room = self.api.get_room(self.data["room_id"])
        if self.data["status"] in TERMINAL_STATUSES and self.data["overall_success"] is not None and room.pause is None:
            (self.directory / "active.json").unlink(missing_ok=True)
        return copy.deepcopy(self.data)

    def sync(self) -> None:
        room_id = self.data["room_id"]
        room = self.api.get_room(room_id)
        tasks = self.api.list_tasks(room_id)
        parent_id = self.data["parent_id"]
        parent = next((task for task in tasks if task.id == parent_id), None)
        if parent_id is not None and parent is None:
            # History clears live task files. Keep the last recorded task
            # snapshot instead of replacing it with a misleading empty run.
            if self.data["overall_success"] is None:
                self.data.update(status="interrupted", overall_success=False, timing_incomplete=True,
                                 finished_at=None, execution_time_ms=None,
                                 error="Conversation task records were archived during execution")
            return
        children = [task for task in tasks if parent_id is not None and task.parent_id == parent_id]
        self.data["subtasks"] = [
            {
                "id": task.id, "title": task.title, "assignee": task.assignee,
                "status": task.status, "result": task.result,
                "active_time_ms": self.data["stage_metrics"].get(task.id, {}).get("active_time_ms", 0.0),
                "execution_count": self.data["stage_metrics"].get(task.id, {}).get("execution_count", 0),
            }
            for task in children
        ]
        counts = Counter(task.status for task in children)
        self.data["task_counts"] = {"total": len(children), **{
            name: counts[name] for name in ("pending", "running", "blocked", "done", "failed")
        }}
        self.data["subtask_completion_rate_pct"] = round(counts["done"] / len(children) * 100, 2) if children else None
        self.data["parent_status"] = parent.status if parent is not None else None
        all_done = bool(children) and counts["done"] == len(children)
        status = "running"
        success = None
        if self.data["fatal_error"] or (parent is not None and parent.status == "failed"):
            status, success = "failed", False
            self.data["error"] = self.data["error"] or (parent.result if parent else None)
        elif parent is not None and parent.status == "done":
            success = all_done and self.data["delivery_approved"] is True
            status = "done" if success else "failed"
            if not success:
                self.data["error"] = "Parent completed without all subtasks and recorded delivery approval"
        elif self.data["delivery_approved"] is False:
            status, success = "declined", False
        elif self.data["output_ready_at"] is not None and all_done:
            status = "awaiting_delivery"
        elif room.pause is not None:
            status = "waiting_for_human"
        self.data["status"], self.data["overall_success"] = status, success
        if success is not None and self.data["finished_at"] is None:
            self.data["finished_at"] = self._now()
        end = self.data["output_ready_at"] or self.data["finished_at"] or self._now()
        self.data["execution_time_ms"] = self._elapsed(self.data["assigned_at"], end)
        if self.data["output_ready_at"] and self.data["delivery_decided_at"]:
            self.data["delivery_wait_ms"] = self._elapsed(
                self.data["output_ready_at"], self.data["delivery_decided_at"],
            )

    def save(self) -> None:
        self.data["last_updated_at"] = self._now()
        _write_json(self.path, self.data)

    def _now(self) -> str:
        return self.clock.now().isoformat(timespec="microseconds")

    def _elapsed(self, start: str, end: str) -> float | None:
        try:
            return _milliseconds(start, end)
        except EvaluationError:
            self.data["timing_incomplete"] = True
            return None

    def _recover_timing(self) -> None:
        metrics = self.data["stage_metrics"].values()
        if self.data.get("turn_running") or any(metric.get("running") for metric in metrics):
            self.data["timing_incomplete"] = True
            self.data["turn_running"] = False
            for metric in metrics:
                metric["running"] = False
            self.save()


def load_reports(directory: str | Path) -> list[dict[str, Any]]:
    directory = Path(directory)
    if not directory.is_dir():
        raise EvaluationError(f"Evaluation directory does not exist: {directory}")
    reports = []
    for path in sorted(directory.glob("*/eval_*.json")):
        data = _read_json(path)
        _validate_report(data, room_id=path.parent.name, run_id=path.stem)
        reports.append(data)
    return reports


def load_request_report(room_id: str, request_id: str, assigned_at: str, *,
                        directory: str | Path | None = None) -> dict[str, Any] | None:
    """Read one run using its original request identity."""
    if directory is None:
        from src.session import store
        directory = store.data_root().parent / "evaluations"
    room_id = _safe_id(room_id)
    run_id = _request_run_id(room_id, request_id, assigned_at)
    path = Path(directory) / room_id / f"{run_id}.json"
    if not path.is_file():
        return None
    data = _read_json(path)
    _validate_report(data, room_id=room_id, run_id=run_id)
    if data.get("request_id") != request_id or data.get("assigned_at") != assigned_at:
        raise EvaluationError("Evaluation report does not match the request identity")
    return data


def _validate_report(
    report: Mapping[str, Any], *, room_id: str | None = None, run_id: str | None = None,
) -> None:
    if type(report.get("schema_version")) is not int or report["schema_version"] != 1:
        raise EvaluationError("Evaluation report version must be 1")
    report_room = _safe_id(report.get("room_id"))
    report_run = _safe_id(report.get("run_id"))
    if (room_id is not None and report_room != room_id) or (run_id is not None and report_run != run_id):
        raise EvaluationError("Evaluation report identity does not match its path")
    if report.get("completion_basis") != "workflow_status":
        raise EvaluationError("Evaluation report must measure workflow status")
    success = report.get("overall_success")
    if success is not None and type(success) is not bool:
        raise EvaluationError("overall_success must be boolean or null")
    status = report.get("status")
    if not isinstance(status, str) or status not in TERMINAL_STATUSES | {
        "running", "waiting_for_human", "awaiting_delivery",
    }:
        raise EvaluationError("Unknown evaluation status")
    if (success is True and status != "done") or (success is False and status not in TERMINAL_STATUSES):
        raise EvaluationError("Evaluation status and success disagree")
    if status in {"done", "failed", "declined"} and success is None:
        raise EvaluationError("Completed evaluation must have boolean success")
    counts = report.get("task_counts")
    names = ("pending", "running", "blocked", "done", "failed")
    if not isinstance(counts, Mapping) or any(type(counts.get(name)) is not int or counts[name] < 0
                                              for name in ("total", *names)):
        raise EvaluationError("Task counts must be non-negative integers")
    if counts["total"] != sum(counts[name] for name in names):
        raise EvaluationError("Task counts do not add up")
    children = report.get("subtasks")
    if not isinstance(children, list) or len(children) != counts["total"]:
        raise EvaluationError("Subtask records do not match task counts")
    if any(not isinstance(item, Mapping) or item.get("status") not in names for item in children):
        raise EvaluationError("Invalid subtask in evaluation report")
    actual = Counter(item.get("status") for item in children)
    if any(actual[name] != counts[name] for name in names):
        raise EvaluationError("Subtask statuses do not match task counts")
    if success is True and (
        counts["total"] == 0 or counts["done"] != counts["total"] or report.get("delivery_approved") is not True
    ):
        raise EvaluationError("Successful evaluation requires completed work and delivery approval")
    value = report.get("execution_time_ms")
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
        raise EvaluationError("Execution time must be finite and non-negative")
    if "qa_timing" in report:
        _validate_qa_timing(report["qa_timing"])
    revision_count = report.get("revision_count")
    if revision_count is not None and (type(revision_count) is not int or revision_count < 0):
        raise EvaluationError("Revision count must be a non-negative integer or null")


def _validate_qa_timing(value: Any) -> None:
    if (not isinstance(value, Mapping) or value.get("requested") not in _QA_STRATEGIES
            or "applied" not in value or value["applied"] not in (*_QA_STRATEGIES, None)
            or value.get("source") not in _QA_SOURCES):
        raise EvaluationError("QA timing requires a valid request, applied strategy, and source")


def _unique_reports(reports: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    unique = {}
    for report in reports:
        _validate_report(report)
        key = (report["room_id"], report["run_id"])
        if key in unique:
            raise EvaluationError("Duplicate evaluation run in summary")
        unique[key] = report
    return list(unique.values())


def _workflow_summary(reports: list[Mapping[str, Any]]) -> dict[str, Any]:
    finished = [item for item in reports if item.get("overall_success") is not None]
    success = sum(item.get("overall_success") is True for item in finished)
    subtasks = sum(item["task_counts"]["total"] for item in reports)
    completed = sum(item["task_counts"]["done"] for item in reports)
    timings = [item["execution_time_ms"] for item in finished
               if item.get("execution_time_ms") is not None and not item.get("timing_incomplete")]
    return {
        "completion_basis": "workflow_status",
        "run_count": len(reports), "finished_run_count": len(finished),
        "unfinished_run_count": len(reports) - len(finished), "successful_goal_count": success,
        "overall_completion_rate_pct": round(success / len(reports) * 100, 2) if reports else None,
        "subtask_count": subtasks, "completed_subtask_count": completed,
        "subtask_completion_rate_pct": round(completed / subtasks * 100, 2) if subtasks else None,
        "timed_run_count": len(timings),
        "mean_execution_time_ms": round(sum(timings) / len(timings), 3) if timings else None,
        "total_execution_time_ms": round(sum(timings), 3) if timings else None,
        "status_counts": dict(Counter(item["status"] for item in reports)),
    }


def summarize_reports(reports: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Include unfinished runs in the workflow completion denominator."""
    return _workflow_summary(_unique_reports(reports))


def compare_qa_timing(reports: Iterable[Mapping[str, Any]], *,
                      judgments: Mapping[str, bool] | None = None) -> dict[str, Any]:
    """Compare applied strategies, with independent judgments when supplied."""
    reports = _unique_reports(reports)
    by_run = {item["run_id"]: item for item in reports}
    if len(by_run) != len(reports):
        raise EvaluationError("QA comparison requires unique run IDs")
    judgments = judgments if judgments is not None else {}
    for run_id, judgment in judgments.items():
        report = by_run.get(run_id)
        if type(judgment) is not bool:
            raise EvaluationError("Independent first-pass judgments must be boolean")
        if (report is None or report.get("overall_success") is None
                or report.get("qa_timing", {}).get("applied") is None):
            raise EvaluationError(f"Independent judgment has no finished run with an applied strategy: {run_id}")

    groups = {}
    for strategy in _QA_STRATEGIES:
        runs = [item for item in reports if item.get("qa_timing", {}).get("applied") == strategy]
        workflow = _workflow_summary(runs)
        revisions = [item["revision_count"] for item in runs if item.get("revision_count") is not None
                     and item["status"] in ("done", "failed", "declined")]
        quality = [judgments[item["run_id"]] for item in runs if item["run_id"] in judgments]
        passed = sum(quality)
        groups[strategy] = {
            "run_count": len(runs),
            "finished_run_count": workflow["finished_run_count"],
            "workflow_completion_rate_pct": workflow["overall_completion_rate_pct"],
            "timed_run_count": workflow["timed_run_count"],
            "mean_execution_time_ms": workflow["mean_execution_time_ms"],
            "measured_revision_run_count": len(revisions),
            "mean_revision_count": round(sum(revisions) / len(revisions), 3) if revisions else None,
            "independently_judged_run_count": len(quality),
            "independent_first_pass_count": passed,
            "independent_first_pass_rate_pct": round(passed / len(quality) * 100, 2) if quality else None,
        }
    return {
        "completion_basis": "workflow_status",
        "independent_quality_basis": "supplied_first_pass_judgments",
        "unclassified_run_count": len(reports) - sum(group["run_count"] for group in groups.values()),
        "strategies": groups,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize recorded group-task evaluation metrics")
    parser.add_argument("--root", type=Path, default=Path("data/evaluations"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--qa-comparison", action="store_true", help="compare runs by applied QA strategy")
    parser.add_argument("--judgments", type=Path,
                        help="JSON object mapping run IDs to independent first-pass booleans")
    args = parser.parse_args(argv)
    if args.judgments and not args.qa_comparison:
        parser.error("--judgments requires --qa-comparison")
    try:
        reports = load_reports(args.root)
        if args.qa_comparison:
            judgments = _read_json(args.judgments) if args.judgments else None
            summary = compare_qa_timing(reports, judgments=judgments)
        else:
            summary = summarize_reports(reports)
        if args.output:
            _write_json(args.output, summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    except EvaluationError as exc:
        parser.exit(2, f"Evaluation error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
