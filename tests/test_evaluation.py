"""Completion rates, durable run identity, and measured interval semantics."""

from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
from d_evaluation_clock import ManualClock
from d_test_runtime import OfflineRuntime
from src.evaluation import (
    EvaluationError, EvaluationRecorder, compare_qa_timing, load_reports, load_request_report,
    main, summarize_reports,
)
from src.task_dispatcher import TaskDispatcher


PLAN = {"type": "plan", "summary": "Create the output", "research": "Find evidence", "code": "Create output"}


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rt = OfflineRuntime(self.root / "runtime")
        self.rt.__enter__()
        self.addCleanup(self.rt.__exit__, None, None, None)
        self.clock = ManualClock()
        self.rt.api.now_iso = lambda: self.clock.now().isoformat(timespec="microseconds")
        self.directory = self.root / "evaluations"
        self.message = self.rt.api.post_message("room_group", self.rt.human, "chat", "Create output")
        self.rec = self.open(self.message)
        self.rec.begin_turn()

    def open(self, message, *, request_id=None):
        return EvaluationRecorder.open_for_turn(
            "room_group", message, backend=self.rt.api, directory=self.directory, clock=self.clock,
            request_id=request_id,
        )

    def plan(self):
        self.rec.begin_stage("planner")
        self.clock.advance(1)
        self.rec.end_stage("planner")
        dispatcher = TaskDispatcher("room_group", backend=self.rt.api)
        group = dispatcher.create(PLAN)
        self.rec.bind_parent(group.parent.id, skill_id="code_task")
        return dispatcher

    def finish_workers(self, dispatcher):
        for duration in (1, 2, 3):
            task = dispatcher.start_next()
            self.rec.begin_stage(task.id)
            self.clock.advance(duration)
            dispatcher.complete(task.id, "Completed with evidence")
            self.rec.end_stage(task.id)
        self.rec.output_ready()

    def test_parent_is_excluded_from_subtask_denominator(self):
        dispatcher = self.plan()
        self.finish_workers(dispatcher)
        report = self.rec.finish_turn()
        self.assertEqual(report["task_counts"]["total"], 3)
        self.assertEqual(report["task_counts"]["done"], 3)
        self.assertEqual(report["subtask_completion_rate_pct"], 100.0)
        self.assertEqual(report["status"], "awaiting_delivery")
        self.assertIsNone(report["overall_success"])
        self.assertEqual([task["active_time_ms"] for task in report["subtasks"]], [1000, 2000, 3000])
        self.assertEqual(report["stage_metrics"]["planner"]["active_time_ms"], 1000)
        self.assertEqual(report["active_time_ms"], 7000)
        self.assertEqual(report["execution_time_ms"], 7000)

    def test_empty_and_pending_cases_do_not_claim_completion(self):
        empty = self.rec.finish_turn()
        self.assertEqual(empty["task_counts"]["total"], 0)
        self.assertIsNone(empty["subtask_completion_rate_pct"])
        self.assertIsNone(empty["overall_success"])
        dispatcher = self.plan()
        pending = self.rec.finish_turn()
        self.assertEqual(pending["task_counts"]["pending"], 3)
        self.assertEqual(pending["subtask_completion_rate_pct"], 0)
        self.assertIsNone(pending["overall_success"])

    def test_delivery_wait_is_separate_from_result_generation(self):
        dispatcher = self.plan()
        self.finish_workers(dispatcher)
        before = self.rec.finish_turn()
        self.clock.advance(120)
        message = self.rt.api.post_message("room_group", self.rt.human, "chat", "Confirm")
        resumed = self.open(message, request_id=self.message.id)
        self.assertEqual(resumed.data["run_id"], before["run_id"])
        resumed.begin_turn()
        resumed.delivery_decision(True)
        self.clock.advance(0.5)
        dispatcher.finish_after_approval(True)
        report = resumed.finish_turn()
        self.assertTrue(report["overall_success"])
        self.assertEqual(report["execution_time_ms"], 7000)
        self.assertEqual(report["delivery_wait_ms"], 120000)
        self.assertEqual(report["active_time_ms"], 7500)
        self.assertFalse((resumed.directory / "active.json").exists())

    def test_failed_stage_preserves_partial_completion(self):
        dispatcher = self.plan()
        task = dispatcher.start_next()
        dispatcher.complete(task.id, "Research evidence")
        task = dispatcher.start_next()
        dispatcher.fail(task.id, "Code execution failed")
        report = self.rec.finish_turn()
        self.assertEqual(report["task_counts"], {"total": 3, "pending": 0, "running": 0, "blocked": 1, "done": 1, "failed": 1})
        self.assertEqual(report["subtask_completion_rate_pct"], 33.33)
        self.assertFalse(report["overall_success"])
        self.assertEqual(report["status"], "failed")
        self.assertIn("Code execution failed", report["error"])

    def test_declined_delivery_is_not_an_overall_success(self):
        dispatcher = self.plan()
        self.finish_workers(dispatcher)
        self.rec.delivery_decision(False)
        dispatcher.decline_delivery()
        report = self.rec.finish_turn()
        self.assertEqual(report["status"], "declined")
        self.assertFalse(report["overall_success"])
        self.assertEqual(report["subtask_completion_rate_pct"], 100)

    def test_parent_done_with_incomplete_children_is_not_a_success(self):
        dispatcher = self.plan()
        parent = dispatcher.snapshot().parent
        parent.status = "done"
        self.rt.api.upsert_task(parent)
        report = self.rec.finish_turn()
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["overall_success"])
        self.assertEqual(report["task_counts"]["pending"], 3)

    def test_unrelated_tasks_in_same_room_are_not_counted(self):
        dispatcher = self.plan()
        other = TaskDispatcher("room_group", backend=self.rt.api)
        other.create(PLAN)
        report = self.rec.finish_turn()
        self.assertEqual(report["task_counts"]["total"], 3)
        self.assertEqual({item["id"] for item in report["subtasks"]}, {task.id for task in dispatcher.snapshot().children})

    def test_recording_never_changes_task_states(self):
        self.plan()
        before = [task.to_dict() for task in self.rt.api.list_tasks("room_group")]
        self.clock.advance(2)
        self.rec.finish_turn()
        self.assertEqual(before, [task.to_dict() for task in self.rt.api.list_tasks("room_group")])

    def test_request_timestamp_resolution_is_exposed(self):
        self.rt.api.now_iso = lambda: self.clock.now().isoformat(timespec="seconds")
        message = self.rt.api.post_message("room_group", self.rt.human, "chat", "A second task")
        rec = self.open(message)
        self.assertEqual(rec.data["assignment_time_resolution_ms"], 1000)

    def test_archived_unfinished_conversation_is_marked_incomplete(self):
        self.plan()
        self.rec.finish_turn()
        old_id = self.rec.data["run_id"]
        self.rt.messages["room_group"] = []
        message = self.rt.api.post_message("room_group", self.rt.human, "chat", "A new task")
        current = self.open(message)
        reports = load_reports(self.directory)
        old = next(item for item in reports if item["run_id"] == old_id)
        self.assertEqual(old["status"], "interrupted")
        self.assertFalse(old["overall_success"])
        self.assertTrue(old["timing_incomplete"])
        self.assertIsNone(old["execution_time_ms"])
        self.assertNotEqual(current.data["run_id"], old_id)

    def test_repeat_timer_start_is_rejected_instead_of_double_counted(self):
        with self.assertRaises(EvaluationError):
            self.rec.begin_turn()
        self.rec.begin_stage("planner")
        with self.assertRaises(EvaluationError):
            self.rec.begin_stage("planner")

    def test_binding_to_a_different_parent_is_rejected(self):
        self.plan()
        other = TaskDispatcher("room_group", backend=self.rt.api)
        group = other.create(PLAN)
        with self.assertRaises(EvaluationError):
            self.rec.bind_parent(group.parent.id)

    def test_parent_can_use_another_coordinator_and_repeated_assignees(self):
        self.rec.begin_stage("planner")
        self.clock.advance(1)
        self.rec.end_stage("planner")
        dispatcher = TaskDispatcher("room_group", backend=self.rt.api)
        group = dispatcher.create(PLAN)
        # Session task rows are the recorder's contract; no graph topology is needed here.
        parent = self.rt.api.upsert_task(replace(group.parent, assignee="agent:reviewer"))
        follow_up = self.rt.api.upsert_task(replace(group.code, id="", title="Release the output"))
        self.rec.bind_parent(parent.id, skill_id="code_task")
        for duration, task in enumerate((*group.children, follow_up), 1):
            self.rec.begin_stage(task.id)
            self.clock.advance(duration)
            self.rt.api.upsert_task(replace(task, status="done", result="Completed"))
            self.rec.end_stage(task.id)
        self.rec.output_ready()
        self.rec.delivery_decision(True)
        self.rt.api.upsert_task(replace(parent, status="done"))

        report = self.rec.finish_turn()
        self.assertTrue(report["overall_success"])
        self.assertFalse(report["timing_incomplete"])
        self.assertEqual(report["task_counts"]["done"], 4)
        self.assertEqual(report["task_counts"]["total"], 4)
        self.assertEqual(report["execution_time_ms"], 11000)
        activities = {item["id"]: item["active_time_ms"] for item in report["subtasks"]}
        self.assertEqual(activities[group.code.id], 2000)
        self.assertEqual(activities[follow_up.id], 4000)

    def test_parent_binding_rejects_workers_and_non_agent_assignees(self):
        dispatcher = TaskDispatcher("room_group", backend=self.rt.api)
        group = dispatcher.create(PLAN)
        with self.assertRaisesRegex(EvaluationError, "root task"):
            self.rec.bind_parent(group.code.id)
        for assignee in (None, self.rt.human.id, "agent:outside"):
            with self.subTest(assignee=assignee):
                self.rt.api.upsert_task(replace(group.parent, assignee=assignee))
                with self.assertRaisesRegex(EvaluationError, "assigned to an agent in this room"):
                    self.rec.bind_parent(group.parent.id)
        self.assertIsNone(self.rec.data["parent_id"])

    def test_empty_summary_has_no_invented_success_rate(self):
        summary = summarize_reports([])
        self.assertEqual(summary["run_count"], 0)
        self.assertIsNone(summary["overall_completion_rate_pct"])
        self.assertIsNone(summary["subtask_completion_rate_pct"])
        self.assertIsNone(summary["mean_execution_time_ms"])

    def test_summary_counts_unfinished_runs_and_weights_actual_subtasks(self):
        dispatcher = self.plan()
        self.finish_workers(dispatcher)
        self.rec.delivery_decision(True)
        dispatcher.finish_after_approval(True)
        success = self.rec.finish_turn()
        failed = copy.deepcopy(success)
        failed.update(run_id="eval_failed", status="failed", overall_success=False, execution_time_ms=3000)
        failed["task_counts"] = {"total": 3, "done": 1, "failed": 1, "blocked": 1, "running": 0, "pending": 0}
        for child, status in zip(failed["subtasks"], ("done", "failed", "blocked")):
            child["status"] = status
        waiting = copy.deepcopy(success)
        waiting.update(run_id="eval_waiting", status="awaiting_delivery", overall_success=None)
        waiting["task_counts"] = {"total": 2, "done": 0, "failed": 0, "blocked": 0, "running": 0, "pending": 2}
        waiting["subtasks"] = waiting["subtasks"][:2]
        for child in waiting["subtasks"]:
            child["status"] = "pending"
        summary = summarize_reports([success, failed, waiting])
        self.assertEqual(summary["finished_run_count"], 2)
        self.assertEqual(summary["unfinished_run_count"], 1)
        self.assertEqual(summary["overall_completion_rate_pct"], 33.33)
        self.assertEqual(summary["subtask_completion_rate_pct"], 50)
        self.assertEqual(summary["mean_execution_time_ms"], 5000)
        with self.assertRaises(EvaluationError):
            summarize_reports([success, success])

    def test_invalid_boolean_counts_and_nonfinite_times_are_rejected(self):
        report = self.rec.finish_turn()
        invalid = []
        bad = copy.deepcopy(report)
        bad["overall_success"] = "false"
        invalid.append(bad)
        bad = copy.deepcopy(report)
        bad["task_counts"]["total"] = 10
        invalid.append(bad)
        bad = copy.deepcopy(report)
        bad["execution_time_ms"] = float("nan")
        invalid.append(bad)
        for bad in invalid:
            with self.subTest(report=bad), self.assertRaises(EvaluationError):
                summarize_reports([bad])

    def test_cli_writes_summary_from_persisted_runs(self):
        dispatcher = self.plan()
        self.finish_workers(dispatcher)
        self.rec.delivery_decision(True)
        dispatcher.finish_after_approval(True)
        self.rec.finish_turn()
        output = self.root / "summary.json"
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            self.assertEqual(main(["--root", str(self.directory), "--output", str(output)]), 0)
        summary = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(summary["overall_completion_rate_pct"], 100)
        self.assertEqual(summary, json.loads(buffer.getvalue()))

    def test_qa_timing_and_revisions_survive_a_resume(self):
        self.plan()
        self.rec.set_qa_timing("early", "early", "feedback")
        self.rec.record_revision()
        first_report = self.rec.finish_turn()
        self.assertEqual(first_report["revision_count"], 1)

        resumed = self.open(self.message)
        resumed.set_qa_timing("early", "early", "feedback")
        with self.assertRaisesRegex(EvaluationError, "original QA timing"):
            resumed.set_qa_timing("standard", "standard", "override")
        resumed.record_revision()
        report = load_request_report("room_group", self.message.id, self.message.created_at,
                                     directory=self.directory)
        self.assertEqual(report["qa_timing"], {"requested": "early", "applied": "early", "source": "feedback"})
        self.assertEqual(report["revision_count"], 2)
        self.assertIsNone(load_request_report("room_group", self.message.id, "2026-01-01T00:00:00+08:00",
                                              directory=self.directory))

    def test_qa_comparison_keeps_workflow_and_independent_judgments_separate(self):
        dispatcher = self.plan()
        self.rec.set_qa_timing("early", "early", "override")
        self.rec.record_revision()
        self.finish_workers(dispatcher)
        self.rec.delivery_decision(True)
        dispatcher.finish_after_approval(True)
        early = self.rec.finish_turn()

        standard = copy.deepcopy(early)
        standard.update(run_id="eval_standard", status="declined", overall_success=False,
                        revision_count=0, delivery_approved=False)
        standard["qa_timing"] = {"requested": "standard", "applied": "standard", "source": "default"}
        unavailable = copy.deepcopy(early)
        unavailable.update(run_id="eval_ineligible")
        unavailable["qa_timing"]["applied"] = None
        legacy = copy.deepcopy(standard)
        legacy.update(run_id="eval_old")
        del legacy["qa_timing"], legacy["revision_count"]

        summary = compare_qa_timing([early, standard, unavailable, legacy],
                                    judgments={early["run_id"]: False, standard["run_id"]: True})
        self.assertEqual(summary["unclassified_run_count"], 2)
        early_result = summary["strategies"]["early"]
        standard_result = summary["strategies"]["standard"]
        self.assertEqual(early_result["workflow_completion_rate_pct"], 100)
        self.assertEqual(early_result["independent_first_pass_rate_pct"], 0)
        self.assertEqual(early_result["mean_revision_count"], 1)
        self.assertEqual(standard_result["workflow_completion_rate_pct"], 0)
        self.assertEqual(standard_result["independent_first_pass_rate_pct"], 100)
        self.assertEqual(standard_result["mean_revision_count"], 0)
        self.assertIsNone(compare_qa_timing([early])["strategies"]["early"]["independent_first_pass_rate_pct"])
        with self.assertRaisesRegex(EvaluationError, "must be boolean"):
            compare_qa_timing([early], judgments={early["run_id"]: "false"})
        with self.assertRaisesRegex(EvaluationError, "no finished run"):
            compare_qa_timing([early], judgments={"eval_missing": False})

    def test_cli_comparison_accepts_independent_judgments(self):
        dispatcher = self.plan()
        self.rec.set_qa_timing("standard", "standard", "override")
        self.finish_workers(dispatcher)
        self.rec.delivery_decision(True)
        dispatcher.finish_after_approval(True)
        report = self.rec.finish_turn()
        judgments = self.root / "judgments.json"
        judgments.write_text(json.dumps({report["run_id"]: False}), encoding="utf-8")
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            self.assertEqual(main(["--root", str(self.directory), "--qa-comparison",
                                   "--judgments", str(judgments)]), 0)
        stats = json.loads(buffer.getvalue())["strategies"]["standard"]
        self.assertEqual(stats["independently_judged_run_count"], 1)
        self.assertEqual(stats["independent_first_pass_count"], 0)

    def test_answer_from_a_preexisting_pause_does_not_invent_a_new_run(self):
        (self.rec.directory / "active.json").unlink()
        self.message.kind = "answer"
        self.assertIsNone(self.open(self.message))

    def test_unrelated_request_cannot_reopen_the_old_run(self):
        self.plan()
        first = self.rec.finish_turn()
        new_request = self.rt.api.post_message("room_group", self.rt.human, "chat", "Another goal")
        second = self.open(new_request, request_id=new_request.id)
        reports = {item["run_id"]: item for item in load_reports(self.directory)}
        self.assertNotEqual(first["run_id"], second.data["run_id"])
        self.assertEqual(reports[first["run_id"]]["status"], "interrupted")
        self.assertIsNone(reports[first["run_id"]]["finished_at"])
        self.assertIsNone(reports[first["run_id"]]["execution_time_ms"])
        stale_answer = copy.copy(new_request)
        stale_answer.kind = "answer"
        self.assertIsNone(self.open(stale_answer, request_id=self.message.id))
        self.assertEqual(self.open(new_request).data["run_id"], second.data["run_id"])

    def test_repeated_handler_does_not_create_another_report_after_failure(self):
        self.rec.fail("Planner produced no usable result")
        self.rec.finish_turn()
        self.assertIsNone(self.open(self.message))
        self.assertEqual(len(load_reports(self.directory)), 1)

    def test_parent_done_without_delivery_approval_is_not_a_success(self):
        dispatcher = self.plan()
        self.finish_workers(dispatcher)
        dispatcher.finish_after_approval(True)
        report = self.rec.finish_turn()
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["overall_success"])

    def test_unclosed_timer_marks_recovered_timing_as_incomplete(self):
        self.rec.begin_stage("planner")
        self.clock.advance(5)
        recovered = self.open(self.message)
        self.assertEqual(recovered.data["run_id"], self.rec.data["run_id"])
        self.assertTrue(recovered.data["timing_incomplete"])
        self.assertFalse(recovered.data["stage_metrics"]["planner"]["running"])

    def test_unclosed_turn_between_stages_marks_timing_incomplete(self):
        self.clock.advance(5)
        recovered = self.open(self.message)
        self.assertEqual(recovered.data["run_id"], self.rec.data["run_id"])
        self.assertTrue(recovered.data["timing_incomplete"])
        self.assertFalse(recovered.data["turn_running"])
        self.assertEqual(recovered.data["stage_metrics"], {})

    def test_backwards_wall_clock_leaves_execution_time_unknown(self):
        self.clock.advance(-1)
        self.rec.fail("Failure after the wall clock changed")
        report = self.rec.finish_turn()
        self.assertTrue(report["timing_incomplete"])
        self.assertIsNone(report["execution_time_ms"])
        self.assertEqual(summarize_reports([report])["timed_run_count"], 0)


if __name__ == "__main__":
    unittest.main()
