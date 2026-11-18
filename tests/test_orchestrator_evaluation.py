"""Timing and completion metrics through the actual orchestration callbacks."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
from d_evaluation_clock import ManualClock
from d_test_runtime import OfflineRuntime
from src import evaluation
from src.scenario_skills import SkillConfigError


PLAN = {"type": "plan", "summary": "Create a small program", "research": "Find Python syntax",
        "code": "Draft a reply explaining the syntax", "skill": "general"}
REPLY = {"type": "reply", "content": "Stage completed with evidence"}
PASS = {"type": "review", "passed": True, "content": "The requested output exists"}
FAIL = {"type": "review", "passed": False, "content": "The required behavior is missing"}


class OrchestratorEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.clock = ManualClock()
        self.clock_patch = patch.object(evaluation, "SystemClock", return_value=self.clock)
        self.clock_patch.start()
        self.addCleanup(self.clock_patch.stop)
        self.rt = OfflineRuntime(Path(self.temp.name) / "runtime")
        self.rt.__enter__()
        self.addCleanup(self.rt.__exit__, None, None, None)
        self.rt.api.now_iso = lambda: self.clock.now().isoformat(timespec="microseconds")

    def after(self, value, seconds):
        def action():
            self.clock.advance(seconds)
            if isinstance(value, Exception):
                raise value
            return value
        return action

    def happy(self):
        self.rt.queue("planner", self.after(PLAN, 1))
        self.rt.queue("researcher", self.after(REPLY, 1))
        self.rt.queue("coder", self.after(REPLY, 2))
        self.rt.queue("reviewer", self.after(PASS, 3))

    def reports(self):
        return evaluation.load_reports(self.rt.root / "evaluations")

    def report(self):
        reports = self.reports()
        if len(reports) == 1:
            return reports[0]
        parent = self.rt.group().parent.id
        return next(item for item in reports if item["parent_id"] == parent)

    def test_generated_output_and_delivery_have_distinct_timers(self):
        self.happy()
        self.rt.send()
        before = self.report()
        self.assertEqual(before["status"], "awaiting_delivery")
        self.assertIsNone(before["overall_success"])
        self.assertEqual(before["skill_id"], "general")
        self.assertEqual(before["execution_time_ms"], 7000)
        self.assertEqual(before["active_time_ms"], 7000)
        self.assertEqual(before["task_counts"]["total"], 3)
        self.assertEqual([item["active_time_ms"] for item in before["subtasks"]], [1000, 2000, 3000])
        self.clock.advance(120)
        self.rt.answer()
        report = self.report()
        self.assertTrue(report["overall_success"])
        self.assertEqual(report["status"], "done")
        self.assertEqual(report["run_id"], before["run_id"])
        self.assertEqual(report["execution_time_ms"], 7000)
        self.assertEqual(report["delivery_wait_ms"], 120000)
        self.assertEqual(len(self.reports()), 1)

    def test_coder_clarification_survives_module_reload_without_duplicate_run(self):
        self.happy()
        self.rt.responses["agent:coder"].appendleft(self.after({"type": "pause", "question": "Which file name?"}, 1))
        self.rt.send()
        before = self.report()
        self.assertEqual(before["status"], "waiting_for_human")
        self.assertEqual(before["active_time_ms"], 3000)
        self.clock.advance(60)
        self.rt.reload_orchestrator()
        self.rt.answer("hello.py")
        report = self.report()
        self.assertEqual(report["run_id"], before["run_id"])
        self.assertEqual(report["execution_time_ms"], 68000)
        self.assertEqual(report["active_time_ms"], 8000)
        self.assertEqual(report["subtasks"][1]["active_time_ms"], 3000)
        self.assertEqual(report["subtasks"][1]["execution_count"], 2)
        self.assertEqual(report["subtask_completion_rate_pct"], 100)
        self.rt.answer()
        self.assertTrue(self.report()["overall_success"])
        self.assertEqual(len(self.reports()), 1)

    def test_planner_clarification_keeps_original_assignment_timestamp(self):
        self.happy()
        self.rt.responses["agent:planner"].appendleft(self.after({"type": "pause", "question": "What output?"}, 2))
        self.rt.send()
        first = self.report()
        self.assertIsNone(first["parent_id"])
        self.clock.advance(15)
        self.rt.answer("A hello program")
        report = self.report()
        self.assertEqual(report["request_id"], first["request_id"])
        self.assertEqual(report["run_id"], first["run_id"])
        self.assertEqual(report["execution_time_ms"], 24000)
        self.assertEqual(report["active_time_ms"], 9000)
        self.assertEqual(report["stage_metrics"]["planner"]["active_time_ms"], 3000)
        self.assertFalse(report["timing_incomplete"])

    def test_approved_tool_time_is_included_in_its_worker(self):
        self.happy()
        tool = {"type": "tool", "name": "delete_file", "args": {"path": "draft.md"}}
        self.rt.responses["agent:coder"].appendleft(self.after(tool, 1))
        self.rt.send()
        self.clock.advance(60)
        original = self.rt.orch.run_tool
        def run(agent, name, args, **kwargs):
            if name == "delete_file":
                self.clock.advance(5)
            return original(agent, name, args, **kwargs)
        with patch.object(self.rt.orch, "run_tool", side_effect=run):
            self.rt.answer()
        report = self.report()
        self.assertEqual(report["execution_time_ms"], 73000)
        self.assertEqual(report["active_time_ms"], 13000)
        self.assertEqual(report["subtasks"][1]["active_time_ms"], 8000)
        deletes = [call for call in self.rt.tool_calls if call[1] == "delete_file"]
        self.assertEqual(len(deletes), 1)
        self.assertTrue(deletes[0][3])

    def test_denied_tool_does_not_automatically_fail_the_goal(self):
        self.happy()
        self.rt.responses["agent:coder"].appendleft(self.after({"type": "tool", "name": "git_push", "args": {}}, 1))
        self.rt.send()
        self.rt.answer("no")
        self.assertEqual(self.report()["status"], "awaiting_delivery")
        self.assertFalse(any(call[1] == "git_push" for call in self.rt.tool_calls))
        self.rt.answer()
        self.assertTrue(self.report()["overall_success"])

    def test_two_failed_reviews_stay_failed_after_delivery_yes(self):
        self.happy()
        self.rt.responses["agent:reviewer"].clear()
        self.rt.queue("reviewer", self.after(FAIL, 3), self.after(FAIL, 5))
        self.rt.queue("coder", self.after(REPLY, 4))
        self.rt.send()
        before = self.report()
        self.assertFalse(before["overall_success"])
        self.assertEqual(before["subtask_completion_rate_pct"], 66.67)
        self.assertEqual(before["subtasks"][1]["active_time_ms"], 6000)
        self.assertEqual(before["subtasks"][2]["active_time_ms"], 8000)
        self.clock.advance(30)
        self.rt.answer()
        report = self.report()
        self.assertEqual(len(self.reports()), 1)
        self.assertEqual(report["execution_time_ms"], 16000)
        self.assertEqual(report["delivery_wait_ms"], 30000)
        self.assertFalse(report["overall_success"])
        self.assertEqual(report["status"], "failed")

    def test_rejected_then_successful_review_counts_same_three_subtasks(self):
        self.happy()
        self.rt.responses["agent:reviewer"].appendleft(self.after(FAIL, 3))
        self.rt.queue("coder", self.after(REPLY, 4))
        self.rt.send()
        self.rt.answer()
        report = self.report()
        self.assertEqual(report["task_counts"]["total"], 3)
        self.assertEqual(report["task_counts"]["done"], 3)
        self.assertEqual(report["subtasks"][1]["execution_count"], 2)
        self.assertEqual(report["subtasks"][2]["execution_count"], 2)
        self.assertTrue(report["overall_success"])

    def test_llm_failure_records_time_and_blocks_dependents(self):
        self.rt.queue("planner", self.after(PLAN, 1))
        self.rt.queue("researcher", self.after(self.rt.LLMError("Service unavailable"), 4))
        self.rt.send()
        report = self.report()
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["overall_success"])
        self.assertEqual(report["execution_time_ms"], 5000)
        self.assertEqual(report["task_counts"]["failed"], 1)
        self.assertEqual(report["task_counts"]["blocked"], 2)
        self.assertEqual(report["subtask_completion_rate_pct"], 0)

    def test_episode_storage_failure_does_not_undo_confirmed_delivery(self):
        self.happy()
        self.rt.send()
        with patch.object(self.rt.orch, "record_plan", side_effect=OSError("Episode write failed")):
            self.rt.answer()
        report = self.report()
        self.assertEqual(report["parent_status"], "done")
        self.assertTrue(report["overall_success"])
        self.assertEqual(report["status"], "done")

    def test_ui_stop_and_continue_reuse_the_measured_run(self):
        self.happy()
        def stop():
            self.clock.advance(1)
            self.rt.orch._stops["room_group"].set()
            return REPLY
        self.rt.responses["agent:coder"].appendleft(stop)
        self.rt.send()
        before = self.report()
        self.assertEqual(before["status"], "interrupted")
        self.assertIsNone(before["overall_success"])
        self.clock.advance(10)
        self.rt.send("continue")
        self.rt.answer()
        report = self.report()
        self.assertEqual(report["run_id"], before["run_id"])
        self.assertEqual(report["execution_time_ms"], 18000)
        self.assertEqual(report["active_time_ms"], 8000)
        self.assertEqual(len(self.reports()), 1)

    def test_restored_preplan_history_cannot_reuse_stopped_evaluation(self):
        def stop():
            self.clock.advance(1)
            self.rt.orch._stops["room_group"].set()
            return PLAN

        self.rt.queue("planner", stop)
        self.rt.send()
        before = self.report()
        self.assertIsNone(before["parent_id"])
        self.assertEqual(before["status"], "interrupted")
        # History clears the resume file and live tasks, even when it restores
        # the exact message IDs from an archived transcript.
        self.rt.orch._pending_path("room_group").unlink()
        self.rt.tasks["room_group"] = []
        self.rt.send("continue")

        self.assertEqual(len(self.rt.calls), 1)
        self.assertEqual(self.reports(), [before])
        self.assertEqual(self.rt.api.list_tasks("room_group"), [])

    def test_new_task_gets_a_separate_report_and_batch_rates(self):
        self.happy()
        self.rt.send()
        self.rt.answer()
        first = self.report()["run_id"]
        self.rt.queue("planner", self.after(PLAN, 1))
        self.rt.queue("researcher", self.after(self.rt.LLMError("No evidence"), 2))
        self.rt.send("A second task")
        reports = self.reports()
        self.assertEqual(len(reports), 2)
        self.assertNotEqual(self.report()["run_id"], first)
        summary = evaluation.summarize_reports(reports)
        self.assertEqual(summary["overall_completion_rate_pct"], 50)
        self.assertEqual(summary["subtask_completion_rate_pct"], 50)

    def test_invalid_skill_is_a_failed_run_with_no_created_subtasks(self):
        with patch.object(self.rt.orch.SkillCatalog, "from_directory", side_effect=SkillConfigError("Invalid configuration")):
            self.rt.send()
        report = self.report()
        self.assertFalse(report["overall_success"])
        self.assertEqual(report["task_counts"]["total"], 0)
        self.assertIsNone(report["subtask_completion_rate_pct"])

    def test_private_chat_does_not_create_group_evaluation_records(self):
        self.rt.queue("researcher", REPLY)
        self.rt.send("Research this topic", room="room_private_researcher")
        self.assertFalse((self.rt.root / "evaluations").exists())


if __name__ == "__main__":
    unittest.main()
