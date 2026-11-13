"""Offline integration tests: real orchestration + dispatcher + supplied API.

Run from the project root:
    python -m unittest discover -s tests -p "test_*dispatch*.py" -v
"""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

# Also allow unittest discovery when the project root is not on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
from d_test_runtime import OfflineRuntime


PLAN = {"type": "plan", "summary": "Build hello.py",
        "research": "Find Python print syntax", "code": "Write hello.py that prints Hello"}
REPLY = {"type": "reply", "content": "Done"}
PASS = {"type": "review", "passed": True, "content": "The code meets the task."}
FAIL = {"type": "review", "passed": False, "content": "Missing the required Hello output."}


class OrchestratorDispatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rt = OfflineRuntime(Path(self.temp.name))
        self.rt.__enter__()
        self.addCleanup(self.rt.__exit__, None, None, None)

    def happy(self):
        self.rt.queue("planner", PLAN)
        self.rt.queue("researcher", {"type": "reply", "content": "Use print('Hello')."})
        self.rt.queue("coder", {"type": "reply", "content": "Saved hello.py."})
        self.rt.queue("reviewer", PASS)

    def test_main_flow_uses_dispatcher_and_waits_for_delivery(self):
        self.happy()
        self.rt.send()
        g = self.rt.group()
        self.assertEqual(g.parent.status, "running")
        self.assertEqual([t.status for t in g.children], ["done"] * 3)
        self.assertEqual([c[0] for c in self.rt.calls],
                         [f"agent:{a}" for a in ("planner", "researcher", "coder", "reviewer")])
        self.assertEqual(self.rt.calls[1][2]["agent:researcher"], "running")
        self.assertEqual(self.rt.calls[1][2]["agent:coder"], "pending")
        self.assertIn("Use print('Hello').", self.rt.calls[2][1])
        self.assertIn("Saved hello.py.", self.rt.calls[3][1])
        self.assertIn("Use print('Hello').", self.rt.calls[3][1])
        self.assertIn("print('Hello')", self.rt.calls[3][1])
        self.assertEqual(self.rt.api.get_room("room_group").pause.task_id, g.parent.id)
        self.assertEqual(len([m for m in self.rt.messages["room_group"] if m.kind == "delegation"]), 3)
        for task in (g.parent, *g.children):
            self.assertTrue(any(m.task_id == task.id for m in self.rt.messages["room_group"]))
        self.rt.answer()
        self.assertEqual(self.rt.group().parent.status, "done")
        self.assertEqual(self.rt.api.get_room("room_group").status, "done")
        self.assertEqual(len(self.rt.lessons), 4)

    def test_delivery_changes_only_the_current_plan(self):
        self.happy()
        self.rt.send()
        task = copy.deepcopy(self.rt.group().parent)
        task.id = "task_other"
        task.title = "An unrelated task"
        task.status = "blocked"
        self.rt.api.upsert_task(task)
        self.rt.answer()
        other = next(t for t in self.rt.api.list_tasks("room_group") if t.id == task.id)
        self.assertEqual(other.status, "blocked")

    def test_revision_reuses_ids_and_does_not_repeat_research(self):
        self.happy()
        self.rt.responses["agent:reviewer"].clear()
        self.rt.queue("reviewer", FAIL, PASS)
        self.rt.queue("coder", {"type": "reply", "content": "Fixed the Hello output."})
        self.rt.send()
        self.assertEqual([c[0].split(":")[1] for c in self.rt.calls],
                         ["planner", "researcher", "coder", "reviewer", "coder", "reviewer"])
        self.assertEqual(len(self.rt.api.list_tasks("room_group")), 4)
        self.assertIn(FAIL["content"], self.rt.calls[4][1])
        self.rt.answer()
        self.assertEqual(self.rt.group().parent.status, "done")

    def test_two_failed_reviews_remain_failed_after_yes(self):
        self.happy()
        self.rt.responses["agent:reviewer"].clear()
        self.rt.queue("reviewer", FAIL, FAIL)
        self.rt.queue("coder", REPLY)
        self.rt.send()
        self.assertEqual(self.rt.group().parent.status, "failed")
        self.assertEqual(self.rt.group().review.status, "failed")
        self.rt.answer()
        self.assertEqual(self.rt.group().parent.status, "failed")
        self.assertEqual(self.rt.api.get_room("room_group").status, "stopped")
        self.assertEqual(self.rt.lessons, [])

    def test_plain_text_and_string_false_do_not_pass_review(self):
        for bad in ("The tests failed.", {"type": "review", "passed": "false", "content": "Failed"}):
            with self.subTest(response=bad), tempfile.TemporaryDirectory() as root:
                # Fresh runtime for each case; context managers restore imports.
                with OfflineRuntime(Path(root)) as rt:
                    rt.queue("planner", PLAN)
                    rt.queue("researcher", REPLY)
                    rt.queue("coder", REPLY, REPLY)
                    rt.queue("reviewer", bad, bad)
                    rt.send()
                    self.assertEqual(rt.group().parent.status, "failed")

    def test_human_no_or_negated_approval_never_completes_parent(self):
        self.happy()
        self.rt.send()
        self.rt.answer("not approved")
        self.assertEqual(self.rt.group().parent.status, "blocked")
        self.assertEqual(self.rt.lessons, [])
        for answer in ("not approved", "no", "not ok", "yesterday", "不可以", "不要交付"):
            self.assertFalse(self.rt.orch._approved(answer), answer)
        for answer in ("yes", " YES! ", "同意"):
            self.assertTrue(self.rt.orch._approved(answer), answer)

    def test_research_failure_prevents_coder_and_reviewer(self):
        self.rt.queue("planner", PLAN)
        self.rt.queue("researcher", self.rt.LLMError("Model unavailable"))
        self.rt.send()
        self.assertEqual([t.status for t in self.rt.group().children], ["failed", "blocked", "blocked"])
        self.assertEqual(self.rt.group().parent.status, "failed")
        self.assertEqual(len(self.rt.calls), 2)

    def test_coder_failure_preserves_completed_research(self):
        self.rt.queue("planner", PLAN)
        self.rt.queue("researcher", REPLY)
        self.rt.queue("coder", self.rt.LLMError("Cannot generate code"))
        self.rt.send()
        self.assertEqual([t.status for t in self.rt.group().children], ["done", "failed", "blocked"])
        self.assertEqual(len(self.rt.calls), 3)

    def test_empty_result_is_failed_instead_of_completed(self):
        self.rt.queue("planner", PLAN)
        self.rt.queue("researcher", {"type": "reply", "content": ""})
        self.rt.send()
        self.assertEqual(self.rt.group().research.status, "failed")

    def test_coder_clarification_resumes_same_plan_after_module_reload(self):
        self.happy()
        self.rt.responses["agent:coder"].clear()
        self.rt.queue("coder", {"type": "pause", "question": "Which file name?"}, REPLY)
        self.rt.send()
        before = self.rt.group()
        self.assertEqual(before.code.status, "blocked")
        self.assertEqual(self.rt.api.get_room("room_group").pause.task_id, before.code.id)
        self.rt.reload_orchestrator()
        self.rt.answer("hello.py")
        after = self.rt.group()
        self.assertEqual([t.id for t in before.children], [t.id for t in after.children])
        self.assertEqual(after.review.status, "done")
        self.assertEqual(sum(c[0] == "agent:planner" for c in self.rt.calls), 1)
        self.assertEqual(sum(c[0] == "agent:researcher" for c in self.rt.calls), 1)
        self.assertIn("Human clarification: hello.py", self.rt.calls[-2][1])
        self.rt.answer()
        self.assertEqual(self.rt.group().parent.status, "done")

    def test_tool_approval_runs_once_and_returns_to_review(self):
        self.happy()
        self.rt.responses["agent:coder"].clear()
        self.rt.queue("coder", {"type": "tool", "name": "delete_file", "args": {"path": "draft.md"}}, REPLY)
        self.rt.send()
        task_id = self.rt.group().code.id
        self.assertEqual(self.rt.group().code.status, "blocked")
        self.assertFalse(any(c[1] == "delete_file" for c in self.rt.tool_calls))
        self.rt.reload_orchestrator()
        self.rt.answer()
        deletes = [c for c in self.rt.tool_calls if c[1] == "delete_file"]
        self.assertEqual(len(deletes), 1)
        self.assertTrue(deletes[0][3])
        self.assertEqual(self.rt.group().review.status, "done")
        self.assertIn("Result from approved delete_file", self.rt.calls[-2][1])
        self.assertTrue(any(m.kind == "tool_result" and m.task_id == task_id
                            for m in self.rt.messages["room_group"]))
        self.rt.answer()
        self.assertEqual(self.rt.group().parent.status, "done")

    def test_tool_denial_is_passed_to_same_coder_without_running_tool(self):
        self.happy()
        self.rt.responses["agent:coder"].clear()
        self.rt.queue("coder", {"type": "tool", "name": "git_push", "args": {}}, REPLY)
        self.rt.send()
        self.rt.answer("no")
        self.assertFalse(any(c[1] == "git_push" for c in self.rt.tool_calls))
        self.assertIn("human denied git_push", self.rt.calls[-2][1])
        self.assertEqual(self.rt.group().review.status, "done")

    def test_planner_can_ask_before_creating_tasks(self):
        self.happy()
        self.rt.responses["agent:planner"].appendleft({"type": "pause", "question": "What output?"})
        self.rt.send()
        self.assertEqual(self.rt.api.list_tasks("room_group"), [])
        self.rt.answer("A hello program")
        self.assertEqual(len(self.rt.api.list_tasks("room_group")), 4)
        self.assertEqual(self.rt.group().review.status, "done")

    def test_reviewer_clarification_keeps_review_expectation(self):
        self.happy()
        self.rt.responses["agent:reviewer"].appendleft({"type": "pause", "question": "Is plain Hello enough?"})
        self.rt.send()
        self.assertEqual(self.rt.group().review.status, "blocked")
        self.rt.answer("yes")
        self.assertEqual(self.rt.group().review.status, "done")
        self.assertEqual(self.rt.group().parent.status, "running")

    def test_streaming_stop_can_continue_without_replanning(self):
        self.happy()
        self.rt.responses["agent:coder"].clear()
        def stop():
            self.rt.orch._stops["room_group"].set()
            return {"type": "reply", "content": "Partial result"}
        self.rt.queue("coder", stop, REPLY)
        self.rt.send()
        before = self.rt.group()
        self.assertEqual(before.code.status, "blocked")
        self.assertIsNone(self.rt.api.get_room("room_group").pause)
        self.rt.send("continue")
        self.assertEqual(self.rt.group().code.id, before.code.id)
        self.assertEqual(self.rt.group().review.status, "done")
        self.assertEqual(sum(c[0] == "agent:planner" for c in self.rt.calls), 1)

    def test_new_conversation_in_same_room_does_not_resume_old_plan(self):
        self.happy()
        self.rt.responses["agent:coder"].appendleft({"type": "pause", "question": "Which name?"})
        self.rt.send()
        old_parent = self.rt.group().parent.id
        # Model the existing UI's archive/clear operation through the test store.
        self.rt.messages["room_group"] = []
        room = self.rt.rooms["room_group"]
        room.pause, room.status = None, "active"
        self.happy()
        self.rt.send("Start a new hello task")
        self.assertNotEqual(self.rt.group().parent.id, old_parent)
        self.assertEqual(self.rt.group().review.status, "done")

    def test_private_chat_uses_only_its_own_agent(self):
        self.rt.queue("researcher", REPLY)
        self.rt.send("Find something", room="room_private_researcher")
        self.assertEqual([c[0] for c in self.rt.calls], ["agent:researcher"])
        self.assertEqual(self.rt.api.list_tasks("room_group"), [])

    def test_private_tool_permission_can_resume(self):
        self.rt.queue("coder", {"type": "tool", "name": "delete_file", "args": {"path": "draft.md"}}, REPLY)
        self.rt.send("Remove the draft", room="room_private_coder")
        self.rt.answer(room="room_private_coder")
        self.assertEqual(self.rt.tool_calls[-1], ("agent:coder", "delete_file", {"path": "draft.md"}, True))
        self.assertEqual(self.rt.api.list_tasks("room_group"), [])

    def test_tool_budget_cannot_be_mistaken_for_a_final_result(self):
        self.rt.queue("planner", PLAN)
        tool = {"type": "tool", "name": "read_file", "args": {"path": "notes.md"}}
        self.rt.queue("researcher", tool, tool, tool, tool)
        self.rt.send()
        self.assertEqual(self.rt.group().research.status, "failed")
        self.assertEqual(self.rt.group().code.status, "blocked")

    def test_new_task_after_delivery_activates_room_immediately(self):
        self.happy()
        self.rt.send()
        first_id = self.rt.group().parent.id
        self.rt.answer()
        self.happy()
        self.rt.send("Build another hello program")
        self.assertNotEqual(self.rt.group().parent.id, first_id)
        self.assertEqual(self.rt.group().review.status, "done")
        first = next(t for t in self.rt.api.list_tasks("room_group") if t.id == first_id)
        self.assertEqual(first.status, "done")

    def test_stale_pending_task_cannot_run_an_approved_tool(self):
        self.happy()
        self.rt.responses["agent:coder"].clear()
        self.rt.queue("coder", {"type": "tool", "name": "git_push", "args": {}}, REPLY)
        self.rt.send()
        pending = self.rt.orch._load_pending("room_group")
        pending["continuation"]["task_id"] = "task_unrelated"
        self.rt.orch._save_pending("room_group", pending)
        from src.task_dispatcher import DispatchError
        with self.assertRaises(DispatchError):
            self.rt.answer()
        self.assertFalse(any(call[1] == "git_push" for call in self.rt.tool_calls))


if __name__ == "__main__":
    unittest.main()
