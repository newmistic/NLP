"""Exercise scenario rules with scripted responses and real file/sandbox tools."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
from d_test_runtime import OfflineRuntime
from src import sandbox, scenario_skills, tools


PLAN = {"type": "plan", "summary": "Produce the requested result",
        "research": "Gather the necessary evidence", "code": "Create the requested deliverable"}
REPLY = {"type": "reply", "content": "Completed the assigned stage"}
PASS = {"type": "review", "passed": True, "content": "The result meets the requirements"}
CODE = "print('Hello')\n"
SUMMARY = "# Summary\n\nFindings and sources.\n"
ARTIFACT_PAUSE = {"type": "pause", "question": "Is this the required output?"}


def write_artifact(path, content):
    return {"type": "tool", "name": "write_file", "args": {"path": path, "content": content}}


class SkillRuntime(OfflineRuntime):
    def reload_orchestrator(self):
        sandbox_module = sys.modules["src.sandbox"]
        sandbox_module.SandboxError = sandbox.SandboxError
        sandbox_module.workspace = sandbox.workspace
        sandbox_module.resolve = sandbox.resolve
        return super().reload_orchestrator()

    def run_tool(self, agent, name, args, approved=False):
        self.tool_calls.append((agent, name, args, approved))
        return tools.run(agent, name, args, approved=approved)


class OrchestratorSkillsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.config = root / "skills"
        shutil.copytree(scenario_skills.DEFAULT_DIRECTORY, self.config)
        self.config_patch = patch.object(scenario_skills, "DEFAULT_DIRECTORY", self.config)
        self.config_patch.start()
        self.addCleanup(self.config_patch.stop)
        sandbox_patch = patch.object(sandbox, "_root", root / "agents")
        sandbox_patch.start()
        self.addCleanup(sandbox_patch.stop)
        self.rt = SkillRuntime(root / "runtime")
        self.rt.__enter__()
        self.addCleanup(self.rt.__exit__, None, None, None)

    def happy(self, skill=None, *, produce_artifact=True):
        plan = dict(PLAN)
        if skill is not None:
            plan["skill"] = skill
        self.rt.queue("planner", plan)
        self.rt.queue("researcher", REPLY)
        selected = skill or self.rt.rooms["room_group"].scene
        if produce_artifact and selected == "code_task":
            self.rt.queue("coder", write_artifact("hello.py", CODE))
        if produce_artifact and selected == "research_summary":
            self.rt.queue("coder", write_artifact("summary.md", SUMMARY))
        self.rt.queue("coder", REPLY)
        self.rt.queue("reviewer", PASS)

    def test_existing_plan_format_keeps_default_skill_and_shared_task_contract(self):
        self.happy()
        self.rt.send()
        state = self.rt.orch._load_group("room_group")
        self.assertEqual(state["skill"]["id"], "general")
        self.assertEqual(len(self.rt.api.list_tasks("room_group")), 4)
        for task in self.rt.api.list_tasks("room_group"):
            self.assertNotIn("skill", task.to_dict())
        self.rt.answer()
        self.assertEqual(self.rt.group().parent.status, "done")

    def test_explicit_research_skill_reaches_all_worker_prompts(self):
        self.happy("research_summary")
        self.rt.send("Research and summarize a topic as Markdown")
        for call in self.rt.calls[1:]:
            self.assertIn("Scenario skill: research_summary", call[1])
            self.assertIn("The summary answers the research question", call[1])
        self.assertIn("Create or update a readable Markdown", self.rt.calls[2][1])
        self.assertIn("does not overstate the evidence", self.rt.calls[-1][1])
        self.assertIn("research_summary", self.rt.calls[0][1])
        self.assertIn("Assign evidence gathering, independent checking, and final writing", self.rt.calls[0][1])
        self.assertEqual(self.rt.group().review.status, "done")

    def test_room_scene_selects_code_skill_when_planner_omits_field(self):
        self.rt.rooms["room_group"].scene = "code_task"
        self.happy()
        self.rt.send()
        self.assertEqual(self.rt.orch._load_group("room_group")["skill"]["id"], "code_task")
        self.assertIn("actual test results", self.rt.calls[2][1])
        self.assertIn("Do not infer that tests passed without evidence", self.rt.calls[-1][1])

    def test_explicit_null_fails_without_creating_tasks(self):
        self.rt.queue("planner", *[{**PLAN, "skill": None}] * 3)
        self.rt.send()
        self.assertEqual(self.rt.api.list_tasks("room_group"), [])
        self.assertIn("requested skill must be non-empty text", self.rt.messages["room_group"][-1].content)

    def test_unknown_explicit_skill_does_not_create_tasks_or_run_workers(self):
        self.rt.queue("planner", *[{**PLAN, "skill": "not_registered"}] * 3)
        self.rt.send()
        self.assertEqual(self.rt.api.list_tasks("room_group"), [])
        self.assertEqual([call[0] for call in self.rt.calls], ["agent:planner"] * 3)
        self.assertIn("Unknown requested skill", self.rt.messages["room_group"][-1].content)

    def test_broken_config_is_reported_before_planner_or_tasks_run(self):
        (self.config / "broken.json").write_text("{bad json", encoding="utf-8")
        self.rt.send()
        self.assertEqual(self.rt.calls, [])
        self.assertEqual(self.rt.api.list_tasks("room_group"), [])
        self.assertIn("broken.json", self.rt.messages["room_group"][-1].content)

    def test_saved_skill_rules_survive_config_edits_and_resume(self):
        self.happy("research_summary")
        self.rt.responses["agent:coder"].appendleft({"type": "pause", "question": "Which document name?"})
        self.rt.send()
        before = self.rt.group()
        data = json.loads((self.config / "research_summary.json").read_text(encoding="utf-8"))
        old_criterion = data["acceptance_criteria"][0]
        data["acceptance_criteria"] = ["NEW RULE FOR FUTURE TASKS"]
        data["instructions"]["coder"] = "NEW CODER INSTRUCTION"
        (self.config / "research_summary.json").write_text(json.dumps(data), encoding="utf-8")
        self.rt.reload_orchestrator()
        self.rt.answer("summary.md")
        self.assertEqual(self.rt.group().code.id, before.code.id)
        self.assertEqual(len(self.rt.api.list_tasks("room_group")), 4)
        for call in self.rt.calls[-2:]:
            self.assertIn(old_criterion, call[1])
            self.assertNotIn("NEW RULE FOR FUTURE TASKS", call[1])
            self.assertNotIn("NEW CODER INSTRUCTION", call[1])
        self.rt.answer()
        self.assertEqual(self.rt.group().parent.status, "done")

    def test_resume_uses_snapshot_even_when_catalog_cannot_be_loaded(self):
        self.happy("code_task")
        self.rt.responses["agent:coder"].appendleft({"type": "pause", "question": "Which output name?"})
        self.rt.send()
        with patch.object(scenario_skills.SkillCatalog, "from_directory", side_effect=AssertionError("Unexpected reload")):
            self.rt.reload_orchestrator()
            self.rt.answer("hello.py")
            self.rt.answer()
        self.assertEqual(self.rt.group().parent.status, "done")

    def test_legacy_plan_without_skill_snapshot_can_continue(self):
        self.happy()
        self.rt.responses["agent:coder"].clear()
        def stop():
            self.rt.orch._stops["room_group"].set()
            return REPLY
        self.rt.queue("coder", stop, REPLY)
        self.rt.send()
        state = self.rt.orch._load_group("room_group")
        del state["skill"]
        self.rt.orch._save_group("room_group", state)
        with patch.object(scenario_skills.SkillCatalog, "from_directory", side_effect=AssertionError("Unexpected reload")):
            self.rt.send("continue")
        self.assertEqual(self.rt.group().review.status, "done")
        self.assertNotIn("Scenario skill:", self.rt.calls[-1][1])
        self.assertEqual(len(self.rt.api.list_tasks("room_group")), 4)

    def test_private_chat_does_not_load_group_skills(self):
        self.rt.queue("researcher", REPLY)
        with patch.object(scenario_skills.SkillCatalog, "from_directory", side_effect=AssertionError("Unexpected load")):
            self.rt.send("Research a topic", room="room_private_researcher")
        self.assertEqual([call[0] for call in self.rt.calls], ["agent:researcher"])

    def test_revision_keeps_selected_skill_and_acceptance_criteria(self):
        self.happy("code_task")
        self.rt.responses["agent:reviewer"].appendleft({"type": "review", "passed": False, "content": "Fix the output"})
        revised = "print('Modified')\n"
        self.rt.queue("coder", write_artifact("hello.py", revised), REPLY)
        self.rt.send()
        for call in self.rt.calls[1:]:
            self.assertIn("Scenario skill: code_task", call[1])
        self.assertIn("Fix the output", self.rt.calls[-2][1])
        self.assertEqual(tools.run("agent:coder", "read_file", {"path": "hello.py"}), revised)
        self.assertEqual(len(self.rt.api.list_tasks("room_group")), 4)
        self.assertEqual(self.rt.group().review.status, "done")

    def test_new_plan_loads_edited_rules_after_previous_delivery(self):
        self.happy("code_task")
        self.rt.send()
        self.rt.answer()
        data = json.loads((self.config / "code_task.json").read_text(encoding="utf-8"))
        data["instructions"]["coder"] = "NEW CODE RULE FOR THE NEXT PLAN"
        (self.config / "code_task.json").write_text(json.dumps(data), encoding="utf-8")
        self.happy("code_task", produce_artifact=False)
        self.rt.responses["agent:coder"].appendleft(write_artifact("next.py", "print('Next')\n"))
        self.rt.send("Create another result")
        self.assertIn("NEW CODE RULE FOR THE NEXT PLAN", self.rt.calls[-2][1])
        self.assertEqual(self.rt.group().review.status, "done")

    def test_old_workspace_file_cannot_satisfy_a_new_task(self):
        tools.run("agent:coder", "write_file", {"path": "old.py", "content": CODE})
        self.happy("code_task", produce_artifact=False)
        self.rt.send()
        group = self.rt.group()
        self.assertEqual(group.code.status, "failed")
        self.assertEqual(group.parent.status, "failed")
        self.assertEqual(group.review.status, "blocked")
        self.assertNotIn("agent:reviewer", [call[0] for call in self.rt.calls])

    def test_rewriting_identical_content_does_not_count_as_a_change(self):
        tools.run("agent:coder", "write_file", {"path": "hello.py", "content": CODE})
        self.happy("code_task")
        self.rt.send()
        self.assertEqual(self.rt.group().code.status, "failed")
        self.assertEqual(self.rt.group().review.status, "blocked")

    def test_different_content_beyond_the_tool_preview_counts(self):
        prefix = "#" + ("a" * 4100) + "\n"
        tools.run("agent:coder", "write_file", {"path": "hello.py", "content": prefix + CODE})
        self.happy("code_task", produce_artifact=False)
        self.rt.responses["agent:coder"].appendleft(write_artifact("hello.py", prefix + "print('Updated')\n"))
        self.rt.send()
        self.assertEqual(self.rt.group().review.status, "done")

    def test_blank_document_cannot_satisfy_a_research_task(self):
        self.happy("research_summary", produce_artifact=False)
        self.rt.responses["agent:coder"].appendleft(write_artifact("summary.md", " \r\n\t"))
        self.rt.send()
        self.assertEqual(self.rt.group().code.status, "failed")
        self.assertEqual(self.rt.group().review.status, "blocked")

    def test_untracked_workspace_change_cannot_satisfy_a_task(self):
        def unrelated_write():
            tools.run("agent:coder", "write_file", {"path": "private.py", "content": CODE})
            return REPLY

        self.happy("code_task", produce_artifact=False)
        self.rt.responses["agent:coder"].clear()
        self.rt.queue("coder", unrelated_write)
        self.rt.send()
        self.assertEqual(self.rt.group().code.status, "failed")

    def test_coder_python_tool_can_create_the_required_artifact(self):
        self.happy("code_task", produce_artifact=False)
        self.rt.responses["agent:coder"].appendleft({
            "type": "tool",
            "name": "run_python",
            "args": {"code": f"from pathlib import Path\nPath('generated.py').write_text({CODE!r})"},
        })
        self.rt.send()
        self.assertEqual(self.rt.group().review.status, "done")
        self.assertIn("generated.py", self.rt.calls[-1][1])

    def test_existing_material_is_not_included_in_research_review(self):
        tools.run("agent:coder", "write_file", {"path": "old.md", "content": "Unrelated earlier work"})
        self.happy("research_summary")
        self.rt.send()
        reviewer_prompt = self.rt.calls[-1][1]
        self.assertEqual(self.rt.group().review.status, "done")
        self.assertIn("summary.md", reviewer_prompt)
        self.assertNotIn("old.md", reviewer_prompt)
        self.assertNotIn("Unrelated earlier work", reviewer_prompt)

    def test_written_file_survives_clarification_without_repeating_the_write(self):
        self.happy("code_task")
        self.rt.responses["agent:coder"].insert(1, ARTIFACT_PAUSE)
        self.rt.send()
        before = self.rt.group()
        self.assertEqual(before.code.status, "blocked")
        self.rt.reload_orchestrator()
        self.rt.answer("Yes, continue with that filename")
        self.assertEqual(self.rt.group().code.id, before.code.id)
        self.assertEqual(self.rt.group().review.status, "done")
        self.assertEqual(sum(call[1] == "write_file" for call in self.rt.tool_calls), 1)


if __name__ == "__main__":
    unittest.main()
