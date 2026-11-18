"""Configuration and selection tests for D's scenario skills."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scenario_skills import ScenarioSkill, SkillCatalog, SkillConfigError


def example(skill_id="general", aliases=None):
    return {
        "version": 1, "id": skill_id, "name": "Example scenario", "description": "Example task rules",
        "aliases": aliases or [],
        "instructions": {role: f"Instructions only for {role}" for role in
                         ("planner", "researcher", "coder", "reviewer")},
        "acceptance_criteria": ["A required output exists", "Evidence supports the result"],
    }


class ScenarioSkillsTests(unittest.TestCase):
    def test_builtin_catalog_and_existing_room_alias(self):
        catalog = SkillCatalog.from_directory()
        self.assertEqual(catalog.select(scene="build_team").id, "general")
        self.assertEqual(catalog.select("code_task").id, "code_task")
        self.assertEqual(catalog.select("research_summary").id, "research_summary")

    def test_explicit_selection_overrides_room_scene(self):
        selected = SkillCatalog.from_directory().select("research_summary", scene="code_task")
        self.assertEqual(selected.id, "research_summary")

    def test_plan_omission_uses_scene_but_explicit_null_is_invalid(self):
        catalog = SkillCatalog.from_directory()
        self.assertEqual(catalog.select_plan({}, scene="code_task").id, "code_task")
        with self.assertRaisesRegex(SkillConfigError, "requested skill must be non-empty text"):
            catalog.select_plan({"skill": None}, scene="code_task")

    def test_unrelated_scene_keeps_general_compatibility(self):
        self.assertEqual(SkillCatalog.from_directory().select(scene="another_room_scene").id, "general")

    def test_unknown_or_path_like_explicit_skill_is_rejected(self):
        catalog = SkillCatalog.from_directory()
        for value in ("missing", "../outside", "/tmp/example", "code_task.json", "", True, [], {}):
            with self.subTest(value=value), self.assertRaises(SkillConfigError):
                catalog.select(value)

    def test_each_role_gets_its_instructions_and_shared_criteria(self):
        skill = ScenarioSkill.from_dict(example())
        for role in ("planner", "researcher", "coder", "reviewer"):
            with self.subTest(role=role):
                context = skill.context_for(f"agent:{role}")
                self.assertIn(f"Instructions only for {role}", context)
                self.assertIn("A required output exists", context)
                for other in ("planner", "researcher", "coder", "reviewer"):
                    if other != role:
                        self.assertNotIn(f"Instructions only for {other}", context)
        with self.assertRaises(SkillConfigError):
            skill.context_for("agent:unknown")

    def test_skills_can_share_criteria_with_any_registered_room_role(self):
        source = example()
        source["instructions"] = {"qa": "Test the deliverable"}
        skill = ScenarioSkill.from_dict(source)
        self.assertIn("Test the deliverable", skill.context_for("agent:qa"))
        reporter_context = skill.context_for("agent:reporter")
        self.assertIn("A required output exists", reporter_context)
        self.assertNotIn("Role instructions:", reporter_context)
        source.pop("instructions")
        role_independent = ScenarioSkill.from_dict(source)
        self.assertFalse(role_independent.instructions)
        self.assertIn("A required output exists", role_independent.context_for())

    def test_saved_rules_round_trip_without_sharing_mutable_data(self):
        source = example()
        skill = ScenarioSkill.from_dict(source)
        source["instructions"]["coder"] = "Changed outside the skill"
        source["acceptance_criteria"].append("Another criterion")
        saved = skill.to_dict()
        restored = ScenarioSkill.from_dict(saved)
        self.assertEqual(restored.to_dict(), skill.to_dict())
        saved["instructions"]["coder"] = "Changed after saving"
        self.assertEqual(restored.instructions["coder"], "Instructions only for coder")
        self.assertEqual(len(restored.acceptance_criteria), 2)
        with self.assertRaises(TypeError):
            restored.instructions["coder"] = "Not mutable"

    def test_incomplete_rules_and_permission_fields_are_rejected(self):
        invalid = []
        for field, value in (("version", 2), ("version", True), ("id", ""), ("name", ""),
                             ("description", 0), ("acceptance_criteria", []),
                             ("acceptance_criteria", [False]),
                             ("acceptance_criteria", ["Repeated", " Repeated "]), ("aliases", "alias"),
                             ("aliases", ["x", "x"]), ("aliases", ["general"])):
            bad = example()
            bad[field] = value
            invalid.append(bad)
        bad = example()
        bad["coordinator"] = "lead"
        invalid.append(bad)
        bad = example()
        bad["instructions"]["outsider"] = "Use this rule for anyone"
        invalid.append(bad)
        bad = example()
        bad["instructions"]["coder"] = " "
        invalid.append(bad)
        bad = example()
        bad["tools"] = ["git_push"]
        invalid.append(bad)
        for bad in [None, [], *invalid]:
            with self.subTest(config=bad), self.assertRaises(SkillConfigError):
                ScenarioSkill.from_dict(bad)

    def test_catalog_rejects_ambiguous_ids_and_aliases(self):
        general = ScenarioSkill.from_dict(example())
        cases = [
            [general, general],
            [ScenarioSkill.from_dict(example("general", ["same"])),
             ScenarioSkill.from_dict(example("custom", ["same"]))],
            [ScenarioSkill.from_dict(example("general", ["custom"])),
             ScenarioSkill.from_dict(example("custom"))],
        ]
        for skills in cases:
            with self.subTest(skills=skills), self.assertRaises(SkillConfigError):
                SkillCatalog(skills)

    def test_catalog_requires_a_general_fallback(self):
        with self.assertRaises(SkillConfigError):
            SkillCatalog([ScenarioSkill.from_dict(example("custom"))])

    def test_directory_errors_have_actionable_messages(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            with self.assertRaisesRegex(SkillConfigError, "directory does not exist"):
                SkillCatalog.from_directory(directory / "missing")
            with self.assertRaisesRegex(SkillConfigError, "contain 'general'"):
                SkillCatalog.from_directory(directory)
            (directory / "broken.json").write_text("{invalid", encoding="utf-8")
            with self.assertRaisesRegex(SkillConfigError, "broken.json"):
                SkillCatalog.from_directory(directory)

    def test_duplicate_json_field_is_reported_with_filename(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            source = json.dumps(example()).replace('"version": 1', '"version": 2, "version": 1', 1)
            (directory / "duplicated.json").write_text(source, encoding="utf-8")
            with self.assertRaisesRegex(SkillConfigError, r"duplicated\.json.*Duplicate skill field: version"):
                SkillCatalog.from_directory(directory)

    def test_custom_json_can_extend_catalog_without_python_changes(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            custom = example("custom", ["community_archive"])
            custom["instructions"] = {"editor": "Review the local archive"}
            for data in (example(), custom):
                (directory / f"{data['id']}.json").write_text(json.dumps(data), encoding="utf-8")
            (directory / "notes.txt").write_text("Not a skill configuration", encoding="utf-8")
            catalog = SkillCatalog.from_directory(directory)
            self.assertEqual(catalog.select("custom").id, "custom")
            self.assertEqual(catalog.select_plan({}, scene="community_archive").id, "custom")
            self.assertIn("Review the local archive", catalog.planner_context(coordinator_id="agent:editor"))

    def test_builtin_directory_does_not_depend_on_working_directory(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as root:
            try:
                os.chdir(root)
                self.assertEqual(SkillCatalog.from_directory().select("code_task").id, "code_task")
            finally:
                # Leave the directory before Windows attempts to remove it.
                os.chdir(previous)

    def test_planner_sees_available_planning_rules_and_optional_field(self):
        catalog = SkillCatalog([ScenarioSkill.from_dict(example()),
                                ScenarioSkill.from_dict(example("custom"))])
        prompt = catalog.planner_context(scene="custom")
        self.assertIn("Instructions only for planner", prompt)
        self.assertIn("Evidence supports the result", prompt)
        self.assertIn("default is custom", prompt)
        self.assertIn("stages, assignments, and dependencies", prompt)

    def test_builtin_artifact_types_match_the_selected_skill(self):
        catalog = SkillCatalog.from_directory()
        code = catalog.select("code_task")
        research = catalog.select("research_summary")
        general = catalog.select("general")
        self.assertTrue(code.requires_artifact)
        self.assertTrue(research.requires_artifact)
        self.assertFalse(general.requires_artifact)
        self.assertTrue(code.accepts_artifact_path("src/tool.PY"))
        self.assertTrue(code.accepts_artifact_path("tools/Makefile"))
        self.assertFalse(code.accepts_artifact_path("summary.md"))
        self.assertTrue(research.accepts_artifact_path("reports/SUMMARY.MD"))
        self.assertFalse(research.accepts_artifact_path("reports/SUMMARY.docx"))
        self.assertFalse(general.accepts_artifact_path("anything.md"))


if __name__ == "__main__":
    unittest.main()
