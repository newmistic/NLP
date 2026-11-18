"""Load plain JSON scenario rules for group work.

Scenario skills supply instructions and review criteria. Tool permissions,
sandbox access, task states, and execution limits remain owned by their
existing modules.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from src.models import AGENT_IDS

DEFAULT_DIRECTORY = Path(__file__).resolve().parents[1] / "skills"
DEFAULT_SKILL = "general"
_IDENTIFIER = re.compile(r"[a-z][a-z0-9_-]{0,63}\Z")
_ARTIFACT_EXTENSIONS = {
    "code": frozenset({
        ".c", ".cc", ".cpp", ".cs", ".css", ".cxx", ".go", ".h", ".hpp", ".html",
        ".ipynb", ".java", ".jl", ".js", ".json", ".jsx", ".kt", ".lua", ".m",
        ".php", ".ps1", ".py", ".r", ".rb", ".rs", ".sh", ".sql", ".swift",
        ".toml", ".ts", ".tsx", ".yaml", ".yml",
    }),
    "text": frozenset({".md", ".txt"}),
    "html_slides": frozenset({".html"}),
}
_ARTIFACT_EXTENSIONS["software_code"] = _ARTIFACT_EXTENSIONS["code"] - {
    ".css", ".h", ".hpp", ".json", ".toml", ".yaml", ".yml",
}
_LEGACY_ARTIFACT_KIND = {"code_task": "code", "research_summary": "text"}
_CODE_ARTIFACT_NAMES = {"Dockerfile", "Makefile", "CMakeLists.txt", "requirements.txt"}


class SkillConfigError(ValueError):
    """A scenario configuration or requested skill is invalid."""


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SkillConfigError(f"{field} must be non-empty text")
    return value.strip()


def _identifier(value: Any, field: str) -> str:
    value = _text(value, field)
    if not _IDENTIFIER.fullmatch(value):
        raise SkillConfigError(f"Invalid {field}: {value!r}")
    return value


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise SkillConfigError(f"Duplicate skill field: {key}")
        fields[key] = value
    return fields


@dataclass(frozen=True)
class ScenarioSkill:
    id: str
    name: str
    description: str
    instructions: Mapping[str, str]
    acceptance_criteria: tuple[str, ...]
    aliases: tuple[str, ...] = ()
    coordinator: str | None = None
    artifact_kind: str | None = None

    @classmethod
    def from_dict(cls, data: Any) -> ScenarioSkill:
        """Validate both a configuration file and a saved per-task snapshot."""
        if not isinstance(data, Mapping):
            raise SkillConfigError("A scenario skill must be a JSON object")
        allowed = {"version", "id", "name", "description", "instructions",
                   "acceptance_criteria", "aliases", "coordinator", "artifact_kind"}
        unknown = set(data) - allowed
        if unknown:
            names = ", ".join(sorted(map(str, unknown)))
            raise SkillConfigError(f"Unsupported skill fields: {names}")
        if type(data.get("version")) is not int or data["version"] != 1:
            raise SkillConfigError("Skill version must be 1")
        skill_id = _identifier(data.get("id"), "skill id")
        instructions = data.get("instructions", {})
        if not isinstance(instructions, Mapping):
            raise SkillConfigError("Instructions must map registered roles to rules")
        roles = {}
        for role, rule in instructions.items():
            role = _identifier(role, "instruction role")
            if f"agent:{role}" not in AGENT_IDS:
                raise SkillConfigError(f"Unknown instruction role: {role}")
            if role in roles:
                raise SkillConfigError(f"Duplicate instruction role: {role}")
            roles[role] = _text(rule, f"instructions.{role}")
        coordinator = _identifier(data["coordinator"], "coordinator") if "coordinator" in data else None
        if coordinator is not None and coordinator not in roles:
            raise SkillConfigError("Instructions must include the configured coordinator")
        artifact_kind = _text(data["artifact_kind"], "artifact kind") if "artifact_kind" in data else None
        if artifact_kind is not None and artifact_kind not in _ARTIFACT_EXTENSIONS:
            raise SkillConfigError(f"Unsupported artifact kind: {artifact_kind}")
        criteria = data.get("acceptance_criteria")
        if not isinstance(criteria, list) or not criteria:
            raise SkillConfigError("acceptance_criteria must be a non-empty list")
        criteria = tuple(_text(value, "acceptance criterion") for value in criteria)
        if len(set(criteria)) != len(criteria):
            raise SkillConfigError("Acceptance criteria must be unique")
        aliases = data.get("aliases", [])
        if not isinstance(aliases, list):
            raise SkillConfigError("aliases must be a list")
        aliases = tuple(_identifier(value, "skill alias") for value in aliases)
        if len(set(aliases)) != len(aliases) or skill_id in aliases:
            raise SkillConfigError("Skill aliases must be unique and different from the skill id")
        return cls(
            id=skill_id,
            name=_text(data.get("name"), "skill name"),
            description=_text(data.get("description"), "skill description"),
            instructions=MappingProxyType(roles),
            acceptance_criteria=criteria,
            aliases=aliases,
            coordinator=coordinator,
            artifact_kind=artifact_kind,
        )

    def to_dict(self) -> dict[str, Any]:
        """Capture the exact rules used by a plan for later resumption."""
        result = {
            "version": 1,
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "aliases": list(self.aliases),
            "instructions": dict(self.instructions),
            "acceptance_criteria": list(self.acceptance_criteria),
        }
        if self.coordinator is not None:
            result["coordinator"] = self.coordinator
        if self.artifact_kind is not None:
            result["artifact_kind"] = self.artifact_kind
        return result

    def context_for(self, agent_id: str | None = None, *, include_role: bool = True) -> str:
        role = agent_id.removeprefix("agent:") if agent_id is not None else None
        if include_role and role is not None and f"agent:{role}" not in AGENT_IDS:
            raise SkillConfigError(f"Unknown skill role: {agent_id}")
        rule = self.instructions.get(role) if include_role and role is not None else None
        instructions = f"Role instructions: {rule}\n" if rule is not None else ""
        criteria = "\n".join(f"- {criterion}" for criterion in self.acceptance_criteria)
        return (
            f"Scenario skill: {self.id} ({self.name})\n"
            f"{instructions}"
            f"Acceptance criteria:\n{criteria}"
        )

    @property
    def output_kind(self) -> str | None:
        return self.artifact_kind or _LEGACY_ARTIFACT_KIND.get(self.id)

    @property
    def requires_artifact(self) -> bool:
        return self.output_kind is not None

    def accepts_artifact_path(self, path: str | Path) -> bool:
        """Check the filename against the selected deliverable format."""
        path = Path(path)
        return path.suffix.lower() in _ARTIFACT_EXTENSIONS.get(self.output_kind, ()) or (
            self.output_kind == "code" and path.name in _CODE_ARTIFACT_NAMES
        )


class SkillCatalog:
    def __init__(self, skills: list[ScenarioSkill]) -> None:
        self._skills: dict[str, ScenarioSkill] = {}
        self._lookup: dict[str, ScenarioSkill] = {}
        for skill in skills:
            if skill.id in self._skills:
                raise SkillConfigError(f"Duplicate skill id: {skill.id}")
            self._skills[skill.id] = skill
            for name in (skill.id, *skill.aliases):
                if name in self._lookup:
                    raise SkillConfigError(f"Ambiguous skill id or alias: {name}")
                self._lookup[name] = skill
        if DEFAULT_SKILL not in self._skills:
            raise SkillConfigError("The skill catalog must contain 'general'")

    @classmethod
    def from_directory(cls, directory: str | Path | None = None) -> SkillCatalog:
        directory = Path(directory) if directory is not None else DEFAULT_DIRECTORY
        if not directory.is_dir():
            raise SkillConfigError(f"Skill directory does not exist: {directory}")
        skills = []
        for path in sorted(directory.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_fields)
                skills.append(ScenarioSkill.from_dict(data))
            except (OSError, UnicodeError, ValueError) as exc:
                raise SkillConfigError(f"Invalid skill file {path.name}: {exc}") from exc
        return cls(skills)

    def select(self, requested: Any = None, *, scene: str | None = None) -> ScenarioSkill:
        """Resolve an explicit skill, then the room's default, then general."""
        if requested is not None:
            requested = _identifier(requested, "requested skill")
            if requested not in self._lookup:
                raise SkillConfigError(f"Unknown requested skill: {requested}")
            return self._lookup[requested]
        return self._lookup.get(scene, self._skills[DEFAULT_SKILL])

    def select_plan(self, plan: Mapping[str, Any], *, scene: str | None = None) -> ScenarioSkill:
        requested = plan.get("skill")
        if "skill" in plan and requested is None:
            raise SkillConfigError("requested skill must be non-empty text")
        return self.select(requested, scene=scene)

    def planner_context(self, *, scene: str | None = None, coordinator_id: str | None = None) -> str:
        default = self.select(scene=scene)
        role = coordinator_id.removeprefix("agent:") if coordinator_id is not None else None
        choices = []
        for skill in sorted(self._skills.values(), key=lambda item: item.id):
            choice = f"- {skill.id} ({skill.name}): {skill.description}"
            guideline = skill.instructions.get(role or skill.coordinator or "planner")
            if guideline is not None:
                choice += f" Planning guidance: {guideline}"
            choices.append(choice)
        return (
            "Available scenario skills:\n" + "\n".join(choices) + "\n\n"
            "Choose the skill that best fits the requested work and output. Use its planning rules and acceptance "
            "criteria when choosing stages, assignments, and dependencies. Add its ID in the skill field. "
            f"If skill is omitted, the default is {default.id}. These rules apply when using the default:\n"
            + default.context_for(role or default.coordinator or "planner")
        )
