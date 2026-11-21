"""每个智能体一份身份。正文在 agents/<名字>/profile.md。群聊另选其中几个人，不默认把所有人放进同一个群。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FOLDERS = {
    "agent:planner": "planner",
    "agent:researcher": "researcher",
    "agent:coder": "coder",
    "agent:reviewer": "reviewer",
    "agent:lead": "lead",
    "agent:dev": "dev",
    "agent:qa": "qa",
    "agent:release": "release",
    "agent:chief_editor": "chief_editor",
    "agent:reporter": "reporter",
    "agent:fact_checker": "fact_checker",
    "agent:editor": "editor",
    "agent:fund_manager": "fund_manager",
    "agent:research": "research",
    "agent:risk": "risk",
    "agent:marketing": "marketing",
}


@dataclass(frozen=True)
class AgentProfile:
    id: str
    name: str
    folder: str
    summary: str
    tools: tuple[str, ...]
    body: str


def _labeled(line: str, labels: tuple[str, ...]) -> str | None:
    lowered = line.lower()
    for label in labels:
        if lowered.startswith(label):
            return line[len(label) :].strip()
    return None


def load_profile(agent_id: str) -> AgentProfile:
    folder = FOLDERS[agent_id]
    text = (ROOT / "agents" / folder / "profile.md").read_text(encoding="utf-8-sig")
    name = ""
    summary = ""
    tools: tuple[str, ...] = ()
    body_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            name = stripped[2:].strip()
            continue
        summary_text = _labeled(stripped, ("简介：", "summary:"))
        if summary_text is not None:
            summary = summary_text
            continue
        tool_text = _labeled(stripped, ("工具：", "tools:"))
        if tool_text is not None:
            if tool_text and tool_text.lower() not in {"无", "none"}:
                tools = tuple(part.strip() for part in tool_text.split(",") if part.strip())
            continue
        body_lines.append(line)
    body = "\n".join(body_lines).strip()
    return AgentProfile(
        id=agent_id,
        name=name,
        folder=folder,
        summary=summary,
        tools=tools,
        body=body,
    )


def all_profiles() -> list[AgentProfile]:
    return [load_profile(agent_id) for agent_id in FOLDERS]
