"""每个智能体只能碰自己的工作目录。"""

from __future__ import annotations

from pathlib import Path

from src.agents import FOLDERS, ROOT

_root: Path | None = None


class SandboxError(Exception):
    pass


def set_agent_root(path: Path | None) -> None:
    global _root
    _root = path


def agent_home(agent_id: str) -> Path:
    folder = FOLDERS[agent_id]
    if _root is not None:
        return _root / folder
    return ROOT / "agents" / folder


def workspace(agent_id: str) -> Path:
    path = agent_home(agent_id) / "workspace"
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve(agent_id: str, relative: str) -> Path:
    if not relative or not relative.strip():
        raise SandboxError("Path is empty")
    raw = Path(relative)
    if raw.is_absolute():
        raise SandboxError("Use a relative path inside the workspace")
    root = workspace(agent_id).resolve()
    target = (root / raw).resolve()
    if not target.is_relative_to(root):
        raise SandboxError("That path is outside the workspace")
    return target
