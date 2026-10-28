from pathlib import Path

import pytest

from src.agents import ROOT
from src.sandbox import SandboxError, agent_home, resolve, set_agent_root, workspace


@pytest.fixture(autouse=True)
def sandbox(tmp_path: Path):
    set_agent_root(tmp_path)
    yield
    set_agent_root(None)


def test_relative_path_resolves_inside_workspace():
    target = resolve("agent:coder", "main.py")
    assert target == workspace("agent:coder").resolve() / "main.py"


def test_parent_escape_is_blocked():
    with pytest.raises(SandboxError):
        resolve("agent:coder", "../reviewer/workspace/x.md")


def test_absolute_path_is_blocked(tmp_path: Path):
    with pytest.raises(SandboxError):
        resolve("agent:coder", str(tmp_path / "x.md"))


def test_empty_path_is_blocked():
    with pytest.raises(SandboxError):
        resolve("agent:coder", "")
    with pytest.raises(SandboxError):
        resolve("agent:coder", "   ")


def test_workspaces_are_invisible_to_other_agents():
    saved = resolve("agent:coder", "secret.md")
    saved.write_text("coder only", encoding="utf-8")
    with pytest.raises(SandboxError):
        resolve("agent:reviewer", "../coder/workspace/secret.md")


def test_workspace_creates_the_directory(tmp_path: Path):
    path = workspace("agent:researcher")
    assert path.is_dir()
    assert path == tmp_path / "researcher" / "workspace"


def test_default_root_is_restored(tmp_path: Path):
    assert agent_home("agent:coder") == tmp_path / "coder"
    set_agent_root(None)
    assert agent_home("agent:coder") == ROOT / "agents" / "coder"
    set_agent_root(tmp_path)
    assert agent_home("agent:coder") == tmp_path / "coder"
