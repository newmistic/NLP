import pytest

from src import agents
from src.models import AGENTS


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_profile_header_supports_utf8_with_or_without_bom(tmp_path, monkeypatch, encoding):
    directory = tmp_path / "agents" / "coder"
    directory.mkdir(parents=True)
    (directory / "profile.md").write_text(
        "# Coder\n\n简介：实现功能。\n\n检查并实现当前任务。\n\n工具：read_file, run_python\n",
        encoding=encoding,
    )
    monkeypatch.setattr(agents, "ROOT", tmp_path)
    profile = agents.load_profile("agent:coder")
    assert profile.name == "Coder"
    assert profile.summary == "实现功能。"
    assert profile.tools == ("read_file", "run_python")
    assert profile.body == "检查并实现当前任务。"


def test_registered_agent_profiles_have_parseable_names():
    for member in AGENTS:
        assert agents.load_profile(member["id"]).name == member["name"]
