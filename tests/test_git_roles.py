import subprocess

import pytest

from src import orchestrator as orch, tools
from src.agents import load_profile
from src.sandbox import set_agent_root, workspace


@pytest.fixture(autouse=True)
def isolated(tmp_path):
    set_agent_root(tmp_path/'agents')
    yield
    set_agent_root(None)


@pytest.mark.parametrize('agent', ['agent:coder', 'agent:dev', 'agent:qa', 'agent:release'])
def test_coding_and_release_roles_can_commit_only_in_their_own_workspace(agent):
    assert {'git_commit', 'git_push'} <= set(load_profile(agent).tools)
    root = workspace(agent)
    (root/'hello.txt').write_text('versioned result\n', encoding='utf-8')
    result = orch._invoke(agent, 'git_commit', {'message': '保存工作区版本'})
    assert '1 file changed' in result
    repository = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], cwd=root, text=True).strip()
    assert root.resolve() == root.__class__(repository).resolve()
    assert subprocess.check_output(['git', 'show', 'HEAD:hello.txt'], cwd=root) == b'versioned result\n'


@pytest.mark.parametrize('agent', ['agent:dev', 'agent:qa', 'agent:release'])
def test_git_push_still_needs_human_permission(agent, monkeypatch):
    monkeypatch.setattr(tools, '_git_push', lambda _: pytest.fail('push must not execute without permission'))
    assert orch._invoke(agent, 'git_push', {}) == 'Needs permission'


def test_read_only_coordinator_does_not_gain_git_permission(monkeypatch):
    monkeypatch.setattr(tools, '_git_push', lambda _: pytest.fail('ungranted push must not execute'))
    assert orch._invoke('agent:lead', 'git_push', {}, approved=True) == 'Tool not permitted: git_push'


def test_failed_init_cannot_stage_or_commit_the_parent_repository(monkeypatch):
    calls = []
    def git(agent, *args):
        calls.append(args)
        return subprocess.CompletedProcess(['git', *args], 1, '', 'init denied')
    monkeypatch.setattr(tools, '_git', git)
    assert tools._git_commit('agent:dev', 'save') == 'Git init failed: init denied'
    assert calls == [('init',)]
