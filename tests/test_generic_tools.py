import json

import pytest

from src import orchestrator as orch
from src.models import Member
from src.sandbox import set_agent_root, workspace
from src.session import api, store


@pytest.fixture(autouse=True)
def rooms(tmp_path):
    store.set_data_root(tmp_path / 'rooms')
    set_agent_root(tmp_path / 'agents')
    api.ensure_default_rooms(Member('human:yan', 'human', 'yan'))
    yield
    store.set_data_root(None)
    set_agent_root(None)


def test_developer_receives_material_beyond_the_old_short_preview(monkeypatch):
    prompts = []

    def model(messages, *args, **kwargs):
        prompts.append(messages)
        if len(prompts) == 1:
            action = {'type': 'tool', 'name': 'read_file', 'args': {'path': 'input.txt'}}
        else:
            assert 'IMPORTANT MIDDLE' in messages[1]['content']
            action = {'type': 'reply', 'content': 'Read the relevant material.'}
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, 'iter_content', model)
    monkeypatch.setattr(orch, 'run_tool', lambda *a, **kw: 'X' * 1000 + 'IMPORTANT MIDDLE' + 'Z' * 2000)
    orch._run_agent('room_private_coder', 'agent:coder', 'Read input.txt', post=False)
    assert len(prompts) == 2


def test_reading_five_distinct_pages_is_not_treated_as_a_repeat(monkeypatch):
    calls = []
    turns = 0

    def model(messages, *args, **kwargs):
        nonlocal turns
        turns += 1
        action = ({'type': 'tool', 'name': 'read_file', 'args': {'path': 'long.txt', 'offset': (turns - 1) * 4000}}
                  if turns <= 5 else {'type': 'reply', 'content': 'Read all pages.'})
        return iter([json.dumps(action)])

    def tool(agent, name, args, **kwargs):
        calls.append(args['offset'])
        return f"Page at {args['offset']}"

    monkeypatch.setattr(orch, 'iter_content', model)
    monkeypatch.setattr(orch, 'run_tool', tool)
    orch._run_agent('room_private_coder', 'agent:coder', 'Read long.txt', max_steps=8, post=False)
    assert calls == [0, 4000, 8000, 12000, 16000]


def test_repeated_identical_reads_require_a_different_next_action(monkeypatch):
    calls = []
    turns = 0
    run_path = workspace('agent:coder') / 'note.md'
    run_path.parent.mkdir(parents=True, exist_ok=True)
    run_path.write_text('draft', encoding='utf-8')

    def model(messages, *args, **kwargs):
        nonlocal turns
        turns += 1
        if turns <= 4:
            action = {'type': 'tool', 'name': 'read_file', 'args': {'path': 'note.md'}}
        elif turns == 5:
            assert 'exact unchanged request' in messages[1]['content']
            assert '- read_file:' in messages[0]['content']
            action = {'type': 'tool', 'name': 'edit_file', 'args': {'path': 'note.md', 'old': 'draft', 'new': 'complete'}}
        else:
            action = {'type': 'reply', 'content': 'Completed the note.'}
        return iter([json.dumps(action)])

    original = orch.run_tool
    def run(agent, name, args, **kwargs):
        calls.append(name)
        return original(agent, name, args, **kwargs)

    monkeypatch.setattr(orch, 'iter_content', model)
    monkeypatch.setattr(orch, 'run_tool', run)
    orch._run_agent('room_private_coder', 'agent:coder', 'Complete the note.', max_steps=8, post=False)
    assert calls.count('read_file') <= 3
    assert run_path.read_text(encoding='utf-8') == 'complete'


def test_duplicate_page_does_not_disable_other_pages_or_a_changed_file(monkeypatch):
    path = workspace('agent:coder') / 'long.txt'
    path.write_text('A' * 4000 + 'SECOND PAGE', encoding='utf-8')
    calls, turns = [], 0
    original = orch.run_tool

    def run(agent, name, args, **kwargs):
        calls.append((name, args.get('offset', 0)))
        return original(agent, name, args, **kwargs)

    def model(messages, *args, **kwargs):
        nonlocal turns
        turns += 1
        assert '- read_file:' in messages[0]['content']
        if turns <= 4:
            action = {'type': 'tool', 'name': 'read_file', 'args': {'path': 'long.txt'}}
        elif turns == 5:
            action = {'type': 'tool', 'name': 'read_file', 'args': {'path': 'long.txt', 'offset': 4000}}
        elif turns == 6:
            assert 'SECOND PAGE' in messages[1]['content']
            action = {'type': 'tool', 'name': 'edit_file', 'args': {'path': 'long.txt', 'old': 'SECOND PAGE', 'new': 'UPDATED PAGE'}}
        elif turns == 7:
            action = {'type': 'tool', 'name': 'read_file', 'args': {'path': 'long.txt'}}
        else:
            action = {'type': 'reply', 'content': 'The changed file and second page were read.'}
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, 'iter_content', model)
    monkeypatch.setattr(orch, 'run_tool', run)
    orch._run_agent('room_private_coder', 'agent:coder', 'Update the second page.', max_steps=12, post=False)
    assert ('read_file', 4000) in calls
    assert calls[-1] == ('read_file', 0)
    assert path.read_text(encoding='utf-8').endswith('UPDATED PAGE')


def test_file_update_keeps_earlier_pages_in_the_work_context(monkeypatch):
    from src.task_dispatcher import TaskDispatcher
    room = 'room_group_software'
    dispatcher = TaskDispatcher(room)
    group = dispatcher.create({'type': 'plan', 'summary': 'Update a long source file', 'stages': [
        {'id': 'update', 'assignee': 'agent:dev', 'goal': 'Read and update source.txt.',
         'kind': 'work', 'depends_on': [], 'produces_artifact': True},
        {'id': 'verify', 'assignee': 'agent:qa', 'goal': 'Verify the change.',
         'kind': 'review', 'depends_on': ['update']},
    ]})
    task = dispatcher.start_next()
    orch._save(room, {'parent_id': group.parent.id})
    path = workspace('agent:dev') / 'source.txt'
    path.write_text('FIRST PAGE ANCHOR ' + 'x' * 15980, encoding='utf-8')
    turn = 0

    def model(messages, *args, **kwargs):
        nonlocal turn
        turn += 1
        if turn <= 4:
            action = {'type': 'tool', 'name': 'read_file', 'args': {'path': 'source.txt', 'offset': (turn-1)*4000}}
        elif turn == 5:
            assert 'FIRST PAGE ANCHOR' in messages[1]['content']
            action = {'type': 'tool', 'name': 'edit_file', 'args': {'path': 'source.txt', 'old': 'FIRST PAGE ANCHOR', 'new': 'UPDATED ANCHOR'}}
        else:
            action = {'type': 'reply', 'content': 'Saved the source update.'}
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, 'iter_content', model)
    orch._run_agent(room, 'agent:dev', task.goal, task_id=task.id, max_steps=8, post=False)
    assert path.read_text(encoding='utf-8').startswith('UPDATED ANCHOR')


def test_repeated_progress_requests_must_lead_to_a_concrete_action(monkeypatch):
    turns = 0
    def model(messages, *args, **kwargs):
        nonlocal turns
        turns += 1
        if 'context action is temporarily unavailable' in messages[1]['content']:
            action = {'type': 'tool', 'name': 'write_file', 'args': {'path': 'result.md', 'content': 'Completed work.'}}
        elif turns <= 3:
            action = {'type': 'context', 'ref': 'progress'}
        else:
            action = {'type': 'reply', 'content': 'Saved result.md.'}
        return iter([json.dumps(action)])
    monkeypatch.setattr(orch, 'iter_content', model)
    orch._run_agent('room_private_coder', 'agent:coder', 'Complete this work.', max_steps=6)
    assert (workspace('agent:coder') / 'result.md').read_text(encoding='utf-8') == 'Completed work.'
    assert turns == 4


def test_consecutive_document_rewrites_are_followed_by_verification(monkeypatch):
    turns = 0
    def model(messages, *args, **kwargs):
        nonlocal turns
        turns += 1
        if turns <= 2:
            action = {'type': 'tool', 'name': 'write_file',
                      'args': {'path': 'report.md', 'content': ('draft' if turns == 1 else 'final') * 400}}
        elif turns == 3 and 'write_file is unavailable for this turn' in messages[1]['content']:
            action = {'type': 'tool', 'name': 'read_file', 'args': {'path': 'report.md'}}
        elif turns == 3:
            action = {'type': 'tool', 'name': 'write_file', 'args': {'path': 'report.md', 'content': 'unnecessary rewrite'}}
        else:
            action = {'type': 'reply', 'content': 'Verified the saved document.'}
        return iter([json.dumps(action)])
    monkeypatch.setattr(orch, 'iter_content', model)
    orch._run_agent('room_private_coder', 'agent:coder', 'Finish the report.', max_steps=6)
    assert (workspace('agent:coder') / 'report.md').read_text(encoding='utf-8') == 'final' * 400
    assert any(m.kind == 'tool_result' and 'finalfinal' in m.content for m in api.list_messages('room_private_coder'))


def test_forbidden_tool_cannot_execute_or_request_permission(monkeypatch):
    turns = iter([{'type': 'tool', 'name': 'delete_file', 'args': {'path': 'input.txt'}},
                  {'type': 'reply', 'content': 'The requested tool is unavailable.'}])
    monkeypatch.setattr(orch, 'iter_content', lambda *a, **kw: iter([json.dumps(next(turns))]))
    calls = []
    monkeypatch.setattr(orch, 'run_tool', lambda *a, **kw: calls.append(a) or 'bad')
    orch._run_agent('room_private_planner', 'agent:planner', 'Handle the request', post=False)
    assert calls == []
    assert api.get_room('room_private_planner').pause is None
    assert orch._invoke('agent:planner', 'run_python', {'code': 'print(1)'}) == 'Tool not permitted: run_python'


@pytest.mark.parametrize('text', [
    '# Fact-check: Are detectors reliable?\nThe evidence has limitations.',
    'The saved report explains: "What are the risks?" and gives examples.',
    '<h1>How do we evaluate reliability?</h1><p>Compare errors.</p>',
])
def test_questions_inside_deliverables_do_not_pause_the_room(text):
    assert not orch._asks_person(text)


@pytest.mark.parametrize('text', ['Which file should I use?', 'Could you confirm the audience?', 'Please confirm the horizon.'])
def test_short_direct_clarifications_still_pause(text):
    assert orch._asks_person(text)


@pytest.mark.parametrize('action', [
    {'type': 'write_file', 'path': 'notes.md', 'content': 'Saved bytes.'},
    {'type': 'write_file', 'args': {'path': 'notes.md', 'content': 'Saved bytes.'}},
    {'type': 'tool', 'name': 'write_file', 'path': 'notes.md', 'content': 'Saved bytes.'},
])
def test_common_tool_shapes_execute_the_real_file_operation(monkeypatch, action):
    actions = iter([action, {'type': 'reply', 'content': 'Saved notes.md.'}])
    def model(messages, *args, **kwargs):
        assert kwargs.get('json_response') is True
        return iter([json.dumps(next(actions))])

    monkeypatch.setattr(orch, 'iter_content', model)
    orch._run_agent('room_private_coder', 'agent:coder', 'Save the requested note.', post=False)
    assert (workspace('agent:coder') / 'notes.md').read_text(encoding='utf-8') == 'Saved bytes.'
    assert orch._visible_so_far(json.dumps(action), 'reply') == ''


def test_flat_tool_shape_does_not_bypass_role_permissions(monkeypatch):
    actions = iter([{'type': 'delete_file', 'path': 'notes.md'}, {'type': 'reply', 'content': 'Unavailable.'}])
    monkeypatch.setattr(orch, 'iter_content', lambda *a, **kw: iter([json.dumps(next(actions))]))
    monkeypatch.setattr(orch, 'run_tool', lambda *a, **kw: pytest.fail('Forbidden tool must not run'))
    orch._run_agent('room_private_planner', 'agent:planner', 'Review the note.', post=False)
    assert api.get_room('room_private_planner').pause is None


def test_closed_but_invalid_tool_json_is_retried_without_becoming_a_chat_message(monkeypatch):
    turns = 0
    def model(messages, *args, **kwargs):
        nonlocal turns
        turns += 1
        if turns == 1:
            return iter(['{"type":"tool","name":"write_file","args":{"path":"note.md","content":"bad "quote""}}'])
        if turns == 2:
            assert 'did not execute' in messages[1]['content']
            action = {'type': 'tool', 'name': 'write_file', 'args': {'path': 'note.md', 'content': 'Verified note.'}}
        else:
            action = {'type': 'reply', 'content': 'Saved the note.'}
        return iter([json.dumps(action)])
    monkeypatch.setattr(orch, 'iter_content', model)
    orch._run_agent('room_private_coder', 'agent:coder', 'Save the note.', max_steps=4)
    assert (workspace('agent:coder') / 'note.md').read_text(encoding='utf-8') == 'Verified note.'
    assert not any('"type":"tool"' in message.content for message in api.list_messages('room_private_coder'))


@pytest.mark.parametrize('fragment', ['{}</DSML parameter></DSML invoke></DSML calls>',
                                    '<tool_call>{"name":"delete_file","arguments":{"path":"note.md"}}</tool_call>'])
def test_native_tool_markup_cannot_become_a_successful_reply_or_execute(fragment, monkeypatch):
    turns = 0
    def model(messages, *args, **kwargs):
        nonlocal turns
        turns += 1
        if turns == 1:
            return iter([fragment])
        if turns == 2:
            assert 'did not execute' in messages[1]['content']
            action = {'type': 'tool', 'name': 'write_file', 'args': {'path': 'note.md', 'content': 'Actual saved result.'}}
        else:
            action = {'type': 'reply', 'content': 'Saved note.md.'}
        return iter([json.dumps(action)])
    monkeypatch.setattr(orch, 'iter_content', model)
    orch._run_agent('room_private_coder', 'agent:coder', 'Save a note.', max_steps=5)
    assert (workspace('agent:coder')/'note.md').read_text(encoding='utf-8') == 'Actual saved result.'
    assert all('DSML' not in m.content and '<tool_call>' not in m.content for m in api.list_messages('room_private_coder'))


def test_markup_quoted_inside_a_valid_reply_is_not_a_tool_action():
    raw = json.dumps({'type': 'reply', 'content': 'The <parameter> tag is part of this example.'})
    assert not orch._unfinished_tool(raw)


def test_saving_a_markdown_scaffold_does_not_instruct_the_agent_to_finish(monkeypatch):
    source = workspace('agent:reporter') / 'source.txt'
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text('The workshop is on Tuesday.', encoding='utf-8')
    turns = 0

    def model(messages, *args, **kwargs):
        nonlocal turns
        turns += 1
        user = messages[1]['content']
        if turns == 1:
            action = {'type': 'tool', 'name': 'write_file', 'args': {'path': 'note.md', 'content': '# Note\nTBD'}}
        elif 'The note is saved. Reply with how to use it.' in user:
            action = {'type': 'reply', 'content': 'Saved note.md.'}
        elif turns == 2:
            action = {'type': 'tool', 'name': 'read_file', 'args': {'path': 'source.txt'}}
        elif turns == 3:
            assert 'The workshop is on Tuesday.' in user
            action = {'type': 'tool', 'name': 'edit_file', 'args': {'path': 'note.md', 'old': 'TBD',
                                                                    'new': 'The workshop is on Tuesday.'}}
        else:
            action = {'type': 'reply', 'content': 'Completed the note against the source.'}
        return iter([json.dumps(action)])

    monkeypatch.delenv('NLP_LEGACY_SCENE_WORKFLOWS', raising=False)
    monkeypatch.setattr(orch, 'iter_content', model)
    orch._run_agent('room_private_reporter', 'agent:reporter', 'Complete note.md from source.txt.', max_steps=5, post=False)
    assert turns == 4
    assert (workspace('agent:reporter') / 'note.md').read_text(encoding='utf-8') == '# Note\nThe workshop is on Tuesday.'
