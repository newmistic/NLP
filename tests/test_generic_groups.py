import json

import pytest

from src import fund_workflow, newsroom_workflow, orchestrator as orch
from src.models import Member
from src.sandbox import set_agent_root, workspace
from src.session import api, store


@pytest.mark.parametrize('needs_file', [False, True])
def test_exhausted_work_retains_partial_files_and_waits_for_feedback(rooms, monkeypatch, needs_file):
    monkeypatch.setenv('NLP_GUIDED_DEMO', '1')
    monkeypatch.setattr(orch, 'WORK_STEPS', 2)
    room = 'room_group_newsroom'
    retrying, writes, reviews, retry_writes = False, 0, 0, 0

    def model(messages, *args, **kwargs):
        nonlocal writes, reviews, retry_writes
        prompt = messages[1]['content']
        if 'output plan' in prompt:
            action = {'type': 'plan', 'summary': 'Prepare a source memo', 'stages': [
                {'id': 'work', 'assignee': 'agent:editor', 'goal': 'Prepare a complete source memo.',
                 'kind': 'work', 'depends_on': [], 'produces_artifact': needs_file},
                {'id': 'check', 'assignee': 'agent:fact_checker', 'goal': 'Check the source memo.',
                 'kind': 'review', 'depends_on': ['work']},
            ]}
        elif 'output review' in prompt:
            reviews += 1
            action = {'type': 'review', 'passed': True, 'content': 'Checked the completed memo.'}
        elif retrying and retry_writes:
            action = {'type': 'reply', 'content': 'Completed the corrected source memo with evidence limits.'}
        else:
            writes += 1
            retry_writes += int(retrying)
            action = {'type': 'tool', 'name': 'write_file', 'args': {
                'path': 'memo.txt', 'content': 'Completed memo.' if retrying else f'Partial memo {writes}.'}}
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, 'iter_content', model)
    api.post_message(room, rooms, 'task', 'Prepare and check a source memo.')
    orch.handle_turn(room)
    tasks = api.list_tasks(room)
    parent, = [task for task in tasks if task.parent_id is None]
    assert parent.status == 'failed'
    assert reviews == 0
    assert (workspace('agent:editor')/'memo.txt').read_text(encoding='utf-8').startswith('Partial memo')
    assert orch._load(room)['wait'] == 'retry_work'
    assert orch._load(room)['failed_attempts']
    retrying = True
    api.resume_room(room, rooms.id, 'Finish the saved memo and then check it.')
    orch.handle_turn(room)
    assert reviews == 1
    api.resume_room(room, rooms.id, 'yes');orch.handle_turn(room)
    assert next(task for task in api.list_tasks(room) if task.id == parent.id).status == 'done'
    assert (workspace('agent:editor')/'memo.txt').read_text(encoding='utf-8') == 'Completed memo.'


def test_research_handoff_keeps_earlier_source_pages_available(rooms, monkeypatch):
    room, fetches = 'room_group_newsroom', 0
    pages = [f'Source: https://evidence.example/{i}\n\nSTUDY_{i}_KEY_FINDING\n' + 'Evidence text. '*380
             for i in range(3)]

    def tool(agent, name, args, **kwargs):
        assert agent == 'agent:reporter' and name == 'fetch_url'
        return pages[int(args['url'].rsplit('/', 1)[-1])]

    def model(messages, *args, **kwargs):
        nonlocal fetches
        prompt = messages[1]['content']
        if 'output plan' in prompt:
            action = {'type': 'plan', 'summary': 'Compare three source pages', 'stages': [
                {'id': 'research', 'assignee': 'agent:reporter', 'goal': 'Compare the three sources.',
                 'kind': 'work', 'depends_on': [], 'produces_artifact': False},
                {'id': 'check', 'assignee': 'agent:fact_checker', 'goal': 'Check the comparison.',
                 'kind': 'review', 'depends_on': ['research']},
            ]}
        elif 'output review' in prompt:
            action = {'type': 'review', 'passed': True, 'content': 'The comparison cites all three source pages.'}
        elif fetches < 3:
            action = {'type': 'tool', 'name': 'fetch_url', 'args': {'url': f'https://evidence.example/{fetches}'}}
            fetches += 1
        else:
            assert all(f'STUDY_{i}_KEY_FINDING' in prompt for i in range(3))
            action = {'type': 'reply', 'content': 'Source 0, 1 and 2 findings agree, with the stated excerpt limits.'}
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, 'run_tool', tool)
    monkeypatch.setattr(orch, 'iter_content', model)
    api.post_message(room, rooms, 'task', 'Compare the supplied three research pages.')
    orch.handle_turn(room)
    assert api.get_room(room).pause.question == 'Deliver this result?'
    api.resume_room(room, rooms.id, 'yes');orch.handle_turn(room)
    assert next(task for task in api.list_tasks(room) if task.parent_id is None).status == 'done'


@pytest.mark.parametrize('legacy_resume', [False, True])
def test_fetched_page_index_survives_clipping_and_reads_the_original_cached_bytes(rooms, monkeypatch, legacy_resume):
    room, calls, cached_path = 'room_group_newsroom', 0, None
    original_build = orch.build

    def clipped_build(*args, **kwargs):
        kwargs['observation_limit'] = 0
        return original_build(*args, **kwargs)

    def model(messages, *args, **kwargs):
        nonlocal calls, cached_path
        prompt = messages[1]['content']
        if 'output plan' in prompt:
            action = {'type': 'plan', 'summary': 'Read a paginated source', 'stages': [
                {'id': 'research', 'assignee': 'agent:reporter', 'goal': 'Read the source.',
                 'kind': 'work', 'depends_on': [], 'produces_artifact': False},
                {'id': 'check', 'assignee': 'agent:fact_checker', 'goal': 'Check the findings.',
                 'kind': 'review', 'depends_on': ['research']},
            ]}
        elif 'output review' in prompt:
            action = {'type': 'review', 'passed': True, 'content': 'The source excerpt supports the findings.'}
        else:
            calls += 1
            if calls == 1:
                action = {'type': 'tool', 'name': 'fetch_url', 'args': {'url': 'https://primary.example/article'}}
            elif legacy_resume and calls == 2:
                action = {'type': 'pause', 'question': 'Keep the existing brief format?'}
            elif calls == (3 if legacy_resume else 2):
                cached_path, = (workspace('agent:reporter')/'handoff').rglob('source.txt')
                relative = cached_path.relative_to(workspace('agent:reporter')).as_posix()
                assert relative in prompt and 'Fetched-page index' in prompt
                assert 'FULL RAW EVIDENCE' not in prompt
                if legacy_resume:
                    assert '"offset": null' in prompt
                action = {'type': 'tool', 'name': 'read_file', 'args': {'path': relative}}
            else:
                assert cached_path.read_text(encoding='utf-8').endswith('FULL RAW EVIDENCE')
                action = {'type': 'reply', 'content': 'The cached primary source excerpt supports the stated finding.'}
        return iter([json.dumps(action)])

    original_tool = orch.run_tool
    monkeypatch.setattr(orch, 'run_tool', lambda agent, name, args, **kwargs:
                        'Source: https://primary.example/article\n\n' + 'Preface. '*80 + 'FULL RAW EVIDENCE'
                        if name == 'fetch_url' else original_tool(agent, name, args, **kwargs))
    monkeypatch.setattr(orch, 'build', clipped_build)
    monkeypatch.setattr(orch, 'iter_content', model)
    api.post_message(room, rooms, 'task', 'Read and check the paginated source.')
    orch.handle_turn(room)
    if legacy_resume:
        assert api.get_room(room).pause is not None
        state = orch._load(room)
        state['source_reads'] = []
        for entry in state['tool_outputs']:
            entry.pop('args', None)
        original = state['tool_outputs'][0]
        state['tool_outputs'].extend({'agent_id': original['agent_id'], 'task_id': original['task_id'],
                                      'tool': 'read_file', 'output': 'Later unrelated file read.'}
                                     for _ in range(120))
        orch._save(room, state)
        api.resume_room(room, rooms.id, 'Keep the existing format.')
        orch.handle_turn(room)
    assert calls == (4 if legacy_resume else 3)
    assert api.get_room(room).pause.question == 'Deliver this result?'


def test_new_human_feedback_starts_a_fresh_but_bounded_review_cycle(rooms, monkeypatch):
    room='room_group_newsroom'
    retrying, writes, reviews, new_reviews = False, 0, 0, 0

    def model(messages, *args, **kwargs):
        nonlocal writes, reviews, new_reviews
        if 'output plan' in messages[1]['content']:
            action={'type':'plan','summary':'Prepare a memo','stages':[
                {'id':'work','assignee':'agent:editor','goal':'Save memo.md.','kind':'work','depends_on':[],'produces_artifact':True},
                {'id':'check','assignee':'agent:fact_checker','goal':'Check the memo.','kind':'review','depends_on':['work'],'revises':'work'},
            ]}
        elif 'output review' in messages[1]['content']:
            reviews+=1
            if retrying:new_reviews+=1
            action={'type':'review','passed':retrying and new_reviews==2,'content':'Verified the revised memo.' if retrying and new_reviews==2 else 'Correct the remaining defect.'}
        else:
            writes+=1
            action=({'type':'tool','name':'write_file','args':{'path':'memo.md','content':f'Actual memo version {writes}.'}}
                    if writes%2 else {'type':'reply','content':'Saved the memo.'})
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch,'iter_content',model)
    api.post_message(room,rooms,'task','Write and independently verify a memo.')
    orch.handle_turn(room)
    assert reviews==2
    api.resume_room(room,rooms.id,'yes');orch.handle_turn(room)
    assert orch.reopen_failed(room)
    retrying=True
    api.resume_room(room,rooms.id,'Please correct the outstanding findings and recheck the saved result.')
    orch.handle_turn(room)
    assert new_reviews==2
    assert api.get_room(room).pause.question=='Deliver this result?'
    api.resume_room(room,rooms.id,'yes');orch.handle_turn(room)
    parent,=[t for t in api.list_tasks(room) if t.parent_id is None]
    assert parent.status=='done'


def test_large_handoff_gets_enough_review_steps_to_read_every_page(rooms, monkeypatch):
    room = 'room_group_newsroom'
    writes, reads = 0, 0
    names = [f'part{i}.txt' for i in range(4)]

    def model(messages, *args, **kwargs):
        nonlocal writes, reads
        if 'output plan' in messages[1]['content']:
            action = {'type': 'plan', 'summary': 'Prepare and check four long files', 'stages': [
                {'id': 'write', 'assignee': 'agent:editor', 'goal': 'Save four long files.', 'kind': 'work', 'depends_on': [], 'produces_artifact': True},
                {'id': 'check', 'assignee': 'agent:fact_checker', 'goal': 'Read and check every file.', 'kind': 'review', 'depends_on': ['write']},
            ]}
        elif 'output review' in messages[1]['content']:
            if reads < 20:
                name = names[reads//5]
                path, = (workspace('agent:fact_checker')/'handoff').rglob(name)
                action = {'type': 'tool', 'name': 'read_file', 'args': {'path': path.relative_to(workspace('agent:fact_checker')).as_posix(), 'offset': (reads%5)*4000}}
                reads += 1
            else:
                action = {'type': 'review', 'passed': True, 'content': 'Read all twenty pages of the four saved files.'}
        else:
            action = ({'type': 'tool', 'name': 'write_file', 'args': {'path': names[writes], 'content': 'Validated text. ' * 1333}}
                      if writes < 4 else {'type': 'reply', 'content': 'Saved all four files.'})
            writes += 1
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, 'iter_content', model)
    api.post_message(room, rooms, 'task', 'Prepare four long text files and independently check every page.')
    orch.handle_turn(room)
    assert reads == 20
    assert api.get_room(room).pause.question == 'Deliver this result?'


@pytest.mark.parametrize('failure_kind', ['work', 'review'])
def test_completed_failed_attempt_can_be_reopened_for_visible_human_feedback(rooms, monkeypatch, failure_kind):
    monkeypatch.delenv('NLP_GUIDED_DEMO', raising=False)
    room = 'room_group_newsroom'
    retrying, writes, reviews = False, 0, 0

    def model(messages, *args, **kwargs):
        nonlocal writes, reviews
        if 'output plan' in messages[1]['content']:
            action = {'type': 'plan', 'summary': 'Prepare memo', 'stages': [
                {'id': 'write', 'assignee': 'agent:editor', 'goal': 'Save memo.md.', 'kind': 'work', 'depends_on': [], 'produces_artifact': True},
                {'id': 'check', 'assignee': 'agent:fact_checker', 'goal': 'Check the current memo.', 'kind': 'review', 'depends_on': ['write'], 'revises': 'write'},
            ]}
        elif 'output review' in messages[1]['content']:
            reviews += 1
            if reviews % 2:
                expected = 'Updated memo.' if retrying else 'Draft memo.'
                path = next(p for p in (workspace('agent:fact_checker')/'handoff').rglob('memo.md')
                            if p.read_text(encoding='utf-8') == expected)
                if retrying:
                    assert path.read_text(encoding='utf-8') == 'Updated memo.'
                action = {'type': 'tool', 'name': 'read_file', 'args': {'path':path.relative_to(workspace('agent:fact_checker')).as_posix()}}
            else:
                action = {'type': 'review', 'passed': retrying, 'content': 'The current memo was checked.'}
        elif failure_kind == 'work' and not retrying:
            action = {'type': 'reply', 'content': 'Unable to save the requested file.'}
        else:
            writes += 1
            action = ({'type': 'tool', 'name': 'write_file', 'args': {'path': 'memo.md', 'content': 'Updated memo.' if retrying else 'Draft memo.'}}
                      if writes % 2 else {'type': 'reply', 'content': 'Saved memo.md.'})
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, 'iter_content', model)
    api.post_message(room, rooms, 'task', 'Prepare and check a memo.')
    orch.handle_turn(room)
    if api.get_room(room).pause is not None:
        api.resume_room(room, rooms.id, 'yes')
        orch.handle_turn(room)
    assert orch.can_retry_failed(room)
    assert orch.reopen_failed(room)
    parent, = [t for t in api.list_tasks(room) if t.parent_id is None]
    assert parent.status == 'failed'
    assert not orch.can_retry_failed(room)
    retrying = True
    api.resume_room(room, rooms.id, 'Please revise and save the memo, then independently review it.')
    orch.handle_turn(room)
    assert api.get_room(room).pause.question == 'Deliver this result?'
    api.resume_room(room, rooms.id, 'yes')
    orch.handle_turn(room)
    parent, = [t for t in api.list_tasks(room) if t.parent_id is None]
    assert parent.status == 'done'


def test_retry_check_ignores_dispatch_state_without_parent(rooms):
    room = 'room_group_newsroom'
    orch._save(room, {'parent_id': 'task_missing'})
    assert not orch.can_retry_failed(room)


@pytest.mark.parametrize('required', [['search'], ['nonexistent_tool'], 'search'])
def test_stage_tool_requirements_are_checked_before_any_work_runs(rooms, required):
    from src.task_dispatcher import DispatchError, TaskDispatcher
    plan = {'type': 'plan', 'summary': 'Discover current public information', 'stages': [
        {'id': 'discover', 'assignee': 'agent:editor', 'goal': 'Discover current public information.',
         'kind': 'work', 'depends_on': [], 'requires_tools': required},
        {'id': 'check', 'assignee': 'agent:fact_checker', 'goal': 'Check the evidence.',
         'kind': 'review', 'depends_on': ['discover']},
    ]}
    with pytest.raises(DispatchError):
        TaskDispatcher('room_group_newsroom').create(plan)
    assert not api.list_tasks('room_group_newsroom')


def test_capable_research_can_feed_a_file_only_writer(rooms):
    from src.task_dispatcher import TaskDispatcher
    group = TaskDispatcher('room_group_newsroom').create({'type': 'plan', 'summary': 'Research and summarize', 'stages': [
        {'id': 'research', 'assignee': 'agent:reporter', 'goal': 'Collect public evidence.', 'kind': 'work', 'depends_on': [], 'requires_tools': ['search', 'fetch_url', 'write_file']},
        {'id': 'write', 'assignee': 'agent:editor', 'goal': 'Summarize the supplied evidence.', 'kind': 'work', 'depends_on': ['research'], 'requires_tools': ['read_file', 'write_file']},
        {'id': 'check', 'assignee': 'agent:fact_checker', 'goal': 'Check the summary.', 'kind': 'review', 'depends_on': ['write'], 'requires_tools': ['read_file']},
    ]})
    assert len(group.children) == 3


def test_separate_review_stages_each_get_a_bounded_revision(rooms, monkeypatch):
    room = 'room_group_newsroom'
    writes, reviews = {}, {}

    def model(messages, *args, **kwargs):
        if 'output plan' in messages[1]['content']:
            action = {'type': 'plan', 'summary': 'Prepare two checked notes', 'stages': [
                {'id': 'first', 'assignee': 'agent:editor', 'goal': 'Save first.md.', 'kind': 'work', 'depends_on': [], 'produces_artifact': True},
                {'id': 'check1', 'assignee': 'agent:fact_checker', 'goal': 'Check first.md.', 'kind': 'review', 'depends_on': ['first'], 'revises': 'first'},
                {'id': 'second', 'assignee': 'agent:editor', 'goal': 'Save second.md.', 'kind': 'work', 'depends_on': ['check1'], 'produces_artifact': True},
                {'id': 'check2', 'assignee': 'agent:fact_checker', 'goal': 'Check second.md.', 'kind': 'review', 'depends_on': ['second'], 'revises': 'second'},
            ]}
        else:
            task, = [t for t in api.list_tasks(room) if t.parent_id and t.status == 'running']
            name = 'first.md' if 'first.md' in task.goal else 'second.md'
            if 'output review' in messages[1]['content']:
                reviews[name] = reviews.get(name, 0) + 1
                action = {'type': 'review', 'passed': reviews[name] == 2, 'content': 'Checked the current note.' if reviews[name] == 2 else 'Revise the note before delivery.'}
            else:
                writes[name] = writes.get(name, 0) + 1
                action = ({'type': 'tool', 'name': 'write_file', 'args': {'path': name, 'content': 'Current note.'}}
                          if writes[name] % 2 else {'type': 'reply', 'content': 'Saved the current note.'})
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, 'iter_content', model)
    api.post_message(room, rooms, 'task', 'Prepare two short notes and check each one.')
    orch.handle_turn(room)
    assert reviews == {'first.md': 2, 'second.md': 2}
    assert api.get_room(room).pause.question == 'Deliver this result?'


@pytest.mark.parametrize('accept_retry', [True, False])
def test_guided_work_retry_keeps_original_goal_and_requires_review(rooms, monkeypatch, accept_retry):
    monkeypatch.setenv('NLP_GUIDED_DEMO', '1')
    room = 'room_group_newsroom'
    retrying, writes, reviews = False, 0, 0

    def model(messages, *args, **kwargs):
        nonlocal writes, reviews
        prompt = messages[1]['content']
        if 'output plan' in prompt:
            action = {'type': 'plan', 'summary': 'Prepare a memo', 'stages': [
                {'id': 'write', 'assignee': 'agent:editor', 'goal': 'Save memo.md from the request.',
                 'kind': 'work', 'depends_on': [], 'produces_artifact': True},
                {'id': 'check', 'assignee': 'agent:fact_checker', 'goal': 'Verify the memo.',
                 'kind': 'review', 'depends_on': ['write'], 'revises': 'write'},
            ]}
        elif 'output review' in prompt:
            reviews += 1
            action = {'type': 'review', 'passed': True, 'content': 'The current saved memo meets the request.'}
        elif not retrying:
            action = {'type': 'reply', 'content': 'The requested file could not be saved.'}
        else:
            assert 'Save memo.md from the request.' in prompt
            assert 'Save the actual memo and have it reviewed.' in prompt
            writes += 1
            action = ({'type': 'tool', 'name': 'write_file', 'args': {'path': 'memo.md', 'content': 'Requested memo.'}}
                      if writes == 1 else {'type': 'reply', 'content': 'Saved memo.md.'})
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, 'iter_content', model)
    api.post_message(room, rooms, 'task', 'Write a short memo to the staff.')
    orch.handle_turn(room)
    assert 'This stage failed' in api.get_room(room).pause.question
    assert orch._load(room)['failed_attempts'][0]['status'] == 'failed'
    retrying = True
    api.resume_room(room, rooms.id, 'Save the actual memo and have it reviewed.' if accept_retry else 'no')
    orch.handle_turn(room)
    if accept_retry:
        assert reviews == 1
        assert api.get_room(room).pause.question == 'Deliver this result?'
        api.resume_room(room, rooms.id, 'yes')
        orch.handle_turn(room)
    parent, = [task for task in api.list_tasks(room) if task.parent_id is None]
    assert (parent.status == 'done') is accept_retry


@pytest.mark.parametrize('room,writer,reviewer', [
    ('room_group_newsroom', 'agent:editor', 'agent:fact_checker'),
    ('room_group_fund', 'agent:research', 'agent:risk'),
])
@pytest.mark.parametrize('legacy_revision', ['', 'Earlier review note', None, [], ['old note'],
                                          {'task_id': 'earlier-task', 'findings': 'Old findings'}])
def test_saved_revision_formats_do_not_break_group_execution(rooms, monkeypatch, room, writer,
                                                            reviewer, legacy_revision):
    save = orch._save
    injected = False

    def save_with_old_state(room_id, state):
        nonlocal injected
        if not injected and state.get('parent_id'):
            state['revision'] = legacy_revision
            injected = True
        save(room_id, state)

    def model(messages, *args, **kwargs):
        prompt = messages[1]['content']
        if 'output plan' in prompt:
            action = {'type': 'plan', 'summary': 'Answer a question', 'stages': [
                {'id': 'answer', 'assignee': writer, 'goal': 'Say hello without creating files.',
                 'kind': 'work', 'depends_on': [], 'produces_artifact': False},
                {'id': 'check', 'assignee': reviewer, 'goal': 'Verify the greeting.',
                 'kind': 'review', 'depends_on': ['answer']},
            ]}
        elif 'output review' in prompt:
            action = {'type': 'review', 'passed': True, 'content': 'The greeting meets the request.'}
        else:
            assert 'Old findings' not in prompt
            action = {'type': 'reply', 'content': 'Hello.'}
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, '_save', save_with_old_state)
    monkeypatch.setattr(orch, 'iter_content', model)
    api.post_message(room, rooms, 'task', 'Say hello; do not create a file.')
    orch.handle_turn(room)
    assert injected
    assert api.get_room(room).pause.question == 'Deliver this result?'
    api.resume_room(room, rooms.id, 'yes')
    orch.handle_turn(room)
    parent, = [task for task in api.list_tasks(room) if task.parent_id is None]
    assert parent.status == 'done'


@pytest.fixture
def rooms(tmp_path, monkeypatch):
    monkeypatch.delenv("NLP_LEGACY_SCENE_WORKFLOWS", raising=False)
    store.set_data_root(tmp_path / "rooms")
    set_agent_root(tmp_path / "agents")
    human = Member("human:yan", "human", "yan")
    api.ensure_default_rooms(human)

    def forbidden(*args, **kwargs):
        raise AssertionError("A room name must not select a specialized workflow")

    monkeypatch.setattr(newsroom_workflow, "start", forbidden)
    monkeypatch.setattr(fund_workflow, "plan", forbidden)
    yield human
    set_agent_root(None)
    store.set_data_root(None)


@pytest.mark.parametrize('tamper_baseline', [False, True])
def test_partial_update_carries_verified_sidecars_to_review(rooms, monkeypatch, tamper_baseline):
    room, writer, reviewer = 'room_group_software', 'agent:dev', 'agent:qa'
    phase = 0
    writes = [0, 0]
    reviews = [0, 0]
    original = {'index.html': '<script src="app.js"></script><h1>Original</h1>',
                'app.js': 'console.log("original");', 'styles.css': 'body { color: black; }'}
    updated = '<script src="app.js"></script><h1>Updated</h1>'

    def model(messages, *args, **kwargs):
        user = messages[1]['content']
        if 'output plan' in user:
            action = {'type': 'plan', 'summary': 'Update the requested page', 'stages': [
                {'id': 'work', 'assignee': writer, 'goal': 'Save the requested page files', 'kind': 'work',
                 'depends_on': [], 'produces_artifact': True, 'reuse_delivery': bool(phase)},
                {'id': 'check', 'assignee': reviewer, 'goal': 'Check the actual page and dependencies',
                 'kind': 'review', 'depends_on': ['work'], 'revises': 'work'},
            ]}
        elif 'output review' in user:
            reviews[phase] += 1
            content = updated if phase else original['index.html']
            path = next(p for p in (workspace(reviewer) / 'handoff').rglob('index.html')
                        if p.read_text(encoding='utf-8') == content)
            if reviews[phase] == 1:
                assert (path.parent / 'styles.css').read_text(encoding='utf-8') == original['styles.css']
                if phase and tamper_baseline:
                    assert not (path.parent / 'app.js').exists()
                else:
                    assert (path.parent / 'app.js').read_text(encoding='utf-8') == original['app.js']
                assert not (path.parent / 'private.txt').exists()
                action = {'type': 'tool', 'name': 'read_file',
                          'args': {'path': path.relative_to(workspace(reviewer)).as_posix()}}
            else:
                action = {'type': 'review', 'passed': not (phase and tamper_baseline),
                          'content': 'The dependencies were checked against the approved bytes.'}
        else:
            number = writes[phase]
            writes[phase] += 1
            files = list(original.items()) if not phase else [('index.html', updated)]
            if number < len(files):
                name, body = files[number]
                action = {'type': 'tool', 'name': 'write_file', 'args': {'path': name, 'content': body}}
            else:
                action = {'type': 'reply', 'content': 'Saved the requested page.'}
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, 'iter_content', model)
    api.post_message(room, rooms, 'task', 'Create the page and its assets.')
    orch.handle_turn(room)
    api.resume_room(room, rooms.id, 'yes')
    orch.handle_turn(room)
    phase = 1
    (workspace(writer) / 'private.txt').write_text('Unrelated notes.', encoding='utf-8')
    if tamper_baseline:
        (workspace(writer) / 'app.js').write_text('Unapproved changes.', encoding='utf-8')
    api.post_message(room, rooms, 'task', 'Change the heading, keeping the existing assets.')
    orch.handle_turn(room)
    api.resume_room(room, rooms.id, 'yes')
    orch.handle_turn(room)
    parent = [t for t in api.list_tasks(room) if t.parent_id is None][-1]
    assert (parent.status == 'done') is not tamper_baseline


@pytest.mark.parametrize('declared_path', ['result.txt', '../result.txt', '.env', None])
def test_selected_existing_files_and_execution_outputs_receive_independent_review(rooms, monkeypatch, declared_path):
    calls = {'work': 0, 'review': 0}
    room = 'room_group_software'
    def model(messages, *args, **kwargs):
        user = messages[1]['content']
        if 'output plan' in user:
            action = {'type': 'plan', 'summary': 'Create an output file', 'stages': [
                {'id': 'create', 'assignee': 'agent:dev', 'goal': 'Create the requested output file',
                 'kind': 'work', 'depends_on': [], 'produces_artifact': True},
                {'id': 'verify', 'assignee': 'agent:qa', 'goal': 'Read and verify the created file',
                 'kind': 'review', 'depends_on': ['create'], 'revises': 'create'},
            ]}
        elif 'output review' in user:
            calls['review'] += 1
            path, = (workspace('agent:qa') / 'handoff').rglob('result.txt')
            assert path.read_text(encoding='utf-8') == 'Actual execution output.'
            action = ({'type': 'tool', 'name': 'read_file',
                       'args': {'path': path.relative_to(workspace('agent:qa')).as_posix()}}
                      if calls['review'] == 1 else
                      {'type': 'review', 'passed': True, 'content': 'Read the actual execution-created file.'})
        else:
            calls['work'] += 1
            action = ({'type': 'tool', 'name': 'run_python', 'args': {
                'code': 'from pathlib import Path; Path("result.txt").write_text("Actual execution output.", encoding="utf-8")'}}
                      if calls['work'] == 1 else
                      {'type': 'reply', 'content': 'Created the output file.',
                       'artifacts': [declared_path] if declared_path else []})
        return iter([json.dumps(action)])
    monkeypatch.setattr(orch, 'iter_content', model)
    # Existing files need an eligible explicit selection; actual execution writes
    # are observed separately without requiring a second, cosmetic file edit.
    if declared_path is not None:
        root = workspace('agent:dev')
        root.mkdir(parents=True, exist_ok=True)
        (root / 'result.txt').write_text('Actual execution output.', encoding='utf-8')
        (root / '.env').write_text('LOCAL_SECRET=private', encoding='utf-8')
    api.post_message(room, rooms, 'task', 'Create a small output file and check it independently.')
    orch.handle_turn(room)
    if api.get_room(room).pause:
        api.resume_room(room, rooms.id, 'yes')
        orch.handle_turn(room)
    parent, = [t for t in api.list_tasks(room) if t.parent_id is None]
    assert (parent.status == 'done') is (declared_path in ('result.txt', None))
    assert bool(calls['review']) is (declared_path in ('result.txt', None))


@pytest.mark.parametrize('declaration_in_content', [False, True])
def test_explicit_final_selection_excludes_an_obsolete_draft_without_deleting_it(rooms, monkeypatch, declaration_in_content):
    room = 'room_group_newsroom'
    work, review = 0, 0
    def model(messages, *args, **kwargs):
        nonlocal work, review
        if 'output plan' in messages[1]['content']:
            action = {'type': 'plan', 'summary': 'Prepare the final note', 'stages': [
                {'id': 'write', 'assignee': 'agent:editor', 'goal': 'Prepare the final note',
                 'kind': 'work', 'depends_on': [], 'produces_artifact': True},
                {'id': 'check', 'assignee': 'agent:fact_checker', 'goal': 'Verify the final selected note',
                 'kind': 'review', 'depends_on': ['write']},
            ]}
        elif 'output review' in messages[1]['content']:
            review += 1
            path, = (workspace('agent:fact_checker') / 'handoff').rglob('final.md')
            assert not list((workspace('agent:fact_checker') / 'handoff').rglob('old.md'))
            assert path.read_text(encoding='utf-8') == 'Current, checked version.'
            action = ({'type': 'tool', 'name': 'read_file',
                       'args': {'path': path.relative_to(workspace('agent:fact_checker')).as_posix()}}
                      if review == 1 else {'type': 'review', 'passed': True, 'content': 'Checked the final selected version.'})
        else:
            work += 1
            if work <= 2:
                name, body = [('old.md', 'Obsolete draft.'), ('final.md', 'Current, checked version.')][work - 1]
                action = {'type': 'tool', 'name': 'write_file', 'args': {'path': name, 'content': body}}
            else:
                action = {'type': 'reply', 'content': 'The final note is ready.'}
                if declaration_in_content:
                    action['content'] += '\nartifacts:["final.md"]'
                else:
                    action['artifacts'] = ['final.md']
        return iter([json.dumps(action)])
    monkeypatch.setattr(orch, 'iter_content', model)
    api.post_message(room, rooms, 'task', 'Prepare and verify one final note.')
    orch.handle_turn(room)
    api.resume_room(room, rooms.id, 'yes')
    orch.handle_turn(room)
    parent, = [task for task in api.list_tasks(room) if task.parent_id is None]
    from src.stage_handoffs import delivery_manifest
    files = [entry for entries in delivery_manifest(room, parent.id)['artifacts'].values() for entry in entries]
    assert [entry['path'] for entry in files] == ['final.md']
    assert (workspace('agent:editor') / 'old.md').read_text(encoding='utf-8') == 'Obsolete draft.'


@pytest.mark.parametrize('invalid_first_plan', [False, True])
@pytest.mark.parametrize("room,writer,checker,task_text,output_name", [
    ("room_group_newsroom", "agent:editor", "agent:fact_checker", "Proofread the supplied staff handbook and save a concise correction list.", "result.md"),
    ("room_group_fund", "agent:marketing", "agent:risk", "Prepare a Markdown agenda for our team onboarding meeting; do not propose investments.", "result.md"),
    ("room_group_fund", "agent:research", "agent:risk", "Write a Python Celsius-to-Fahrenheit conversion function for our data import.", "result.py"),
])
def test_rooms_execute_request_specific_plans_without_specialized_routing(rooms, monkeypatch, room, writer, checker, task_text, output_name, invalid_first_plan):
    counts = {}
    plans = []
    body = "def c_to_f(c):\n    return c * 9 / 5 + 32\n" if output_name.endswith('.py') else "# Requested deliverable\n" + task_text
    old_note = workspace(writer) / 'unrelated_previous_task.txt'
    old_note.parent.mkdir(parents=True, exist_ok=True)
    old_note.write_text('Notes from a different request.', encoding='utf-8')

    def model(messages, stop=None, **kwargs):
        system, user = messages[0]["content"], messages[1]["content"]
        if "output plan" in user:
            assert task_text in user
            plan = {"type": "plan", "summary": task_text, "stages": [
                {"id": "compose", "assignee": writer, "goal": task_text, "kind": "work", "depends_on": [],
                 "produces_artifact": True},
                {"id": "verify", "assignee": checker, "goal": "Verify the requested document", "kind": "review",
                 "depends_on": ["compose"], "revises": "compose"},
            ]}
            if invalid_first_plan and not plans:
                plan['stages'][1]['produces_artifact'] = True
            elif invalid_first_plan:
                assert 'Review verify cannot be the implementation stage' in user
            plans.append(plan)
            return iter([json.dumps(plan)])
        role = "writer" if f"你是 {api.get_room(room).member_by_id(writer).name}。" in system else "other"
        if "output review" in user:
            paths = list((workspace(checker) / "handoff").rglob(output_name))
            assert paths and paths[0].read_text(encoding="utf-8") == body
            counts["review"] = counts.get("review", 0) + 1
            if counts["review"] == 1:
                action = {"type": "tool", "name": "read_file", "args": {"path": paths[0].relative_to(workspace(checker)).as_posix()}}
            else:
                action = {"type": "review", "passed": True, "content": "The document matches the requested scope."}
        elif role == "writer":
            counts["write"] = counts.get("write", 0) + 1
            if output_name.endswith('.py'):
                assert "append_file that block next" not in user
            action = ({"type": "tool", "name": "write_file", "args": {"path": output_name, "content": body}}
                      if counts["write"] == 1 else {"type": "reply", "content": f"Saved {output_name}."})
        else:
            action = {"type": "reply", "content": "The requested document is ready for your review."}
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, "iter_content", model)
    api.post_message(room, rooms, "task", task_text)
    orch.handle_turn(room)
    assert len(plans) == (2 if invalid_first_plan else 1)
    assert (workspace(writer) / output_name).read_text(encoding="utf-8") == body
    if output_name.endswith('.py'):
        import runpy
        converted = runpy.run_path(str(workspace(writer) / output_name))['c_to_f']
        assert converted(0) == 32 and converted(100) == 212
    assert api.get_room(room).pause.question == "Deliver this result?"
    children = [t for t in api.list_tasks(room) if t.parent_id]
    assert [t.assignee for t in children] == [writer, checker]
    assert all(t.status == "done" for t in children)


def test_invalid_plan_cannot_silently_select_a_fixed_scene_pipeline(rooms, monkeypatch):
    monkeypatch.setattr(orch, "_run_agent", lambda *a, **kw: {"type": "reply", "content": "No plan"})
    room = api.get_room("room_group_newsroom")
    with pytest.raises(orch.LLMError, match="task-specific plan"):
        orch._plan(room.id, room.members[1])
    assert api.list_tasks(room.id) == []


def test_conversational_work_can_read_input_and_answer_without_writing_a_report(rooms, monkeypatch):
    room = 'room_group_newsroom'
    notes = workspace('agent:editor') / 'notes.txt'
    notes.parent.mkdir(parents=True, exist_ok=True)
    notes.write_text('The support desk is open Monday to Friday.', encoding='utf-8')
    calls = 0

    def model(messages, *args, **kwargs):
        nonlocal calls
        user = messages[1]['content']
        if 'output plan' in user:
            action = {'type': 'plan', 'summary': 'Answer the opening-hours question', 'stages': [
                {'id': 'answer', 'assignee': 'agent:editor', 'goal': 'Read notes.txt and answer when the desk is open.',
                 'kind': 'work', 'depends_on': [], 'produces_artifact': False},
                {'id': 'verify', 'assignee': 'agent:fact_checker', 'goal': 'Check the answer against the supplied text.',
                 'kind': 'review', 'depends_on': ['answer']},
            ]}
        elif 'output review' in user:
            action = {'type': 'review', 'passed': True, 'content': 'The answer matches the supplied opening hours.'}
        elif '你是 Editor。' in messages[0]['content']:
            calls += 1
            action = ({'type': 'tool', 'name': 'read_file', 'args': {'path': 'notes.txt'}} if calls == 1 else
                      {'type': 'reply', 'content': 'The support desk is open Monday to Friday.'})
        else:
            action = {'type': 'reply', 'content': 'The question has been answered.'}
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, 'iter_content', model)
    api.post_message(room, rooms, 'task', 'Read the supplied notes and tell me when the support desk is open. Do not create a file.')
    orch.handle_turn(room)
    assert calls == 2
    assert api.get_room(room).pause.question == 'Deliver this result?'
    assert [path.name for path in workspace('agent:editor').glob('*') if path.is_file()] == ['notes.txt']


@pytest.mark.parametrize("missing_artifact", [False, True])
def test_saved_file_does_not_replace_a_missing_review_and_claims_do_not_replace_files(rooms, monkeypatch, missing_artifact):
    room = "room_group_newsroom"
    writes = 0

    def model(messages, *args, **kwargs):
        nonlocal writes
        user = messages[1]['content']
        if 'output plan' in user:
            action = {"type": "plan", "summary": "Prepare a memo", "stages": [
                {"id": "draft", "assignee": "agent:editor", "goal": "Save the memo", "kind": "work",
                 "depends_on": [], "produces_artifact": True},
                {"id": "check", "assignee": "agent:fact_checker", "goal": "Check the memo", "kind": "review",
                 "depends_on": ["draft"], "revises": "draft"},
            ]}
        elif 'output review' in user:
            action = {"type": "reply", "content": "The memo exists."}
        elif not missing_artifact and writes == 0:
            writes += 1
            action = {"type": "tool", "name": "write_file", "args": {"path": "memo.md", "content": "A real memo."}}
        else:
            action = {"type": "reply", "content": "Saved memo.md."}
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, 'iter_content', model)
    api.post_message(room, rooms, 'task', 'Save and independently review a memo.')
    orch.handle_turn(room)
    if api.get_room(room).pause is not None:
        # Even explicit human acceptance cannot turn a failed/missing review into success.
        api.resume_room(room, rooms.id, 'yes')
        orch.handle_turn(room)
    assert api.get_room(room).status == 'stopped'
    assert api.get_room(room).pause is None
    failed = [task for task in api.list_tasks(room) if task.status == 'failed' and task.parent_id]
    assert len(failed) == 1
    assert failed[0].assignee == ('agent:editor' if missing_artifact else 'agent:fact_checker')


@pytest.mark.parametrize('review_passes', [True, False])
def test_model_failure_after_saved_draft_still_requires_independent_review(rooms, monkeypatch, review_passes):
    room = 'room_group_newsroom'
    counts = {'write': 0, 'review': 0}

    def model(messages, *args, **kwargs):
        user = messages[1]['content']
        if 'output plan' in user:
            action = {'type': 'plan', 'summary': 'Prepare memo', 'stages': [
                {'id': 'draft', 'assignee': 'agent:editor', 'goal': 'Save a memo', 'kind': 'work',
                 'depends_on': [], 'produces_artifact': True},
                {'id': 'verify', 'assignee': 'agent:fact_checker', 'goal': 'Read and check memo',
                 'kind': 'review', 'depends_on': ['draft']},
            ]}
        elif 'output review' in user:
            counts['review'] += 1
            if counts['review'] == 1:
                path, = (workspace('agent:fact_checker') / 'handoff').rglob('memo.md')
                action = {'type': 'tool', 'name': 'read_file', 'args': {'path': path.relative_to(workspace('agent:fact_checker')).as_posix()}}
            else:
                action = {'type': 'review', 'passed': review_passes, 'content': 'Checked the actual memo.'}
        elif '你是 Editor。' in messages[0]['content']:
            counts['write'] += 1
            if counts['write'] > 1:
                raise orch.LLMError('Connection interrupted after the save')
            action = {'type': 'tool', 'name': 'write_file', 'args': {'path': 'memo.md', 'content': 'Actual memo text.'}}
        else:
            action = {'type': 'reply', 'content': 'The review result is ready.'}
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, 'iter_content', model)
    api.post_message(room, rooms, 'task', 'Save a memo and check it independently.')
    orch.handle_turn(room)
    assert counts['review'] >= 2
    assert any(m.sender.id == 'system:status' and 'Draft preserved' in m.content for m in api.list_messages(room))
    if api.get_room(room).pause is not None:
        api.resume_room(room, rooms.id, 'yes')
        orch.handle_turn(room)
    parent, = [task for task in api.list_tasks(room) if task.parent_id is None]
    assert (parent.status == 'done') is review_passes


@pytest.mark.parametrize('persistent', [False, True])
def test_empty_model_reply_is_retried_once_without_executing_a_tool(rooms, monkeypatch, persistent):
    calls = []

    def model(messages, *args, **kwargs):
        calls.append(messages)
        if len(calls) == 1 or persistent:
            raise orch.LLMError('The model returned empty content')
        assert 'No tool ran' in messages[1]['content']
        return iter([json.dumps({'type': 'reply', 'content': 'The support desk is open Monday to Friday.'})])

    monkeypatch.setattr(orch, 'iter_content', model)
    monkeypatch.setattr(orch, '_invoke', lambda *args, **kwargs: pytest.fail('An empty response must not run tools'))
    result = orch._run_agent('room_group_newsroom', 'agent:editor', 'Answer the opening-hours question.', post=False)
    assert len(calls) == 2
    if persistent:
        assert result is None
        assert api.get_room('room_group_newsroom').status == 'stopped'
    else:
        assert result['content'] == 'The support desk is open Monday to Friday.'


@pytest.mark.parametrize('review_passes', [True, False])
def test_reviewer_clarification_preserves_review_protocol_and_verdict(rooms, monkeypatch, review_passes):
    room = 'room_group_newsroom'
    calls = {'write': 0, 'review': 0}

    def model(messages, *args, **kwargs):
        user = messages[1]['content']
        if 'output plan' in user:
            action = {'type': 'plan', 'summary': 'Prepare a memo', 'stages': [
                {'id': 'draft', 'assignee': 'agent:editor', 'goal': 'Save the memo', 'kind': 'work',
                 'depends_on': [], 'produces_artifact': True},
                {'id': 'check', 'assignee': 'agent:fact_checker', 'goal': 'Verify the memo', 'kind': 'review',
                 'depends_on': ['draft']},
            ]}
        elif 'output review' in user:
            calls['review'] += 1
            if calls['review'] == 1:
                path, = (workspace('agent:fact_checker') / 'handoff').rglob('memo.md')
                action = {'type': 'tool', 'name': 'read_file', 'args': {'path': path.relative_to(workspace('agent:fact_checker')).as_posix()}}
            elif calls['review'] == 2:
                action = {'type': 'pause', 'question': 'Which audience should I verify against?'}
            else:
                assert 'The person answered: Our staff.' in user
                action = {'type': 'review', 'passed': review_passes, 'content': 'Checked the memo against the staff requirements.'}
        else:
            calls['write'] += 1
            action = ({'type': 'tool', 'name': 'write_file', 'args': {'path': 'memo.md', 'content': 'Memo for our staff.'}}
                      if calls['write'] == 1 else {'type': 'reply', 'content': 'Saved the staff memo.'})
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, 'iter_content', model)
    api.post_message(room, rooms, 'task', 'Prepare and independently verify a staff memo.')
    orch.handle_turn(room)
    assert api.get_room(room).pause.question == 'Which audience should I verify against?'
    api.resume_room(room, rooms.id, 'Our staff.')
    orch.handle_turn(room)
    assert calls['review'] == 3
    assert api.get_room(room).pause.question == 'Deliver this result?'
    api.resume_room(room, rooms.id, 'yes')
    orch.handle_turn(room)
    parent, = [task for task in api.list_tasks(room) if task.parent_id is None]
    assert (parent.status == 'done') is review_passes


def test_clarification_cannot_bypass_required_artifact_check(rooms, monkeypatch):
    room = 'room_group_newsroom'
    turns = 0

    def model(messages, *args, **kwargs):
        nonlocal turns
        if 'output plan' in messages[1]['content']:
            action = {'type': 'plan', 'summary': 'Prepare memo', 'stages': [
                {'id': 'draft', 'assignee': 'agent:editor', 'goal': 'Save memo.md', 'kind': 'work',
                 'depends_on': [], 'produces_artifact': True},
                {'id': 'check', 'assignee': 'agent:fact_checker', 'goal': 'Verify memo', 'kind': 'review',
                 'depends_on': ['draft']},
            ]}
        else:
            turns += 1
            action = ({'type': 'pause', 'question': 'Who is the memo for?'} if turns == 1 else
                      {'type': 'reply', 'content': 'Saved memo.md.'})
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, 'iter_content', model)
    api.post_message(room, rooms, 'task', 'Save and verify memo.md.')
    orch.handle_turn(room)
    api.resume_room(room, rooms.id, 'Our staff.')
    orch.handle_turn(room)
    assert api.get_room(room).status == 'stopped'
    draft, = [task for task in api.list_tasks(room) if task.assignee == 'agent:editor']
    assert draft.status == 'failed'
    assert not (workspace('agent:editor') / 'memo.md').exists()


def test_review_receives_current_artifacts_through_an_intermediate_evidence_stage(rooms, monkeypatch):
    room = 'room_group_newsroom'
    counts = {}
    old = workspace('agent:fact_checker') / 'handoff' / 'old' / 'memo.md'
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_text('Obsolete baseline.', encoding='utf-8')

    def model(messages, *args, **kwargs):
        user, system = messages[1]['content'], messages[0]['content']
        if 'output plan' in user:
            action = {'type': 'plan', 'summary': 'Prepare and verify memo', 'stages': [
                {'id': 'private', 'assignee': 'agent:reporter', 'goal': 'Save an unrelated private scratch note',
                 'kind': 'work', 'depends_on': [], 'produces_artifact': True},
                {'id': 'draft', 'assignee': 'agent:editor', 'goal': 'Save current memo',
                 'kind': 'work', 'depends_on': [], 'produces_artifact': True},
                {'id': 'inspect', 'assignee': 'agent:fact_checker', 'goal': 'Preliminary inspection',
                 'kind': 'work', 'depends_on': ['draft'], 'produces_artifact': False},
                {'id': 'review', 'assignee': 'agent:fact_checker', 'goal': 'Verify current memo and inspection evidence',
                 'kind': 'review', 'depends_on': ['inspect']},
            ]}
        elif 'output review' in user or 'Complete this stage with a substantive answer.' in user:
            paths = [path for path in (workspace('agent:fact_checker') / 'handoff').rglob('memo.md')
                     if path.read_text(encoding='utf-8') == 'Current evidence.']
            assert paths and any(path.relative_to(workspace('agent:fact_checker')).as_posix() in user
                                 for path in paths)
            assert not list((workspace('agent:fact_checker') / 'handoff').rglob('private.md'))
            action = ({'type': 'review', 'passed': True, 'content': 'Verified the current memo and the inspection evidence.'}
                      if 'output review' in user else {'type': 'reply', 'content': 'Inspected the current memo.'})
        else:
            reporter = '你是 Reporter。' in system
            role = 'reporter' if reporter else 'editor'
            counts[role] = counts.get(role, 0) + 1
            name, body = ('private.md', 'Unrelated private scratch.') if reporter else ('memo.md', 'Current evidence.')
            action = ({'type': 'tool', 'name': 'write_file', 'args': {'path': name, 'content': body}}
                      if counts[role] == 1 else {'type': 'reply', 'content': f'Saved {name}.'})
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, 'iter_content', model)
    api.post_message(room, rooms, 'task', 'Prepare a current memo with preliminary inspection and final review.')
    orch.handle_turn(room)
    assert api.get_room(room).pause.question == 'Deliver this result?'


@pytest.mark.parametrize('invalid_assignment', [False, True])
def test_followup_uses_coordinator_assignment_instead_of_a_fixed_newsroom_worker(rooms, monkeypatch, invalid_assignment):
    from src.task_dispatcher import TaskDispatcher

    room = 'room_group_newsroom'
    dispatcher = TaskDispatcher(room)
    group = dispatcher.create({'type': 'plan', 'summary': 'Prepare a staff handbook', 'stages': [
        {'id': 'edit', 'assignee': 'agent:editor', 'goal': 'Edit handbook.html', 'kind': 'work', 'depends_on': []},
        {'id': 'check', 'assignee': 'agent:fact_checker', 'goal': 'Verify the handbook', 'kind': 'review', 'depends_on': ['edit']},
    ]}, coordinator_id='agent:chief_editor')
    for _ in range(2):
        task = dispatcher.start_next()
        dispatcher.complete(task.id, 'Original work completed.')
    orch._save(room, {'parent_id': group.parent.id, 'review_passed': True, 'stage_artifacts': {
        group.children[0].id: [{'path': 'handbook.html'}],
    }})

    def selection(room_id, coordinator, instruction, **kwargs):
        assert coordinator == 'agent:chief_editor'
        assert 'handbook.html' in instruction and 'edit_file' in instruction
        return {'type': 'reply', 'content': 'Assignment selected.',
                'worker': [] if invalid_assignment else 'agent:editor',
                'reviewer': 'agent:fact_checker', 'produces_artifact': True}

    monkeypatch.setattr(orch, '_run_agent', selection)
    monkeypatch.setattr(orch, '_drive', lambda room_id: None)
    if invalid_assignment:
        with pytest.raises(orch.LLMError, match='usable follow-up assignment'):
            orch._continue_same(room, 'Correct the source link in handbook.html.')
        assert len(dispatcher.snapshot().children) == 2
    else:
        orch._continue_same(room, 'Correct the source link in handbook.html.')
        updated = dispatcher.snapshot()
        assert [task.assignee for task in updated.children[-2:]] == ['agent:editor', 'agent:fact_checker']
        assert updated.stages[-2].produces_artifact is True
        assert updated.stages[-1].revises == updated.stages[-2].id


def test_failed_review_can_retry_after_human_feedback_and_must_recheck_changed_file(rooms, monkeypatch):
    room = 'room_group_newsroom'
    turns = {'writer': 0, 'checker': 0}

    def model(messages, *args, **kwargs):
        user = messages[1]['content']
        if 'output plan' in user:
            action = {'type': 'plan', 'summary': 'Prepare a scope memo', 'stages': [
                {'id': 'draft', 'assignee': 'agent:editor', 'goal': 'Save scope memo', 'kind': 'work',
                 'depends_on': [], 'produces_artifact': True},
                {'id': 'verify', 'assignee': 'agent:fact_checker', 'goal': 'Check required scope', 'kind': 'review',
                 'depends_on': ['draft'], 'revises': 'draft'},
            ]}
        elif 'output review' in user:
            turns['checker'] += 1
            paths = [path for path in (workspace('agent:fact_checker') / 'handoff').rglob('memo.md')
                     if path.relative_to(workspace('agent:fact_checker')).as_posix() in user]
            if turns['checker'] % 2:
                action = {'type': 'tool', 'name': 'read_file', 'args': {
                    'path': paths[-1].relative_to(workspace('agent:fact_checker')).as_posix()}}
            else:
                passed = any(path.read_text(encoding='utf-8') == 'Fixed memo includes required scope.' for path in paths)
                action = {'type': 'review', 'passed': passed,
                          'content': 'Scope verified.' if passed else 'Memo lacks the required scope.'}
        else:
            turns['writer'] += 1
            if turns['writer'] % 2:
                if turns['writer'] >= 3:
                    assert 'Memo lacks the required scope.' in user
                body = 'Fixed memo includes required scope.' if turns['writer'] >= 5 else 'Initial memo.'
                action = {'type': 'tool', 'name': 'write_file', 'args': {'path': 'memo.md', 'content': body}}
            else:
                action = {'type': 'reply', 'content': 'Saved memo.md.'}
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, 'iter_content', model)
    api.post_message(room, rooms, 'task', 'Save and verify a memo with the required scope.')
    orch.handle_turn(room)
    parent, = [task for task in api.list_tasks(room) if task.parent_id is None]
    assert parent.status == 'failed'
    api.resume_room(room, rooms.id, 'Please address the missing scope and independently recheck the saved file.')
    orch.handle_turn(room)
    assert turns['checker'] == 6
    assert api.get_room(room).pause.question == 'Deliver this result?'
    api.resume_room(room, rooms.id, 'yes')
    orch.handle_turn(room)
    assert [task for task in api.list_tasks(room) if task.parent_id is None][0].status == 'done'
    assert any(message.content == 'Memo lacks the required scope.' for message in api.list_messages(room))


@pytest.mark.parametrize('tampered', [False, True])
def test_finalization_can_forward_unchanged_owned_inputs_but_not_untracked_changes(rooms, monkeypatch, tampered):
    room = 'room_group_newsroom'
    turns = {'writer': 0, 'review': 0}

    def model(messages, *args, **kwargs):
        user = messages[1]['content']
        if 'output plan' in user:
            action = {'type': 'plan', 'summary': 'Prepare and finalize memo', 'stages': [
                {'id': 'draft', 'assignee': 'agent:editor', 'goal': 'Save memo', 'kind': 'work',
                 'depends_on': [], 'produces_artifact': True},
                {'id': 'check', 'assignee': 'agent:fact_checker', 'goal': 'Verify memo', 'kind': 'review',
                 'depends_on': ['draft']},
                {'id': 'finalize', 'assignee': 'agent:editor', 'goal': 'Finalize unchanged files if there are no defects',
                 'kind': 'work', 'depends_on': ['check'], 'produces_artifact': True},
                {'id': 'final_check', 'assignee': 'agent:fact_checker', 'goal': 'Verify final files', 'kind': 'review',
                 'depends_on': ['finalize']},
            ]}
        elif 'output review' in user:
            turns['review'] += 1
            paths = list((workspace('agent:fact_checker') / 'handoff').rglob('memo.md'))
            assert any(path.read_text(encoding='utf-8') == 'Verified memo.' for path in paths)
            action = {'type': 'review', 'passed': True, 'content': 'Verified the saved memo.'}
        else:
            turns['writer'] += 1
            if turns['writer'] == 1:
                action = {'type': 'tool', 'name': 'write_file', 'args': {'path': 'memo.md', 'content': 'Verified memo.'}}
            elif turns['writer'] == 3:
                action = {'type': 'tool', 'name': 'read_file', 'args': {'path': 'memo.md'}}
            else:
                if tampered and turns['writer'] == 4:
                    (workspace('agent:editor') / 'memo.md').write_text('Untracked change.', encoding='utf-8')
                action = {'type': 'reply', 'content': 'The existing memo is finalized with no changes required.'}
        return iter([json.dumps(action)])

    monkeypatch.setattr(orch, 'iter_content', model)
    api.post_message(room, rooms, 'task', 'Prepare, verify, and finalize the memo.')
    orch.handle_turn(room)
    if tampered:
        assert api.get_room(room).status == 'stopped'
        assert turns['review'] == 1
    else:
        assert turns['review'] == 2
        assert api.get_room(room).pause.question == 'Deliver this result?'


@pytest.mark.parametrize('target_name', ['research', 'unrelated', 'missing'])
def test_review_retry_can_reopen_upstream_research_but_not_unrelated_work(rooms, target_name):
    from src.task_dispatcher import DispatchError, TaskDispatcher

    dispatcher = TaskDispatcher('room_group_newsroom')
    group = dispatcher.create({'type': 'plan', 'summary': 'Research and write', 'stages': [
        {'id': 'unrelated', 'assignee': 'agent:chief_editor', 'goal': 'Unrelated completed note', 'kind': 'work', 'depends_on': []},
        {'id': 'research', 'assignee': 'agent:reporter', 'goal': 'Gather sources', 'kind': 'work', 'depends_on': []},
        {'id': 'draft', 'assignee': 'agent:editor', 'goal': 'Write the article', 'kind': 'work', 'depends_on': ['research']},
        {'id': 'review', 'assignee': 'agent:fact_checker', 'goal': 'Verify the article', 'kind': 'review',
         'depends_on': ['draft'], 'revises': 'draft'},
    ]}, coordinator_id='agent:chief_editor')
    for _ in range(3):
        task = dispatcher.start_next()
        dispatcher.complete(task.id, 'Completed.')
    review = dispatcher.start_next()
    dispatcher.fail(review.id, 'The sources need new research.')
    target = next((task.id for task, stage in zip(group.children, group.stages) if stage.id == target_name), 'missing')
    if target_name == 'research':
        updated = dispatcher.retry_failed_review(review.id, 'Rework the source evidence.', target_id=target)
        assert updated.parent.status == 'running'
        assert [task.status for task in updated.children] == ['done', 'pending', 'pending', 'pending']
        assert dispatcher.start_next().id == target
    else:
        with pytest.raises(DispatchError):
            dispatcher.retry_failed_review(review.id, 'Retry.', target_id=target)
        assert dispatcher.snapshot().parent.status == 'failed'
        assert dispatcher.snapshot().children[0].status == 'done'
