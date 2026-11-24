import pytest

from src.code_checks import python_findings
from src.sandbox import set_agent_root, workspace


@pytest.fixture(autouse=True)
def isolated(tmp_path):
    set_agent_root(tmp_path/'agents')
    yield
    set_agent_root(None)


def test_missing_global_is_reported_and_disappears_when_the_file_is_completed():
    path = workspace('agent:coder')/'view.py'
    source = 'def render():\n    return PAGE.format(title="Report")\n'
    path.write_text(source, encoding='utf-8')
    assert 'PAGE' in ' '.join(python_findings('agent:coder', 'view.py'))
    path.write_text(source+'\nPAGE = "<h1>{title}</h1>"\n', encoding='utf-8')
    assert python_findings('agent:coder', 'view.py') == []
    namespace = {}
    exec(path.read_text(encoding='utf-8'), namespace)
    assert namespace['render']() == '<h1>Report</h1>'


def test_imports_builtins_closures_and_module_metadata_are_not_reported():
    path = workspace('agent:coder')/'library.py'
    path.write_text('import os\nVALUE=3\ndef outer(x):\n    def inner(y):\n        return str(x+y+VALUE)+os.path.basename(__file__)\n    return inner\n', encoding='utf-8')
    assert python_findings('agent:coder', 'library.py') == []


def test_static_check_does_not_execute_the_saved_program():
    path = workspace('agent:coder')/'side_effect.py'
    path.write_text('from pathlib import Path\nPath("SHOULD_NOT_EXIST").write_text("bad")\nraise RuntimeError("do not run")\n', encoding='utf-8')
    assert python_findings('agent:coder', 'side_effect.py') == []
    assert not (path.parent/'SHOULD_NOT_EXIST').exists()


def test_syntax_errors_are_advisory_and_outside_paths_cannot_be_read():
    path = workspace('agent:coder')/'broken.py'
    path.write_text('def broken(:\n', encoding='utf-8')
    assert 'syntax error' in ' '.join(python_findings('agent:coder', 'broken.py'))
    assert python_findings('agent:coder', '../outside.py') == []
