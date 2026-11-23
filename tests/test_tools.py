from pathlib import Path

import pytest

from src.agents import FOLDERS, load_profile
from src.sandbox import set_agent_root, workspace
from src.tools import TOOL_USAGE, run, run_execution, tool_usage

CODER = "agent:coder"


@pytest.fixture(autouse=True)
def sandbox(tmp_path: Path):
    set_agent_root(tmp_path)
    yield
    set_agent_root(None)


def test_file_roundtrip():
    assert run(CODER, "write_file", {"path": "notes.md", "content": "Hello"}) == "Wrote notes.md"
    assert run(CODER, "append_file", {"path": "notes.md", "content": " world"}) == "Appended to notes.md"
    assert (
        run(CODER, "edit_file", {"path": "notes.md", "old": "world", "new": "there"})
        == "Updated notes.md"
    )
    assert run(CODER, "read_file", {"path": "notes.md"}) == "Hello there"
    assert "notes.md" in run(CODER, "list_files", {})
    assert run(CODER, "delete_file", {"path": "notes.md"}, approved=True) == "Deleted notes.md"
    assert run(CODER, "list_files", {}) == "Workspace is empty"


def test_read_file_pages_by_character_and_preserves_full_small_reads():
    path = "long.txt"
    content = "甲" * 4000 + "第二页\n"
    run(CODER, "write_file", {"path": path, "content": content})
    first = run(CODER, "read_file", {"path": path})
    marker, _, text = first.partition("\n")
    assert "offset=4000" in marker
    assert text + run(CODER, "read_file", {"path": path, "offset": 4000}) == content
    assert "offset must be" in run(CODER, "read_file", {"path": path, "offset": -1})
    assert "limit must be" in run(CODER, "read_file", {"path": path, "limit": True})


def test_missing_handoff_read_offers_exact_paths_without_opening_another_version():
    paths = ['handoff/abc123/brief.md', 'handoff/def456/brief.md']
    for path in paths:
        run(CODER, 'write_file', {'path': path, 'content': 'PRIVATE FILE CONTENT'})
    result = run(CODER, 'read_file', {'path': 'handoff/abc1234/brief.md'})
    assert result.startswith('No such file: handoff/abc1234/brief.md')
    assert all(path in result for path in paths)
    assert 'PRIVATE FILE CONTENT' not in result
    assert run(CODER, 'read_file', {'path': paths[0]}) == 'PRIVATE FILE CONTENT'


def test_write_actions_with_missing_arguments_leave_the_existing_file_intact():
    path = "notes.md"
    run(CODER, "write_file", {"path": path, "content": "original"})
    assert "'content'" in run(CODER, "write_file", {"path": path})
    assert "'content'" in run(CODER, "append_file", {"path": path, "content": None})
    assert "'new'" in run(CODER, "edit_file", {"path": path, "old": "original"})
    assert run(CODER, "read_file", {"path": path}) == "original"


def test_edit_file_error_branches():
    assert run(CODER, "edit_file", {"path": "none.md", "old": "a", "new": "b"}) == "No such file: none.md"
    run(CODER, "write_file", {"path": "a.md", "content": "alpha"})
    assert (
        run(CODER, "edit_file", {"path": "a.md", "old": "zzz", "new": "b"})
        == "Text not found in the file"
    )
    assert run(CODER, "edit_file", {"path": "a.md", "old": "", "new": "b"}) == (
        "Missing required argument 'old': provide the exact existing text to replace"
    )


def test_blocked_document_formats():
    for path in ("report.docx", "slides.pdf"):
        assert "not allowed" in run(CODER, "write_file", {"path": path, "content": "x"})
        assert "not allowed" in run(CODER, "append_file", {"path": path, "content": "x"})
    assert run(CODER, "list_files", {}) == "Workspace is empty"


def test_run_python_inline_and_path():
    assert run(CODER, "run_python", {"code": "print(1 + 1)"}) == "2"
    run(CODER, "write_file", {"path": "hello.py", "content": "print('Hello')"})
    assert run(CODER, "run_python", {"path": "hello.py"}) == "Hello"


def test_run_python_structured_success_and_failure():
    success = run_execution(CODER, "run_python", {"code": "print('ok')"})
    assert (success.ok, success.exit_code, success.output, success.status) == (True, 0, "ok", "passed")
    failure = run_execution(CODER, "run_python", {"code": "raise ValueError('bad')"})
    assert failure.ok is False
    assert failure.exit_code == 1
    assert failure.status == "failed"
    assert "ValueError: bad" in failure.output


def test_run_python_empty_code():
    result = run_execution(CODER, "run_python", {"code": "  "})
    assert (result.ok, result.exit_code, result.output, result.status) == (
        False, None, "No code to run", "failed",
    )


def test_run_python_timeout():
    result = run_execution(CODER, "run_python", {"code": "import time; time.sleep(15)"})
    assert (result.ok, result.exit_code, result.output, result.status) == (
        False, None, "Stopped after 10 seconds", "timeout",
    )


def test_run_tests_passing():
    run(CODER, "write_file", {"path": "calc.py", "content": "def add(a, b):\n    return a + b\n"})
    run(
        CODER,
        "write_file",
        {"path": "test_calc.py", "content": "from calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"},
    )
    assert "1 passed" in run(CODER, "run_tests", {})


def test_run_tests_without_test_files():
    result = run_execution(CODER, "run_tests", {})
    assert "no tests ran" in result.output.lower()
    assert (result.ok, result.exit_code, result.status) == (False, 5, "no_tests")


def test_run_tests_failure_has_exit_code():
    run(CODER, "write_file", {"path": "test_failure.py", "content": "def test_failure():\n    assert False\n"})
    result = run_execution(CODER, "run_tests", {})
    assert result.ok is False
    assert result.exit_code == 1
    assert result.status == "failed"
    assert "1 failed" in result.output


def test_run_tests_collection_error_includes_source_diagnostic():
    run(CODER, "write_file", {"path": "test_broken.py", "content": "def test_broken(:\n    pass\n"})
    result = run_execution(CODER, "run_tests", {"path": "test_broken.py"})
    assert result.ok is False
    assert "test_broken.py" in result.output
    assert "SyntaxError" in result.output


def test_gated_tools_need_permission():
    run(CODER, "write_file", {"path": "draft.md", "content": "x"})
    assert run(CODER, "delete_file", {"path": "draft.md"}) == "Needs permission"
    assert run(CODER, "git_push", {}) == "Needs permission"
    assert run(CODER, "delete_file", {"path": "draft.md"}, approved=True) == "Deleted draft.md"


def test_sandbox_escape_returns_error_text():
    result = run(CODER, "write_file", {"path": "../reviewer/workspace/x.md", "content": "hi"})
    assert result == "That path is outside the workspace"


def test_search_and_fetch_validate_arguments():
    assert run(CODER, "search", {"query": "  "}) == "Missing a search query"
    assert run(CODER, "fetch_url", {"url": "  "}) == "Missing a URL"
    assert (
        run(CODER, "fetch_url", {"url": "ftp://example.com"})
        == "URL must start with http:// or https://"
    )


def test_tool_usage_covers_every_profile_tool():
    configured = {name for agent_id in FOLDERS for name in load_profile(agent_id).tools}
    assert configured == set(TOOL_USAGE)
    usage = tool_usage(("edit_file",))
    assert '- edit_file: {"path":' in usage
    assert '"old":"必须精确匹配的原文，必填且不能为空"' in usage
    assert "- search:" not in usage


def test_unknown_tool():
    assert run(CODER, "nope", {}) == "Unknown tool: nope"


def test_delete_missing_file_and_directory():
    assert run(CODER, "delete_file", {"path": "none.md"}, approved=True) == "No such file: none.md"
    (workspace(CODER) / "subdir").mkdir()
    assert (
        run(CODER, "delete_file", {"path": "subdir"}, approved=True)
        == "Cannot delete a directory: subdir"
    )


def test_list_files_caps_at_200():
    for index in range(205):
        run(CODER, "write_file", {"path": f"f{index:03d}.txt", "content": "x"})
    lines = run(CODER, "list_files", {}).splitlines()
    assert len(lines) == 201
    assert lines[-1] == "…and 5 more"


def test_git_commit_and_friendly_push_error():
    run(CODER, "write_file", {"path": "a.md", "content": "x"})
    assert "1 file changed" in run(CODER, "git_commit", {"message": "init"})
    result = run(CODER, "git_push", {}, approved=True)
    assert result == "Push failed: no remote is configured for this workspace"
