from pathlib import Path

import pytest

from src.sandbox import set_agent_root, workspace
from src.tools import run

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


def test_edit_file_error_branches():
    assert run(CODER, "edit_file", {"path": "none.md", "old": "a", "new": "b"}) == "No such file: none.md"
    run(CODER, "write_file", {"path": "a.md", "content": "alpha"})
    assert (
        run(CODER, "edit_file", {"path": "a.md", "old": "zzz", "new": "b"})
        == "Text not found in the file"
    )
    assert run(CODER, "edit_file", {"path": "a.md", "old": "", "new": "b"}) == "Missing text to replace"


def test_blocked_document_formats():
    for path in ("report.docx", "slides.pdf"):
        assert "not allowed" in run(CODER, "write_file", {"path": path, "content": "x"})
        assert "not allowed" in run(CODER, "append_file", {"path": path, "content": "x"})
    assert run(CODER, "list_files", {}) == "Workspace is empty"


def test_run_python_inline_and_path():
    assert run(CODER, "run_python", {"code": "print(1 + 1)"}) == "2"
    run(CODER, "write_file", {"path": "hello.py", "content": "print('Hello')"})
    assert run(CODER, "run_python", {"path": "hello.py"}) == "Hello"


def test_run_python_empty_code():
    assert run(CODER, "run_python", {"code": "  "}) == "No code to run"


def test_run_python_timeout():
    result = run(CODER, "run_python", {"code": "import time; time.sleep(15)"})
    assert result == "Stopped after 10 seconds"


def test_run_tests_passing():
    run(CODER, "write_file", {"path": "calc.py", "content": "def add(a, b):\n    return a + b\n"})
    run(
        CODER,
        "write_file",
        {"path": "test_calc.py", "content": "from calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"},
    )
    assert "1 passed" in run(CODER, "run_tests", {})


def test_run_tests_without_test_files():
    assert "no tests ran" in run(CODER, "run_tests", {}).lower()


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
