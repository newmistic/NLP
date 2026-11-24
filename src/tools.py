"""搜索、文件、运行 Python 和 Git。路径出了工作目录就拒绝。"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.sandbox import SandboxError, resolve, workspace
from src import web_sources

GATED = {"delete_file", "git_push"}
READ_FILE_LIMIT = 4000

# 课程约束 2.4：文档产出只用纯文本格式，不解析也不生成专有格式。
BLOCKED_EXTENSIONS = {".pdf", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx"}
_TEXT_ARGUMENTS = {
    "write_file": ("path", "content"),
    "append_file": ("path", "content"),
    "edit_file": ("path", "old", "new"),
}

TOOL_USAGE = {
    "search": '{"query":"搜索关键词"}',
    "fetch_url": '{"url":"http(s) 地址","offset":0,"limit":6000}，offset 为可选正文字符偏移，limit 可选，256–6000 字符；长正文按返回的下一页偏移量继续读取',
    "read_file": '{"path":"工作区相对路径","offset":0,"limit":4000}，offset 为可选字符偏移，limit 为可选字符数',
    "write_file": '{"path":"工作区相对路径","content":"完整文件内容"}',
    "append_file": '{"path":"工作区相对路径","content":"追加内容"}',
    "edit_file": '{"path":"工作区相对路径","old":"必须精确匹配的原文，必填且不能为空","new":"替换后的文本"}',
    "list_files": "{}",
    "delete_file": '{"path":"工作区相对路径"}',
    "run_python": '{"code":"要执行的 Python 代码"} 或 {"path":"要执行的 Python 文件"}。需启动子 Python 进程时，使用 sys.executable。',
    "run_tests": '{"path":"工作区内的测试文件或目录","cwd":"可选，项目在工作区内的目录"}',
    "git_commit": '{"message":"提交说明"}',
    "git_push": "{}",
}


def tool_usage(names: tuple[str, ...]) -> str:
    return "\n".join(f"- {name}: {TOOL_USAGE[name]}" for name in names if name in TOOL_USAGE)


@dataclass(frozen=True)
class ExecutionResult:
    ok: bool
    exit_code: int | None
    output: str
    status: str


def run(agent_id: str, name: str, args: dict[str, Any], approved: bool = False) -> str:
    if name in GATED and not approved:
        return "Needs permission"
    if name in _TEXT_ARGUMENTS:
        for argument in _TEXT_ARGUMENTS[name]:
            if not isinstance(args.get(argument), str):
                return f"{name} requires a string '{argument}' argument"
        if not args["path"].strip():
            return f"{name} requires a non-empty 'path' argument"
    try:
        if name == "search":
            return _search(str(args.get("query", "")))
        if name == "fetch_url":
            if 'offset' in args or 'limit' in args:
                return web_sources.fetch(str(args.get('url', '')), offset=args.get('offset', 0),
                                         limit=args.get('limit', web_sources.ARTICLE_TEXT_LIMIT))
            return _fetch(str(args.get("url", "")))
        if name == "read_file":
            return _read(agent_id, str(args.get("path", "")), args.get("offset", 0),
                         args.get("limit", READ_FILE_LIMIT))
        if name == "write_file":
            return _write(agent_id, args["path"], args["content"])
        if name == "append_file":
            return _append(agent_id, args["path"], args["content"])
        if name == "edit_file":
            return _edit(agent_id, args["path"], args["old"], args["new"])
        if name == "list_files":
            return _list(agent_id)
        if name == "delete_file":
            return _delete(agent_id, str(args.get("path", "")))
        if name in {"run_python", "run_tests"}:
            return run_execution(agent_id, name, args).output
        if name == "git_commit":
            return _git_commit(agent_id, str(args.get("message", "update")))
        if name == "git_push":
            return _git_push(agent_id)
    except SandboxError as exc:
        return str(exc)
    except subprocess.TimeoutExpired:
        return "Stopped after 10 seconds"
    return f"Unknown tool: {name}"


def run_execution(agent_id: str, name: str, args: dict[str, Any]) -> ExecutionResult:
    try:
        if name == "run_python":
            return _python(agent_id, args)
        if name == "run_tests":
            return _tests(agent_id, str(args.get("path", "")), paths=args.get("paths"), cwd=args.get("cwd"))
    except SandboxError as exc:
        return ExecutionResult(False, None, str(exc), "failed")
    except subprocess.TimeoutExpired:
        return ExecutionResult(False, None, "Stopped after 10 seconds", "timeout")
    raise ValueError(f"Not an execution tool: {name}")


def _search(query: str) -> str:
    return web_sources.search(query)


def _fetch(url: str) -> str:
    return web_sources.fetch(url)


def _format_error(path: str) -> str | None:
    ext = Path(path).suffix.lower()
    if ext in BLOCKED_EXTENSIONS:
        return f"Format {ext} is not allowed; use plain-text formats (.md or .txt)"
    return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _read(agent_id: str, path: str, offset: int, limit: int) -> str:
    target = resolve(agent_id, path)
    if not target.exists() or not target.is_file():
        root = workspace(agent_id)
        candidates = []
        for item in root.rglob(target.name):
            if item.is_file() and not item.is_symlink() and '.git' not in item.parts:
                relative = item.relative_to(root).as_posix()
                try:
                    resolve(agent_id, relative)
                except SandboxError:
                    continue
                candidates.append(relative)
                if len(candidates) == 5:
                    break
        hint = ('\nExisting paths with that filename (copy exactly; choose the current handoff):\n'
                + '\n'.join(candidates)) if candidates else '\nUse list_files to find the exact available path.'
        return f"No such file: {path}" + hint
    offset_n = 0 if offset is None else _as_int(offset)
    if offset_n is None or offset_n < 0:
        return "read_file offset must be a non-negative integer"
    if limit is None:
        limit_n = READ_FILE_LIMIT
    else:
        limit_n = _as_int(limit)
        if limit_n is None or limit_n < 1:
            return f"read_file limit must be an integer from 1 to {READ_FILE_LIMIT}"
        limit_n = min(limit_n, READ_FILE_LIMIT)
    offset, limit = offset_n, limit_n
    with target.open(encoding="utf-8", errors="replace") as handle:
        remaining = offset
        while remaining:
            chunk = handle.read(min(remaining, READ_FILE_LIMIT))
            if not chunk:
                return f"read_file offset {offset} is past the end of {path}"
            remaining -= len(chunk)
        text = handle.read(limit + 1)
    if len(text) > limit:
        return f"[Partial file. Continue with read_file offset={offset + limit}.]\n{text[:limit]}"
    return text


def _write(agent_id: str, path: str, content: str) -> str:
    blocked = _format_error(path)
    if blocked:
        return blocked
    target = resolve(agent_id, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {path}"


def _append(agent_id: str, path: str, content: str) -> str:
    blocked = _format_error(path)
    if blocked:
        return blocked
    target = resolve(agent_id, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(content)
    return f"Appended to {path}"


def _edit(agent_id: str, path: str, old: str, new: str) -> str:
    if not old:
        return "Missing required argument 'old': provide the exact existing text to replace"
    target = resolve(agent_id, path)
    if not target.exists() or not target.is_file():
        return f"No such file: {path}"
    text = target.read_text(encoding="utf-8", errors="replace")
    if old not in text:
        return "Text not found in the file"
    target.write_text(text.replace(old, new, 1), encoding="utf-8")
    return f"Updated {path}"


def _list(agent_id: str) -> str:
    root = workspace(agent_id)
    files = [
        item.relative_to(root).as_posix()
        for item in root.rglob("*")
        if item.is_file() and ".git" not in item.parts
    ]
    if len(files) > 200:
        files = files[:200] + [f"…and {len(files) - 200} more"]
    return "\n".join(files) or "Workspace is empty"


def _delete(agent_id: str, path: str) -> str:
    target = resolve(agent_id, path)
    if not target.exists():
        return f"No such file: {path}"
    if target.is_dir():
        return f"Cannot delete a directory: {path}"
    target.unlink()
    return f"Deleted {path}"


def _python(agent_id: str, args: dict[str, Any]) -> ExecutionResult:
    root = workspace(agent_id)
    if args.get("path"):
        script = resolve(agent_id, str(args["path"]))
        command = [sys.executable, str(script)]
    else:
        code = str(args.get("code", ""))
        if not code.strip():
            return ExecutionResult(False, None, "No code to run", "failed")
        command = [sys.executable, "-c", code]
    result = subprocess.run(
        command,
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
        timeout=10,
        check=False,
    )
    output = (result.stdout + result.stderr).strip()
    output = (output or "Finished with no output")[:2000]
    return ExecutionResult(result.returncode == 0, result.returncode, output,
                           "passed" if result.returncode == 0 else "failed")


def _tests(agent_id: str, path: str, *, paths: Any = None, cwd: Any = None) -> ExecutionResult:
    if paths is not None and (path.strip() or not isinstance(paths, list) or not paths
                              or any(not isinstance(item, str) or not item.strip() for item in paths)):
        return ExecutionResult(False, None, "run_tests requires either a path or a list of paths", "failed")
    if cwd is not None and (not isinstance(cwd, str) or not cwd.strip()):
        return ExecutionResult(False, None, "run_tests requires a workspace directory for cwd", "failed")
    root = workspace(agent_id) if cwd is None else resolve(agent_id, cwd)
    if not root.is_dir():
        return ExecutionResult(False, None, "run_tests cwd is not a directory", "failed")
    command = [sys.executable, "-m", "pytest", "-q", "--tb=short"]
    targets = paths if paths is not None else [path] if path.strip() else []
    command.extend(str(resolve(agent_id, target)) for target in targets)
    try:
        result = subprocess.run(
            command,
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
            timeout=60,
            check=False,
        )
    except FileNotFoundError:
        return ExecutionResult(False, None, "pytest is not installed", "failed")
    except subprocess.TimeoutExpired:
        return ExecutionResult(False, None, "Tests stopped after 60 seconds", "timeout")
    output = (result.stdout + result.stderr).strip() or "Tests finished with no output"
    if len(output) > 2000:
        output = f"{output[:450]}\n[Earlier test output shortened]\n{output[-1500:]}"
    if result.returncode == 5:
        return ExecutionResult(False, 5, output, "no_tests")
    return ExecutionResult(result.returncode == 0, result.returncode, output,
                           "passed" if result.returncode == 0 else "failed")


def _git(agent_id: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=workspace(agent_id),
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        timeout=20,
        check=False,
    )


def _git_commit(agent_id: str, message: str) -> str:
    try:
        initialized = _git(agent_id, "init")
        if initialized.returncode:
            return 'Git init failed: ' + (initialized.stdout + initialized.stderr).strip()[:1800]
        staged = _git(agent_id, "add", "-A")
        if staged.returncode:
            return 'Git add failed: ' + (staged.stdout + staged.stderr).strip()[:1800]
        result = _git(
            agent_id,
            "-c",
            "user.email=demo@local",
            "-c",
            "user.name=Coder",
            "commit",
            "-m",
            message or "update",
        )
    except FileNotFoundError:
        return "git was not found"
    text = (result.stdout + result.stderr).strip()
    return text[:2000] or "Commit finished"


def _git_push(agent_id: str) -> str:
    try:
        result = _git(agent_id, "push")
    except FileNotFoundError:
        return "git was not found"
    text = (result.stdout + result.stderr).strip()
    if result.returncode == 0:
        return text[:2000] or "Push finished"
    lowered = text.lower()
    if "no configured push destination" in lowered or "not a git repository" in lowered:
        return "Push failed: no remote is configured for this workspace"
    if "no upstream branch" in lowered:
        return "Push failed: the current branch has no upstream; set one with git push -u <remote> <branch>"
    return f"Push failed: {text[:2000]}" if text else "Push failed"
