"""搜索、文件、运行 Python 和 Git。路径出了工作目录就拒绝。"""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.parse
import urllib.request
from typing import Any

from src.sandbox import SandboxError, resolve, workspace

GATED = {"delete_file", "git_push"}


def run(agent_id: str, name: str, args: dict[str, Any], approved: bool = False) -> str:
    if name in GATED and not approved:
        return "Needs permission"
    try:
        if name == "search":
            return _search(str(args.get("query", "")))
        if name == "read_file":
            return _read(agent_id, str(args.get("path", "")))
        if name == "write_file":
            return _write(agent_id, str(args.get("path", "")), str(args.get("content", "")))
        if name == "list_files":
            return _list(agent_id)
        if name == "delete_file":
            return _delete(agent_id, str(args.get("path", "")))
        if name == "run_python":
            return _python(agent_id, args)
        if name == "git_commit":
            return _git_commit(agent_id, str(args.get("message", "update")))
        if name == "git_push":
            return _git_push(agent_id)
    except SandboxError as exc:
        return str(exc)
    except subprocess.TimeoutExpired:
        return "Stopped after 10 seconds"
    return f"Unknown tool: {name}"


def _search(query: str) -> str:
    if not query.strip():
        return "Missing a search query"
    url = "https://api.duckduckgo.com/?" + urllib.parse.urlencode(
        {"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"}
    )
    request = urllib.request.Request(url, headers={"User-Agent": "nlp-final-demo"})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            data = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        return f"Search failed: {exc}"
    lines: list[str] = []
    if data.get("AbstractText"):
        lines.append(str(data["AbstractText"]))
    for topic in data.get("RelatedTopics", [])[:5]:
        if isinstance(topic, dict) and topic.get("Text"):
            lines.append(str(topic["Text"]))
    return "\n".join(lines) or "No summary found"


def _read(agent_id: str, path: str) -> str:
    target = resolve(agent_id, path)
    if not target.exists() or not target.is_file():
        return f"No such file: {path}"
    return target.read_text(encoding="utf-8", errors="replace")[:4000]


def _write(agent_id: str, path: str, content: str) -> str:
    target = resolve(agent_id, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {path}"


def _list(agent_id: str) -> str:
    root = workspace(agent_id)
    files = [
        item.relative_to(root).as_posix()
        for item in root.rglob("*")
        if item.is_file() and ".git" not in item.parts
    ]
    return "\n".join(files) or "Workspace is empty"


def _delete(agent_id: str, path: str) -> str:
    target = resolve(agent_id, path)
    if target.exists():
        target.unlink()
    return f"Deleted {path}"


def _python(agent_id: str, args: dict[str, Any]) -> str:
    root = workspace(agent_id)
    if args.get("path"):
        script = resolve(agent_id, str(args["path"]))
        command = [sys.executable, str(script)]
    else:
        code = str(args.get("code", ""))
        if not code.strip():
            return "No code to run"
        command = [sys.executable, "-c", code]
    result = subprocess.run(
        command,
        cwd=root,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    output = (result.stdout + result.stderr).strip()
    return (output or "Finished with no output")[:2000]


def _git(agent_id: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=workspace(agent_id),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


def _git_commit(agent_id: str, message: str) -> str:
    try:
        _git(agent_id, "init")
        _git(agent_id, "add", "-A")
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
    return text[:2000] or "Push finished"
