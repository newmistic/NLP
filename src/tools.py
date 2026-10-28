"""搜索、文件、运行 Python 和 Git。路径出了工作目录就拒绝。"""

from __future__ import annotations

import html
import json
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from src.sandbox import SandboxError, resolve, workspace

GATED = {"delete_file", "git_push"}

# 课程约束 2.4：文档产出只用纯文本格式，不解析也不生成专有格式。
BLOCKED_EXTENSIONS = {".pdf", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx"}


def run(agent_id: str, name: str, args: dict[str, Any], approved: bool = False) -> str:
    if name in GATED and not approved:
        return "Needs permission"
    try:
        if name == "search":
            return _search(str(args.get("query", "")))
        if name == "fetch_url":
            return _fetch(str(args.get("url", "")))
        if name == "read_file":
            return _read(agent_id, str(args.get("path", "")))
        if name == "write_file":
            return _write(agent_id, str(args.get("path", "")), str(args.get("content", "")))
        if name == "append_file":
            return _append(agent_id, str(args.get("path", "")), str(args.get("content", "")))
        if name == "edit_file":
            return _edit(
                agent_id,
                str(args.get("path", "")),
                str(args.get("old", "")),
                str(args.get("new", "")),
            )
        if name == "list_files":
            return _list(agent_id)
        if name == "delete_file":
            return _delete(agent_id, str(args.get("path", "")))
        if name == "run_python":
            return _python(agent_id, args)
        if name == "run_tests":
            return _tests(agent_id, str(args.get("path", "")))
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


def _fetch(url: str) -> str:
    if not url.strip():
        return "Missing a URL"
    if not url.startswith(("http://", "https://")):
        return "URL must start with http:// or https://"
    request = urllib.request.Request(url, headers={"User-Agent": "nlp-final-demo"})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            raw = response.read(200_000).decode("utf-8", errors="replace")
    except Exception as exc:
        return f"Fetch failed: {exc}"
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:4000] or "Page had no readable text"


def _format_error(path: str) -> str | None:
    ext = Path(path).suffix.lower()
    if ext in BLOCKED_EXTENSIONS:
        return f"Format {ext} is not allowed; use plain-text formats (.md or .txt)"
    return None


def _read(agent_id: str, path: str) -> str:
    target = resolve(agent_id, path)
    if not target.exists() or not target.is_file():
        return f"No such file: {path}"
    return target.read_text(encoding="utf-8", errors="replace")[:4000]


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
        return "Missing text to replace"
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


def _tests(agent_id: str, path: str) -> str:
    root = workspace(agent_id)
    command = [sys.executable, "-m", "pytest", "-q"]
    if path.strip():
        command.append(str(resolve(agent_id, path)))
    try:
        result = subprocess.run(
            command,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except FileNotFoundError:
        return "pytest is not installed"
    except subprocess.TimeoutExpired:
        return "Tests stopped after 60 seconds"
    output = (result.stdout + result.stderr).strip()
    return (output or "Tests finished with no output")[:2000]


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
    if result.returncode == 0:
        return text[:2000] or "Push finished"
    lowered = text.lower()
    if "no configured push destination" in lowered or "not a git repository" in lowered:
        return "Push failed: no remote is configured for this workspace"
    if "no upstream branch" in lowered:
        return "Push failed: the current branch has no upstream; set one with git push -u <remote> <branch>"
    return f"Push failed: {text[:2000]}" if text else "Push failed"
