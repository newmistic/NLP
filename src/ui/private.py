"""聊天记录。气泡按飞书的左右分布。"""

from __future__ import annotations

import html
import json

from src.models import Message

SYSTEM_KINDS = {
    "task": "Plan",
    "delegation": "Assigned",
    "status": "Status",
    "tool_result": "Tool",
}

AGENT_COLOR = {
    "agent:planner": "#3d6b58",
    "agent:researcher": "#3d5a80",
    "agent:coder": "#9a5b32",
    "agent:reviewer": "#6d5a78",
    "agent:lead": "#1f6f5b",
    "agent:dev": "#2f6f8f",
    "agent:qa": "#8a6232",
    "agent:release": "#6d5a78",
    "agent:chief_editor": "#1f4e79",
    "agent:reporter": "#3d5a80",
    "agent:fact_checker": "#9a5b32",
    "agent:editor": "#5c6b7a",
    "agent:fund_manager": "#6b3f55",
    "agent:research": "#3d6b58",
    "agent:risk": "#8a6232",
    "agent:marketing": "#3d5a80",
}

def _face(agent_id: str) -> str:
    """Same DiceBear face as the sidebar. The seed is the agent id."""
    seed = html.escape(agent_id.split(":", 1)[-1], quote=True)
    src = f"https://api.dicebear.com/10.x/gaze/svg?seed={seed}&tags=animation"
    return (
        f'<span class="msg-face"><object type="image/svg+xml" data="{src}" width="28" height="28" '
        f'tabindex="-1" aria-hidden="true">'
        f'<img src="{src}" alt="" width="28" height="28" draggable="false">'
        f"</object></span>"
    )


def _clock(value: str) -> str:
    if "T" not in value:
        return ""
    return value.split("T", 1)[1][:5]


def _think(message: Message) -> str:
    if message.sender.kind != "agent" or message.elapsed_ms is None:
        return ""
    if message.elapsed_ms < 50:
        return ""
    seconds = message.elapsed_ms / 1000
    label = f"{seconds:.1f}s" if seconds < 10 else f"{round(seconds):.0f}s"
    return f'<span class="think" title="Thinking time">{html.escape(label)}</span>'


def _hint(message: Message) -> str:
    if message.kind == "permission" and "Deliver" in message.content:
        return "Reply in the box below. yes delivers it. no stops here."
    if message.kind == "permission":
        return "Reply in the box below. yes allows it. no refuses it."
    if message.kind == "question" and "Deliver this result?" in message.content:
        return (
            "Reply in the box below. "
            "yes accepts this delivery. no stops here. "
            "Or say what should happen next."
        )
    if message.kind == "question":
        return "Reply in the box below."
    return ""


def _brace_end(text: str, start: int) -> int:
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
    return -1


def _looks_like_action(text: str) -> bool:
    head = text.lstrip()[:160].replace(" ", "")
    if not head.startswith('{"type":'):
        return False
    return any(name in head for name in (
        '"tool"', '"write_file"', '"read_file"', '"list_files"', '"edit_file"',
        '"append_file"', '"delete_file"', '"run_python"', '"run_tests"',
        '"search"', '"fetch_url"', '"git_commit"', '"git_push"',
        '"pause"', '"context"', '"plan"', '"review"',
    ))


def _visible_chat(content: str) -> str:
    """Tool calls belong in the tool line, not in the speech bubble."""
    if _looks_like_action(content):
        return ""
    kept: list[str] = []
    index = 0
    while index < len(content):
        start = content.find("{", index)
        if start < 0:
            kept.append(content[index:])
            break
        kept.append(content[index:start])
        end = _brace_end(content, start)
        if end < 0:
            kept.append(content[start:])
            break
        chunk = content[start : end + 1]
        try:
            data = json.loads(chunk)
        except json.JSONDecodeError:
            kept.append("{")
            index = start + 1
            continue
        kind = str(data.get("type") or "") if isinstance(data, dict) else ""
        tool_call = (
            isinstance(data, dict)
            and isinstance(data.get("args"), dict)
            and kind not in {"reply", "tool", "pause", "context", "plan", "review"}
        )
        if kind not in {"tool", "pause", "context", "plan", "review"} and not tool_call:
            kept.append(chunk)
        index = end + 1
    return "\n".join(line for line in "".join(kept).splitlines() if line.strip()).strip()


def _system_row(message: Message) -> str:
    label = SYSTEM_KINDS[message.kind]
    content = html.escape(message.content)
    message_id = html.escape(message.id)
    when = html.escape(_clock(message.created_at))
    who = ""
    if message.kind == "tool_result" and message.sender.name and message.sender.name != "status":
        who = f'<span class="system-who">{html.escape(message.sender.name)}</span>'
    return (
        f'<div class="msg system" data-mid="{message_id}" data-stream="0">'
        f'<div class="system-line"><b>{label}</b>{who}'
        f'<span class="src">{content}</span>'
        f'<span class="time">{when}</span></div></div>'
    )


def _status_fold(rows: list[tuple[str, str]]) -> str:
    count = len(rows)
    title = "1 status update" if count == 1 else f"{count} status updates"
    fold_id = html.escape(rows[0][0], quote=True)
    body = "".join(row for _, row in rows)
    return (
        f'<details class="sys-fold" data-fold="{fold_id}"><summary>{title}</summary>'
        f'<div class="sys-list">{body}</div></details>'
    )


def messages_html(messages: list[Message]) -> str:
    if not messages:
        return '<div class="empty">No messages yet</div>'
    rows: list[str] = []
    folded: list[tuple[str, str]] = []

    def flush() -> None:
        if folded:
            rows.append(_status_fold(folded))
            folded.clear()

    for message in messages:
        if message.sender.kind != "human" and message.kind in SYSTEM_KINDS:
            folded.append((message.id, _system_row(message)))
            continue
        flush()
        content = html.escape(message.content)
        message_id = html.escape(message.id)
        hint = _hint(message)
        hint_html = f'<div class="hint">{html.escape(hint)}</div>' if hint else ""
        when = html.escape(_clock(message.created_at))
        stream = "0" if message.sender.kind == "human" else "1"
        if message.sender.kind == "human":
            name = html.escape(message.sender.name)
            rows.append(
                f'<div class="msg mine" data-mid="{message_id}" data-stream="{stream}">'
                '<div class="msg-meta">'
                f'<span class="time">{when}</span>'
                f'<span class="who">{name}</span>'
                f'{_face("me")}'
                "</div>"
                f'<div class="bubble">'
                f'<span class="typed"></span><span class="src">{content}</span>'
                f"{hint_html}</div>"
                "</div>"
            )
            continue
        spoken = _visible_chat(message.content)
        if not spoken:
            continue
        content = html.escape(spoken)
        color = AGENT_COLOR.get(message.sender.id, "#3d5a80")
        name = html.escape(message.sender.name)
        rows.append(
            f'<div class="msg" data-mid="{message_id}" data-stream="{stream}">'
            '<div class="msg-meta">'
            f'{_face(message.sender.id)}'
            f'<span class="who" style="color:{color}">{name}</span>'
            f'<span class="time">{when}</span>'
            f"{_think(message)}"
            "</div>"
            f'<div class="bubble">'
            f'<span class="typed"></span><span class="src">{content}</span>'
            f"{hint_html}</div>"
            "</div>"
        )
    flush()
    return "".join(rows)
