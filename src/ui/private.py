"""聊天记录。气泡按飞书的左右分布。"""

from __future__ import annotations

import html

from src.models import Message

KIND_LABELS = {
    "task": "Task",
    "delegation": "Delegation",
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

AGENT_MARK = {
    "agent:planner": "P",
    "agent:researcher": "R",
    "agent:coder": "C",
    "agent:reviewer": "V",
    "agent:lead": "L",
    "agent:dev": "D",
    "agent:qa": "Q",
    "agent:release": "R",
    "agent:chief_editor": "C",
    "agent:reporter": "J",
    "agent:fact_checker": "F",
    "agent:editor": "E",
    "agent:fund_manager": "M",
    "agent:research": "A",
    "agent:risk": "K",
    "agent:marketing": "P",
}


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
    if message.kind == "question":
        return "Reply in the box below."
    return ""


def messages_html(messages: list[Message]) -> str:
    if not messages:
        return '<div class="empty">No messages yet</div>'
    rows: list[str] = []
    for message in messages:
        content = html.escape(message.content)
        message_id = html.escape(message.id)
        tag = KIND_LABELS.get(message.kind, "")
        tag_html = f'<div class="tag">{tag}</div>' if tag else ""
        hint = _hint(message)
        hint_html = f'<div class="hint">{html.escape(hint)}</div>' if hint else ""
        when = html.escape(_clock(message.created_at))
        stream = "0" if message.sender.kind == "human" else "1"
        if message.sender.kind == "human":
            rows.append(
                f'<div class="msg mine" data-mid="{message_id}" data-stream="{stream}">'
                f'<div class="time">{when}</div>'
                f'<div class="bubble">{tag_html}'
                f'<span class="typed"></span><span class="src">{content}</span>'
                f"{hint_html}</div>"
                "</div>"
            )
            continue
        color = AGENT_COLOR.get(message.sender.id, "#3d5a80")
        mark = AGENT_MARK.get(message.sender.id, "A")
        name = html.escape(message.sender.name)
        rows.append(
            f'<div class="msg" data-mid="{message_id}" data-stream="{stream}">'
            '<div class="msg-meta">'
            f'<span class="dot" style="background:{color}">{mark}</span>'
            f'<span class="who" style="color:{color}">{name}</span>'
            f'<span class="time">{when}</span>'
            f"{_think(message)}"
            "</div>"
            f'<div class="bubble">{tag_html}'
            f'<span class="typed"></span><span class="src">{content}</span>'
            f"{hint_html}</div>"
            "</div>"
        )
    return "".join(rows)
