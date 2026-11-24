"""按场景列出单聊和群聊。一个群只包含该场景的智能体。"""

from __future__ import annotations

import base64
import html
import inspect
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.models import InvalidRoom, Member, NotMember, RoomNotFound, RoomPaused
from src.orchestrator import can_retry_failed, reopen_failed, request_stop, running, set_live, start_job
from src.session.api import (
    FUND,
    NEWSROOM,
    PROJECT,
    SOFTWARE,
    ensure_default_rooms,
    get_room,
    list_messages,
    list_tasks,
    post_message,
    resume_room,
)
from src.session.history import list_history, open_history, start_new_chat
from src.ui.group import tasks_html
from src.ui.private import messages_html

HERE = Path(__file__).resolve().parent
LOGO = HERE / "assets" / "logo.png"
HUMAN = Member(id="human:yan", kind="human", name="Me")
_seen_running: set[str] = set()
if not os.environ.get("PYTEST_CURRENT_TEST"):
    set_live(True)

NAV = (
    (
        "Software",
        (
            ("room_private_lead", "Technical Lead", "agent:lead", "#1f6f5b", "L"),
            ("room_private_dev", "Software Developer", "agent:dev", "#2f6f8f", "D"),
            ("room_private_qa", "Test Engineer", "agent:qa", "#8a6232", "Q"),
            ("room_private_release", "Release Manager", "agent:release", "#6d5a78", "R"),
            ("room_group_software", "Software team", None, "#1f6f5b", "S"),
        ),
    ),
    (
        "Newsroom",
        (
            ("room_private_chief_editor", "Editor-in-Chief", "agent:chief_editor", "#1f4e79", "C"),
            ("room_private_reporter", "Reporter", "agent:reporter", "#3d5a80", "J"),
            ("room_private_fact_checker", "Fact-Checker", "agent:fact_checker", "#9a5b32", "F"),
            ("room_private_editor", "Editor", "agent:editor", "#5c6b7a", "E"),
            ("room_group_newsroom", "Newsroom", None, "#1f4e79", "N"),
        ),
    ),
    (
        "Fund",
        (
            ("room_private_fund_manager", "Fund Manager", "agent:fund_manager", "#6b3f55", "M"),
            ("room_private_research", "Research Analyst", "agent:research", "#3d6b58", "A"),
            ("room_private_risk", "Risk Manager", "agent:risk", "#8a6232", "K"),
            ("room_private_marketing", "Marketing", "agent:marketing", "#3d5a80", "P"),
            ("room_group_fund", "Fund team", None, "#6b3f55", "U"),
        ),
    ),
    (
        "Project",
        (
            ("room_private_planner", "Planner", "agent:planner", "#3d6b58", "P"),
            ("room_private_researcher", "Researcher", "agent:researcher", "#3d5a80", "R"),
            ("room_private_coder", "Coder", "agent:coder", "#9a5b32", "C"),
            ("room_private_reviewer", "Reviewer", "agent:reviewer", "#6d5a78", "V"),
            ("room_group", "All agents", None, "#3d5a80", "G"),
        ),
    ),
)

HEAD_COLOR = {
    room_id: color
    for _section, items in NAV
    for room_id, _name, _agent, color, _mark in items
}


def _seed_for(room_id: str) -> str:
    for _section, items in NAV:
        for rid, _name, agent_id, _color, _mark in items:
            if rid == room_id:
                if agent_id:
                    return agent_id.split(":", 1)[1]
                return room_id.removeprefix("room_")
    return room_id


TEAMS = {
    "room_group_software": SOFTWARE,
    "room_group_newsroom": NEWSROOM,
    "room_group_fund": FUND,
    "room_group": PROJECT,
}


def _face(seed: str, size: int) -> str:
    """DiceBear Gaze, CC0. The same seed always draws the same face.

    tags=animation turns on the blink, the wandering eyes, and the hop.
    An img would freeze that CSS, so the SVG is embedded as an object.
    """
    safe = html.escape(seed, quote=True)
    src = f"https://api.dicebear.com/10.x/gaze/svg?seed={safe}&tags=animation"
    return (
        f'<object type="image/svg+xml" data="{src}" width="{size}" height="{size}" '
        f'tabindex="-1" aria-hidden="true">'
        f'<img src="{src}" alt="" width="{size}" height="{size}" draggable="false">'
        f"</object>"
    )


def _gaze(seed: str, klass: str, size: int) -> str:
    return f'<span class="{klass}">{_face(seed, size)}</span>'


def _mark(room_id: str, klass: str, size: int) -> str:
    members = TEAMS.get(room_id)
    if not members:
        return _gaze(_seed_for(room_id), klass, size)
    cell = max(size // 2, 1)
    faces = "".join(
        f'<span class="team-face">{_face(agent_id.split(":", 1)[1], cell)}</span>'
        for agent_id in members
    )
    return f'<span class="{klass} team">{faces}</span>'


BLURB = {
    "agent:planner": "Understand the request and split the task",
    "agent:researcher": "Look up sources and propose an approach",
    "agent:coder": "Implement the feature",
    "agent:reviewer": "Check the result and send it back if it fails",
    "agent:lead": "Shape the approach and coordinate delivery",
    "agent:dev": "Turn the requirements into working software",
    "agent:qa": "Check quality from the user's point of view",
    "agent:release": "Ship a runnable version and the release notes",
    "agent:chief_editor": "Choose the story and hold the overall quality",
    "agent:reporter": "Find leads and gather the facts",
    "agent:fact_checker": "Check claims, sources, and conflicting evidence",
    "agent:editor": "Make the article accurate and clear",
    "agent:fund_manager": "Set the portfolio direction and explain trade-offs",
    "agent:research": "Research markets, industries, and securities",
    "agent:risk": "Assess whether the proposal fits the client's risk",
    "agent:marketing": "Explain the proposal in words the client understands",
}


def _preview(room_id: str, fallback: str) -> str:
    messages = list_messages(room_id)
    if not messages:
        return fallback
    text = " ".join(messages[-1].content.split())
    for mark in ("*", "_", "`"):
        text = text.replace(mark, "")
    if len(text) > 18:
        return text[:18] + "…"
    return text or fallback


def _param(name: str) -> str:
    raw = st.query_params.get(name, "")
    if isinstance(raw, list):
        raw = raw[0] if raw else ""
    return str(raw or "")


def _selected_room() -> str:
    raw = _param("room")
    if raw in HEAD_COLOR:
        return raw
    return ""


def _when(value: str) -> str:
    if "T" not in value:
        return ""
    day, clock = value.split("T", 1)
    return f"{day[5:10]} {clock[:5]}"


def _type_chat(_room_id: str) -> None:
    st.html(
        f"""
        <script>
        (function () {{
          function step() {{
            const messages = Array.from(document.querySelectorAll(".chat-scroll .msg[data-mid]"));
            messages.forEach((message) => {{
              message.classList.remove("streaming", "wait");
              const typed = message.querySelector(".typed");
              if (typed) typed.textContent = "";
            }});
          }}
          if (window.__chatTyper) {{
            clearInterval(window.__chatTyper);
            window.__chatTyper = 0;
          }}
          step();
          function restoreFolds() {{
            document.querySelectorAll("details.sys-fold, details.task-fold").forEach((node) => {{
              const id = node.dataset.fold;
              if (!id) return;
              let saved = "";
              try {{ saved = sessionStorage.getItem("fold:" + id) || ""; }} catch (error) {{ saved = ""; }}
              if (saved === "1") node.open = true;
              if (node.dataset.bound) return;
              node.dataset.bound = "1";
              node.addEventListener("toggle", () => {{
                try {{ sessionStorage.setItem("fold:" + id, node.open ? "1" : "0"); }} catch (error) {{}}
                if (!node.open) return;
                const log = node.closest(".chat-scroll");
                const wrap = node.closest(".chat-wrap");
                const room = wrap && wrap.dataset.room ? wrap.dataset.room : "chat";
                if (!log) return;
                try {{
                  sessionStorage.setItem("chat-scroll:" + room, String(log.scrollTop));
                  sessionStorage.setItem("chat-bottom:" + room, "0");
                }} catch (error) {{}}
              }});
            }});
          }}
          function pinChat() {{
            restoreFolds();
            document.querySelectorAll(".chat-wrap .chat-scroll").forEach((log) => {{
              const wrap = log.closest(".chat-wrap");
              const room = wrap && wrap.dataset.room ? wrap.dataset.room : "chat";
              const count = String(log.querySelectorAll(".msg").length);
              if (!log.dataset.scrollBound) {{
                log.dataset.scrollBound = "1";
                log.addEventListener("scroll", () => {{
                  const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 48;
                  try {{
                    sessionStorage.setItem("chat-scroll:" + room, String(log.scrollTop));
                    if (!log.querySelector("details.sys-fold[open]")) {{
                      sessionStorage.setItem("chat-bottom:" + room, atBottom ? "1" : "0");
                    }}
                  }} catch (error) {{}}
                }});
              }}
              if (log.dataset.seen === count) return;
              log.dataset.seen = count;
              const reading = log.querySelector("details.sys-fold[open]");
              let stick = true;
              let saved = 0;
              try {{
                stick = sessionStorage.getItem("chat-bottom:" + room) !== "0";
                saved = Number(sessionStorage.getItem("chat-scroll:" + room) || "0");
              }} catch (error) {{
                stick = true;
              }}
              if (!reading && stick) {{
                log.scrollTop = log.scrollHeight;
                return;
              }}
              if (saved) log.scrollTop = saved;
            }});
          }}
          pinChat();
          requestAnimationFrame(pinChat);
          setTimeout(pinChat, 60);
          setTimeout(pinChat, 240);
          if (!window.__chatPin) {{
            window.__chatPin = new MutationObserver(pinChat);
            window.__chatPin.observe(document.body, {{childList: true, subtree: true}});
          }}
          function armPause() {{
            const live = document.querySelector('.chat-wrap[data-live="1"]');
            const send = document.querySelector('[data-testid="stChatInputSubmitButton"]');
            document.documentElement.dataset.agentLive = live ? "1" : "0";
            if (!send) return;
            if (!live) {{
              send.classList.remove("pause-submit");
              return;
            }}
            send.disabled = false;
            send.removeAttribute("disabled");
            send.setAttribute("aria-disabled", "false");
            send.setAttribute("aria-label", "Pause");
            send.classList.add("pause-submit");
          }}
          armPause();
          if (!window.__pauseArm) {{
            window.__pauseArm = setInterval(armPause, 200);
            document.addEventListener("click", (event) => {{
              const wrap = document.querySelector('.chat-wrap[data-live="1"]');
              const send = event.target && event.target.closest
                ? event.target.closest('[data-testid="stChatInputSubmitButton"]')
                : null;
              if (!wrap || !send) return;
              event.preventDefault();
              event.stopPropagation();
              if (window.__go) {{
                window.__go("room=" + encodeURIComponent(wrap.dataset.room || "") + "&halt=1");
              }}
            }}, true);
          }}
        }})();
        </script>
        """,
        unsafe_allow_javascript=True,
        width="content",
    )


def _install_nav() -> None:
    st.html(
        """
        <script>
        if (!window.__navInstalled) {
          window.__navInstalled = true;
          window.__go = function (search) {
            const url = new URL(window.location.href);
            const next = search.startsWith("?") ? search : "?" + search;
            if (url.search === next) return;
            url.search = next;
            history.pushState({}, "", url);
            window.dispatchEvent(new PopStateEvent("popstate"));
          };
          document.addEventListener("click", (event) => {
            const link = event.target && event.target.closest
              ? event.target.closest("a[href^='?']")
              : null;
            if (!link) return;
            event.preventDefault();
            event.stopPropagation();
            window.__go(link.getAttribute("href"));
          }, true);
          document.addEventListener("toggle", (event) => {
            const node = event.target;
            if (!node || !node.classList || !node.classList.contains("nav-group")) return;
            let open = {};
            try {
              open = JSON.parse(sessionStorage.getItem("nav-groups") || "{}");
            } catch (error) {
              open = {};
            }
            open[node.dataset.section] = node.open;
            sessionStorage.setItem("nav-groups", JSON.stringify(open));
          }, true);
        }
        function applyNavGroups() {
          let saved = null;
          try {
            const raw = sessionStorage.getItem("nav-groups");
            saved = raw ? JSON.parse(raw) : null;
          } catch (error) {
            saved = null;
          }
          document.querySelectorAll("details.nav-group").forEach((node) => {
            const key = node.dataset.section;
            if (saved && Object.prototype.hasOwnProperty.call(saved, key)) {
              node.open = !!saved[key];
            }
            if (node.querySelector(".chat-row.active")) node.open = true;
          });
        }
        applyNavGroups();
        setTimeout(applyNavGroups, 0);
        setTimeout(applyNavGroups, 80);
        </script>
        """,
        unsafe_allow_javascript=True,
        width="content",
    )


def _render_transcript(room_id: str) -> None:
    room = get_room(room_id)
    show_history = _param("panel") == "history"
    is_running = running(room.id)
    live = "1" if is_running else "0"
    replay = "1" if st.session_state.get("replay_room") == room.id else "0"
    if replay == "1":
        st.session_state.pop("replay_room", None)
    parts: list[str] = [
        (
            f'<div class="chat-wrap" data-live="{live}" data-replay="{replay}" '
            f'data-room="{html.escape(room.id, quote=True)}">'
        )
    ]
    if show_history:
        history = list_history(room.id)
        parts.append('<div class="chat-scroll"><div class="history">')
        if not history:
            parts.append('<div class="history-empty">No earlier chats</div>')
        for item in history:
            label = html.escape(f"{_when(item['created_at'])}  {item['title']}".strip())
            parts.append(f'<a href="?room={room.id}&open={item["id"]}" target="_self">{label}</a>')
        parts.append("</div></div></div>")
        st.html("".join(parts))
        return
    if room.kind == "group":
        parts.append(tasks_html(list_tasks(room.id)))
    parts.append('<div class="chat-scroll">')
    parts.append(messages_html(list_messages(room.id)))
    if is_running:
        parts.append(
            '<div class="msg pending"><div class="msg-meta">'
            '<span class="time">Working…</span></div></div>'
        )
    parts.append("</div></div>")
    # Markdown can split the HTML block at blank lines inside a message.
    st.html("".join(parts))
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    _type_chat(room.id)


def _watch_turn(room_id: str) -> None:
    if running(room_id):
        _seen_running.add(room_id)
        return
    if room_id in _seen_running:
        _seen_running.discard(room_id)
        st.rerun()


def _sidebar(selected: str) -> None:
    encoded = base64.b64encode(LOGO.read_bytes()).decode("ascii")
    rows: list[str] = [
        (
            '<div class="brand">'
            f'<img class="brand-logo" src="data:image/png;base64,{encoded}" alt="">'
            "<div><div class=\"brand-name\">Evolving Agents</div>"
            '<div class="brand-sub">Multi-agent collaboration</div></div>'
            "</div>"
            '<div class="side-scroll">'
        )
    ]
    for section, items in NAV:
        room_ids = [item[0] for item in items]
        opened = " open" if selected in room_ids else ""
        rows.append(
            f'<details class="nav-group" data-section="{html.escape(section.lower())}"{opened}>'
            f'<summary class="nav-label">{html.escape(section)}</summary>'
            '<div class="nav-items">'
        )
        for room_id, name, agent_id, _color, _letter in items:
            if agent_id:
                fallback = BLURB[agent_id]
            elif room_id == "room_group":
                fallback = "Planner, Researcher, Coder, Reviewer"
            else:
                fallback = "Only this scenario's four agents"
            klass = "chat-row active" if room_id == selected else "chat-row"
            href = f"?room={room_id}" if room_id == selected else f"?room={room_id}&enter=1"
            rows.append(
                (
                    f'<a class="{klass}" href="{href}" target="_self">'
                    f'{_mark(room_id, "avatar", 40)}'
                    '<span class="copy">'
                    f'<span class="name">{html.escape(name)}</span>'
                    f'<span class="preview">{html.escape(_preview(room_id, fallback))}</span>'
                    "</span></a>"
                )
            )
        rows.append("</div></details>")
    rows.append(f'<div class="me">{_gaze("me", "me-avatar", 40)}<div class="me-name">Me</div></div>')
    rows.append("</div>")
    st.sidebar.markdown("".join(rows), unsafe_allow_html=True)


st.set_page_config(
    page_title="Evolving Agents",
    page_icon=str(LOGO),
    layout="wide",
    initial_sidebar_state="expanded",
)
if not {'unsafe_allow_javascript', 'width'} <= set(inspect.signature(st.html).parameters):
    st.error(f'This Python environment has Streamlit {st.__version__}; the application requires Streamlit 1.66.1 or newer.')
    st.code('.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt\n'
            '.\\.venv\\Scripts\\python.exe -m streamlit run src/ui/app.py', language='powershell')
    st.stop()
st.markdown(f"<style>{(HERE / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
if not os.environ.get("PYTEST_CURRENT_TEST"):
    _install_nav()

ensure_default_rooms(HUMAN)
selected = _selected_room()
if selected and _param("halt") == "1":
    request_stop(selected)
    st.query_params.clear()
    st.query_params["room"] = selected
if selected and _param("enter") == "1":
    start_new_chat(selected)
    st.query_params.clear()
    st.query_params["room"] = selected
if selected and _param("new") == "1":
    start_new_chat(selected)
    st.query_params.clear()
    st.query_params["room"] = selected
if selected and _param("open"):
    open_history(selected, _param("open"))
    st.session_state["replay_room"] = selected
    st.query_params.clear()
    st.query_params["room"] = selected
_sidebar(selected)
if not selected:
    st.markdown(
        '<div class="chat-scroll"><div class="empty">Select an agent to start a new chat</div></div>',
        unsafe_allow_html=True,
    )
    st.stop()
room = get_room(selected)
if room.kind == 'group' and can_retry_failed(room.id):
    if st.sidebar.button('Continue failed task', help='Add feedback, retry the existing task, and review the changed work again.'):
        if reopen_failed(room.id):
            st.rerun()
show_history = _param("panel") == "history"

if room.kind == "private":
    agent_id = next(member.id for member in room.members if member.kind == "agent")
    short_name = next(name for _section, items in NAV for room_id, name, *_rest in items if room_id == room.id)
    title = short_name
    subtitle = BLURB[agent_id]
    prompt = f"Message {short_name}"
else:
    title = next(name for _section, items in NAV for room_id, name, *_rest in items if room_id == room.id)
    subtitle = " · ".join(member.name for member in room.members if member.kind == "agent")
    prompt = "Assign a task to this group"

if room.pause is not None:
    if "Deliver" in room.pause.question:
        prompt = "Type yes to deliver, or no to stop"
    elif room.pause.reason == "permission":
        prompt = "Type yes to allow, or no to refuse"
    else:
        prompt = "Type your answer"

history_href = f"?room={room.id}" if show_history else f"?room={room.id}&panel=history"
history_class = "icon-btn active" if show_history else "icon-btn"
new_icon = (
    '<svg viewBox="0 0 24 24" aria-hidden="true">'
    '<path d="M12 5v14M5 12h14"></path>'
    "</svg>"
)
history_icon = (
    '<svg viewBox="0 0 24 24" aria-hidden="true">'
    '<circle cx="12" cy="12" r="7"></circle>'
    '<path d="M12 8v5l3 2"></path>'
    "</svg>"
)
st.markdown(
    (
        '<div class="chat-head">'
        f'{_mark(room.id, "chat-avatar", 36)}'
        '<div class="chat-id">'
        f'<div class="chat-title">{html.escape(title)}</div>'
        f'<div class="chat-sub">{html.escape(subtitle)}</div>'
        "</div>"
        '<div class="chat-actions">'
        f'<a class="icon-btn" href="?room={room.id}&new=1" target="_self" title="New chat">{new_icon}</a>'
        f'<a class="{history_class}" href="{history_href}" target="_self" title="History">{history_icon}</a>'
        "</div></div>"
    ),
    unsafe_allow_html=True,
)
if running(room.id) and not os.environ.get("PYTEST_CURRENT_TEST"):
    st.fragment(run_every=0.2)(_render_transcript)(room.id)
    st.fragment(run_every=0.2)(_watch_turn)(room.id)
else:
    _render_transcript(room.id)
    _watch_turn(room.id)

if show_history:
    st.stop()
text = st.chat_input(prompt)
if text and not running(room.id):
    try:
        if room.pause is not None:
            resume_room(room.id, HUMAN.id, text)
        else:
            kind = "task" if room.kind == "group" else "chat"
            post_message(room.id, HUMAN, kind, text)
        start_job(room.id)
    except (RoomPaused, NotMember, InvalidRoom, RoomNotFound) as exc:
        st.error(str(exc))
    else:
        st.rerun()
