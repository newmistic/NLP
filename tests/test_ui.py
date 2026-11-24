import html
import json
import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.llm import set_complete
from src.sandbox import set_agent_root
from src.session import store


def test_unsupported_html_runtime_shows_setup_instructions_instead_of_crashing(monkeypatch):
    import streamlit
    monkeypatch.setattr(streamlit, 'html', lambda body: None)
    app_path = Path(__file__).resolve().parents[1] / 'src' / 'ui' / 'app.py'
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    assert not app.exception
    assert 'requires Streamlit 1.66.1 or newer' in app.error[0].value
    assert '.venv' in app.code[0].value


def _fake(messages: list[dict[str, str]]) -> str:
    user = messages[1]["content"]
    if "output plan" in user:
        return json.dumps(
            {
                "type": "plan",
                "summary": "拆成查方案和实现",
                "research": "查实现方案",
                "code": "写成 main.py",
            },
            ensure_ascii=False,
        )
    if "output review" in user:
        return json.dumps(
            {"type": "review", "passed": True, "content": "可以通过"},
            ensure_ascii=False,
        )
    return json.dumps({"type": "reply", "content": "Got it"}, ensure_ascii=False)


def test_page_private_group_and_pause(tmp_path: Path):
    root = tmp_path / "rooms"
    root.mkdir()
    os.environ["SESSION_DATA_ROOT"] = str(root)
    store.set_data_root(root)
    set_agent_root(tmp_path / "agents")
    set_complete(_fake)
    try:
        app_path = Path(__file__).resolve().parents[1] / "src" / "ui" / "app.py"
        app = AppTest.from_file(str(app_path))
        app.run(timeout=30)
        assert not app.exception

        page = "\n".join(block.value for block in app.markdown)
        assert "Evolving Agents" in page
        assert "Select an agent" in page
        assert "显示名" not in page
        assert not app.chat_input

        app.query_params["room"] = "room_private_planner"
        app.query_params["enter"] = "1"
        app.run(timeout=30)
        assert not app.exception
        message = "Hello\n\n```python\n    print('<b>literal</b>')\n```\n\nStill in the same message"
        app.chat_input[0].set_value(message).run(timeout=30)
        assert not app.exception
        transcript, = app.get("html")
        assert not getattr(transcript.proto, "unsafe_allow_javascript", False)
        assert f'<span class="src">{html.escape(message)}</span>' in transcript.proto.body
        assert transcript.proto.body.count('class="msg mine"') == 1
        assert '<span class="src">Got it</span>' in transcript.proto.body

        app.query_params["room"] = "room_group"
        app.run(timeout=30)
        assert not app.exception
        app.chat_input[0].set_value("Please deliver").run(timeout=30)
        assert not app.exception
        assert not app.info
        page = app.get("html")[0].proto.body
        assert "Deliver this result?" in page
        assert "Reply in the box below" in page

        app.chat_input[0].set_value("yes").run(timeout=30)
        assert not app.exception
        assert not app.info
        page = app.get("html")[0].proto.body
        assert "yes" in page
        assert "Got it" in page
    finally:
        set_complete(None)
        set_agent_root(None)
        store.set_data_root(None)
        os.environ.pop("SESSION_DATA_ROOT", None)
