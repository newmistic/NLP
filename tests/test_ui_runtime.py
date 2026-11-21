"""Real Streamlit application flow against a local scripted HTTP provider."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src import llm, memory
from src.evaluation import load_reports
from src.sandbox import workspace
from src.session import api, history
from test_real_runtime import PLAN, REPLY, REVIEW, provider_endpoint, runtime


def test_page_generates_executes_and_delivers_real_artifact(runtime, monkeypatch):
    provider, _, root = runtime
    provider.queue("planner", PLAN)
    provider.queue("researcher", {"type": "pause", "question": "Which greeting?"},
                   {"type": "reply", "content": "Use Hello as the greeting"})
    provider.queue("coder", {"type": "tool", "name": "write_file", "args": {"path": "hello.py", "content": "print('Hello')\n"}},
                   {"type": "tool", "name": "run_python", "args": {"path": "hello.py"}}, REPLY)
    provider.queue("reviewer", REVIEW)
    llm.set_complete(None)
    with provider_endpoint(provider) as (base, requests):
        monkeypatch.setenv("HKGAI_API_KEY", "local-fixture-key")
        monkeypatch.setenv("HKGAI_BASE_URL", base)
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        monkeypatch.setenv("SESSION_DATA_ROOT", str(root / "rooms"))
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src/ui/app.py"))
        app.run(timeout=30)
        assert not app.exception
        app.query_params["room"] = "room_group"
        app.query_params["enter"] = "1"
        app.run(timeout=30)
        app.chat_input[0].set_value("Create hello.py printing Hello, use code_task skill").run(timeout=30)
        assert not app.exception
        assert "Which greeting?" in "\n".join(block.value for block in app.markdown)
        task_ids = {task.id for task in api.list_tasks("room_group")}
        assert len(task_ids) == 4

        app.chat_input[0].set_value("Use Hello").run(timeout=30)
        assert not app.exception
        assert {task.id for task in api.list_tasks("room_group")} == task_ids
        assert (workspace("agent:coder") / "hello.py").read_text() == "print('Hello')\n"
        page = "\n".join(block.value for block in app.markdown)
        assert "run_python: Hello" in page
        assert "Deliver this result?" in page
        app.chat_input[0].set_value("yes").run(timeout=30)
        assert not app.exception
        assert api.get_room("room_group").status == "done"
        assert len(api.list_tasks("room_group", "done")) == 4
        lesson, = memory.recent("agent:coder")
        assert "Source and checks match the task" in str(lesson["evidence"])
        assert load_reports(root / "evaluations")[0]["overall_success"] is True
        assert len(requests) == 7

        app.query_params["new"] = "1"
        app.run(timeout=30)
        assert not app.exception
        assert api.list_messages("room_group") == []
        assert api.list_tasks("room_group") == []
        assert len(history.list_history("room_group")) == 1
        assert load_reports(root / "evaluations")[0]["overall_success"] is True
