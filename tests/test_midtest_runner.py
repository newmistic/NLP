"""Test the midtest runner with real session state and scripted model replies."""

import hashlib
import json
import os
from dataclasses import replace
from zipfile import ZipFile

import pytest

from scripts import run_midtest
from src import context, llm, orchestrator
from src.agents import load_profile
from src.models import Member
from src.sandbox import set_agent_root, workspace
from src.session import api, store


def test_redirected_windows_console_can_print_source_symbols_without_aborting(monkeypatch):
    import io
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding='gbk')
    with monkeypatch.context() as patch:
        patch.setattr(run_midtest.sys, 'stdout', stream)
        run_midtest._configure_console()
        print('Campus area: 12 m²; research: α → β', file=stream, flush=True)
    assert buffer.getvalue().decode('utf-8').splitlines() == ['Campus area: 12 m²; research: α → β']


def test_evidence_export_survives_a_brief_windows_reader_lock(tmp_path, monkeypatch):
    from pathlib import Path
    destination = tmp_path / 'evidence.json'
    destination.write_text('{"status":"old"}', encoding='utf-8')
    replace_file = Path.replace
    attempts = 0

    def replace(source, target):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            assert json.loads(destination.read_text(encoding='utf-8'))['status'] == 'old'
            error = PermissionError('reader holds destination')
            error.winerror = 5
            raise error
        return replace_file(source, target)

    monkeypatch.setattr(Path, 'replace', replace)
    monkeypatch.setattr(store.time, 'sleep', lambda _: None)
    run_midtest._write_json(destination, {'status': 'new'})
    assert attempts == 3
    assert json.loads(destination.read_text(encoding='utf-8')) == {'status': 'new'}


def _software_materials() -> dict[str, str]:
    rows = ["| Agent ID | Role |", "|---|---|"]
    sections = []
    for agent_id in api.SOFTWARE:
        profile = load_profile(agent_id)
        name, prompt = profile.name, profile.body
        if not name:
            heading, _, prompt = prompt.partition("\n")
            name = heading.removeprefix("\ufeff# ")
        key = agent_id.removeprefix("agent:")
        rows.append(f"| `{key}` | {name} |")
        sections.append(f"## {name} ({key})\n\n```text\n{prompt.strip()}\n```")
    return {
        "01_role_initialization.md": "# Software Test\n\n" + "\n".join(rows + [""] + sections),
        "02_task_1.md": "# Initial delivery\n\n```text\nBuild fixture version 1.\n```\n",
        "03_task_2.md": "# Follow-up task\n\n```text\nBuild fixture version 2.\n```\n",
    }


def test_teacher_archive_and_extracted_dir_produce_identical_cases(tmp_path):
    folder = "scenario_1_software_engineering 2"
    extraction = tmp_path / folder
    extraction.mkdir()
    archive = tmp_path / "Mid_Test.zip"
    with ZipFile(archive, "w") as target:
        for name, text in _software_materials().items():
            (extraction / name).write_text(text, encoding="utf-8")
            target.writestr(f"{folder}/{name}", text)
            target.writestr(f"__MACOSX/{folder}/{name}", "metadata")
    cases = run_midtest.load_scenarios(archive, "software")
    assert cases == run_midtest.load_scenarios(tmp_path, "software")
    assert [member.id for member in cases[0].agents] == list(api.SOFTWARE)
    assert [task.text for task in cases[0].tasks] == ["Build fixture version 1.", "Build fixture version 2."]


def test_teacher_prompt_mismatch_is_reported_before_running(tmp_path):
    archive = tmp_path / "Mid_Test.zip"
    documents = _software_materials()
    roles = "01_role_initialization.md"
    documents[roles] = documents[roles].replace("You are the technical lead", "You are an unknown role")
    with ZipFile(archive, "w") as target:
        for key, text in documents.items():
            target.writestr(f"scenario_1_software_engineering/{key}", text)
    with pytest.raises(run_midtest.MaterialsError, match="shared profile for lead"):
        run_midtest.load_scenarios(archive, "software")


@pytest.fixture
def test_runtime(tmp_path, monkeypatch):
    def test_profiles(agent_id):
        original = load_profile(agent_id)
        return replace(original, tools=("write_file",)) if agent_id == "agent:dev" else original

    # These are test-only permissions. The CLI never overrides a registered profile.
    monkeypatch.setattr(context, "load_profile", test_profiles)
    monkeypatch.setattr(orchestrator, "load_profile", test_profiles)
    store.set_data_root(tmp_path / "rooms")
    set_agent_root(tmp_path / "agents")
    try:
        yield run_midtest._read_scenario(
            "software", {("software", name): text for name, text in _software_materials().items()},
        )
    finally:
        llm.set_complete(None)
        set_agent_root(None)
        store.set_data_root(None)


def _plan():
    return {"type": "plan", "summary": "Build and verify the fixture", "stages": [
        {"id": "build", "assignee": "agent:dev", "goal": "Create the requested version", "kind": "work", "depends_on": []},
        {"id": "verify", "assignee": "agent:qa", "goal": "Inspect the fixture", "kind": "review",
         "depends_on": ["build"], "revises": "build"},
    ]}


def _delivery_actions(version):
    return [
        _plan(),
        {"type": "tool", "name": "write_file", "args": {"path": "app.py", "content": f"version = {version}\n"}},
        {"type": "tool", "name": "write_file",
         "args": {"path": "USAGE.md", "content": "Run `python app.py` from this directory.\n"}},
        {"type": "reply", "content": f"Fixture version {version} saved"},
        {"type": "review", "passed": True, "content": "Fixture checked"},
    ]


def test_paired_run_exports_same_room_dialogue_and_task_specific_artifact_versions(
    test_runtime, tmp_path, monkeypatch,
):
    actions = iter([{"type": "pause", "question": "Which fixture should I build?"}, *_delivery_actions(1),
                    *_delivery_actions(2)])
    llm.set_complete(lambda _: json.dumps(next(actions)))
    answers = iter(["Use the requested fixture", "yes", "yes"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    rows = run_midtest.run_scenario(test_runtime, tmp_path, Member("human:evaluation", "human", "Requester"))
    assert [row["workflow_success"] for row in rows] == [True, True]
    assert [row["quality_status"] for row in rows] == ["unverified", "unverified"]
    exported = json.loads((tmp_path / "software" / "evidence.json").read_text(encoding="utf-8"))
    assert api.get_room(exported["room_id"]).scene == "plan:software"
    assert {message["room_id"] for message in exported["dialogue"]} == {exported["room_id"]}
    original = [row for row in exported["dialogue"] if row["kind"] == "task" and row["sender"]["kind"] == "human"]
    assert [message["content"] for message in original] == [task.text for task in test_runtime.tasks]
    assert [message["content"] for message in exported["dialogue"] if message["kind"] == "answer"] == [
        "Use the requested fixture", "yes", "yes",
    ]
    for version, row in enumerate(rows, start=1):
        report = json.loads((tmp_path / row["workflow_report"]).read_text(encoding="utf-8"))
        assert report["request_id"] == original[version - 1]["id"]
        expected = {
            "app.py": f"version = {version}{os.linesep}",
            "USAGE.md": f"Run `python app.py` from this directory.{os.linesep}",
        }
        assert {artifact["path"] for artifact in row["artifacts"]} == expected.keys()
        for artifact in row["artifacts"]:
            copied = (tmp_path / artifact["snapshot"]).read_bytes()
            assert copied == expected[artifact["path"]].encode()
            assert artifact["sha256"] == hashlib.sha256(copied).hexdigest()
    assert (workspace("agent:dev") / "app.py").read_text(encoding="utf-8") == "version = 2\n"


def test_missing_human_answer_saves_partial_evidence_without_approving(
    test_runtime, tmp_path, monkeypatch,
):
    actions = iter(_delivery_actions(1))
    llm.set_complete(lambda _: json.dumps(next(actions)))

    def missing_input(_prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", missing_input)
    with pytest.raises(EOFError):
        run_midtest.run_scenario(test_runtime, tmp_path, Member("human:evaluation", "human", "Requester"))
    evidence = json.loads((tmp_path / "software" / "evidence.json").read_text(encoding="utf-8"))
    assert all(item["kind"] != "answer" for item in evidence["dialogue"])
    row, = evidence["tasks"]
    assert row["workflow_success"] is None and row["workflow_status"] == "awaiting_delivery"
    assert row["artifacts"] == []
    assert not (tmp_path / "software" / "artifacts").exists()


def test_preferences_are_separate_from_original_teacher_tasks(test_runtime, tmp_path, monkeypatch):
    monkeypatch.setattr(orchestrator, "handle_turn", lambda *_: None)
    preference = "Use a local browser page with three rooms."
    run_midtest.run_scenario(test_runtime, tmp_path, Member("human:evaluation", "human", "Requester"),
                             preferences=preference)
    evidence = json.loads((tmp_path / "software" / "evidence.json").read_text(encoding="utf-8"))
    human = [m for m in evidence["dialogue"] if m["sender"]["kind"] == "human"]
    assert human[0]["kind"] == "chat" and human[0]["content"] == preference
    assert [m["content"] for m in human if m["kind"] == "task"] == [t.text for t in test_runtime.tasks]


def test_fallback_evidence_still_checks_required_html_output(test_runtime, tmp_path, monkeypatch):
    first = replace(test_runtime.tasks[0], verify_slides=True)
    scenario = replace(test_runtime, tasks=(first,))
    actions = iter(_delivery_actions(1))
    llm.set_complete(lambda _: json.dumps(next(actions)))
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    row, = run_midtest.run_scenario(scenario, tmp_path, Member("human:evaluation", "human", "Requester"))
    assert row["workflow_success"] is True
    assert row["independent_checks"]["html_slides"]["status"] == "failed"


@pytest.mark.parametrize(("verify_slides", "skill_id", "checks_expected"), [
    (False, "code_task", False),
    (True, "code_task", True),
    (False, "fund_html_slides", True),
])
def test_slide_evidence_follows_expectation_or_selected_skill(
    test_runtime, tmp_path, monkeypatch, verify_slides, skill_id, checks_expected,
):
    first = replace(test_runtime.tasks[0], verify_slides=verify_slides)
    scenario = replace(test_runtime, tasks=(first, test_runtime.tasks[1]))
    human = Member("human:evaluation", "human", "Requester")
    room = api.create_room("group", scenario.title, [human, *scenario.agents], "plan:software")
    request = api.post_message(room.id, human, "task", first.text)
    monkeypatch.setattr(run_midtest, "_matching_report", lambda *_: {
        "run_id": "example", "parent_id": "task_1", "skill_id": skill_id,
        "status": "complete", "overall_success": True,
    })
    snapshots = [{"path": "index.html", "snapshot": "software/index.html"}]
    monkeypatch.setattr(run_midtest, "_snapshot_outputs", lambda *_: snapshots)
    monkeypatch.setattr(run_midtest, "_html_checks", lambda _, files: {"status": "passed", "files": files})

    evidence = run_midtest._task_evidence(tmp_path, scenario, 1, request, "")
    assert ("independent_checks" in evidence) is checks_expected
    if checks_expected:
        assert evidence["independent_checks"]["html_slides"]["files"] == snapshots


@pytest.mark.parametrize(("delivered", "snapshots", "expected"), [
    (True, [{"path": "notes.md", "snapshot": "notes.md"}], "failed"),
    (True, [], "failed"),
    (True, None, "unverified"),
    (True, [{"path": "slides.html", "unavailable": "Missing bytes"}], "unverified"),
    (False, [], "unverified"),
    (None, [], "unverified"),
])
def test_required_slide_evidence_distinguishes_missing_from_unavailable(
    test_runtime, tmp_path, monkeypatch, delivered, snapshots, expected,
):
    first = replace(test_runtime.tasks[0], verify_slides=True)
    scenario = replace(test_runtime, tasks=(first, test_runtime.tasks[1]))
    human = Member("human:evaluation", "human", "Requester")
    room = api.create_room("group", scenario.title, [human, *scenario.agents], "plan:software")
    request = api.post_message(room.id, human, "task", first.text)
    monkeypatch.setattr(run_midtest, "_matching_report", lambda *_: {
        "run_id": "example", "parent_id": "task_1", "skill_id": "code_task",
        "status": "recorded", "overall_success": delivered,
    })
    monkeypatch.setattr(run_midtest, "_snapshot_outputs", lambda *_: snapshots)

    evidence = run_midtest._task_evidence(tmp_path, scenario, 1, request, "")
    assert evidence["independent_checks"]["html_slides"]["status"] == expected
