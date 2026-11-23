"""Check the software QA recovery and the newsroom handoff from their room entry points."""

import json
from collections import deque

import pytest

from src import newsroom_workflow, orchestrator as orch
from src.models import Member
from src.sandbox import set_agent_root, workspace
from src.session import api, store
from src.stage_handoffs import delivery_manifest
from src.tools import ExecutionResult


@pytest.fixture
def course_rooms(tmp_path, monkeypatch):
    # Explicitly exercise the optional legacy workflow implementation.
    monkeypatch.setenv("NLP_LEGACY_SCENE_WORKFLOWS", "1")
    human = Member(id="human:yan", kind="human", name="yan")
    store.set_data_root(tmp_path / "rooms")
    set_agent_root(tmp_path / "agents")
    api.ensure_default_rooms(human)
    turns = {}

    def model(messages, stop=None, *, json_response=False):
        name = messages[0]["content"].split("。", 1)[0].removeprefix("你是 ")
        action = turns[name].popleft()
        if callable(action):
            action = action(messages)
        return iter([action if isinstance(action, str) else json.dumps(action)])

    monkeypatch.setattr(orch, "iter_content", model)
    try:
        yield human, turns
    finally:
        set_agent_root(None)
        store.set_data_root(None)


def tool(name, **args):
    return {"type": "tool", "name": name, "args": args}


def reply(content):
    return {"type": "reply", "content": content}


def review(passed, content):
    return {"type": "review", "passed": passed, "content": content}


def test_software_qa_runs_a_bounded_check_after_a_server_timeout(course_rooms, monkeypatch):
    human, turns = course_rooms
    room = "room_group_software"
    program = (
        "from http.server import HTTPServer, BaseHTTPRequestHandler\n"
        "def ready():\n    return 'ok'\n"
        "if __name__ == '__main__':\n"
        "    HTTPServer(('127.0.0.1', 8000), BaseHTTPRequestHandler).serve_forever()\n"
    )
    turns["Technical Lead"] = deque([{"type": "plan", "summary": "Build a small web app", "stages": [
        {"id": "build", "assignee": "agent:dev", "goal": "Create the app", "kind": "work", "depends_on": []},
        {"id": "check", "assignee": "agent:qa", "goal": "Verify the app", "kind": "review", "depends_on": ["build"]},
        {"id": "ship", "assignee": "agent:release", "goal": "Document how to launch it", "kind": "work",
         "depends_on": ["check"]},
    ]}])
    turns["Software Developer"] = deque([tool("write_file", path="app.py", content=program), reply("Saved the web app.")])
    turns["Release Manager"] = deque([tool("write_file", path="README.md", content="Start with python app.py."),
                                      reply("Saved the launch guide.")])

    def app_path():
        root = workspace("agent:qa")
        file, = (root / "handoff").rglob("app.py")
        assert file.read_text(encoding="utf-8") == program
        return file.relative_to(root).as_posix()

    def bounded(messages):
        assert "A passing verdict needs a successful bounded check" in messages[1]["content"]
        assert "command timed out before checking behavior" in messages[1]["content"]
        code = f"import runpy\nassert runpy.run_path({app_path()!r})['ready']() == 'ok'\nprint('Readiness check passed')"
        return tool("run_python", code=code)

    def verdict(messages):
        assert "Readiness check passed" in messages[1]["content"]
        return review(True, "Loaded the handed-off entry point and verified its ready result in a bounded test.")

    turns["Test Engineer"] = deque([
        lambda _: tool("read_file", path=app_path()),
        lambda _: tool("run_python", path=app_path()),
        review(True, "The server ran."),
        bounded,
        verdict,
    ])
    real_execution = orch.run_execution
    executions = []

    def execution(actor, name, args):
        executions.append(args)
        if "path" in args:
            assert args["path"] == app_path()
            return ExecutionResult(False, None, "Stopped after 10 seconds", "timeout")
        return real_execution(actor, name, args)

    monkeypatch.setattr(orch, "run_execution", execution)
    api.post_message(room, human, "task", "Build and independently verify a local web app.")
    orch.handle_turn(room)

    tasks = {task.assignee: task for task in api.list_tasks(room)}
    assert len(executions) == 2
    assert tasks["agent:qa"].result.startswith("Loaded the handed-off entry point")
    assert api.get_room(room).pause.question == "Deliver this result?"


def test_newsroom_rechecks_the_revised_report_before_delivery(course_rooms, monkeypatch):
    human, turns = course_rooms
    room = "room_group_newsroom"
    url = "https://example.org/library/reopening"
    source = "The city library reopened on October 12."
    seed = "# Library reopening\n" + ("Background for readers. " * 170)
    draft = seed + f"\nOpening day was October 13.\nSource: {url}\n"
    final = seed + f"\n{source}\nSource: {url}\n"
    seen = []

    def fetch(link):
        seen.append(link)
        return f"Source: {link}\n\n{source}"

    monkeypatch.setattr(newsroom_workflow.web_sources, "fetch", fetch)
    turns["Editor-in-Chief"] = deque([{
        "type": "plan", "summary": "Library reopening", "brief": "Prepare a library article and newsletter.",
        "use_web_sources": True,
    }])

    def revise(messages):
        assert f"Source: {url}\n\n{source}" in messages[-1]["content"]
        assert "Fact-check findings" in messages[-1]["content"]
        return tool("write_file", path="report.md", content=final)

    turns["Reporter"] = deque([
        tool("fetch_url", url=url), tool("write_file", path="report.md", content=draft), reply("Saved the draft."),
        revise, reply("Corrected the draft."),
    ])

    def read_copy(actor, expected, offset=0):
        def action(messages):
            root = workspace(actor)
            file, = [path for path in (root / "handoff").rglob("report.md") if path.read_text(encoding="utf-8") == expected]
            relative = file.relative_to(root).as_posix()
            assert relative in messages[1]["content"]
            return tool("read_file", path=relative, offset=offset)
        return action

    turns["Fact-Checker"] = deque([
        read_copy("agent:fact_checker", draft), read_copy("agent:fact_checker", draft, 4000),
        tool("fetch_url", url=url), review(False, "The opening date needs to be October 12."),
        read_copy("agent:fact_checker", final), read_copy("agent:fact_checker", final, 4000),
        tool("fetch_url", url=url), review(True, "The revised date matches the announcement."),
    ])
    turns["Editor"] = deque([
        read_copy("agent:editor", final), read_copy("agent:editor", final, 4000),
        reply("The checked article and newsletter are ready."),
    ])

    api.post_message(room, human, "task", "Report the library reopening in an article and newsletter.")
    orch.handle_turn(room)

    assert seen == [url] * 3
    assert api.get_room(room).pause.question == "Deliver this result?"
    assert not (workspace("agent:editor") / "report.md").is_file()
    assert all(not queue for queue in turns.values())
    parent = next(task for task in api.list_tasks(room) if task.parent_id is None)
    api.resume_room(room, human.id, "yes")
    orch.handle_turn(room)
    saved = delivery_manifest(room, parent.id)
    [article] = [entry for entries in saved["artifacts"].values() for entry in entries]
    assert article["content"].replace("\r\n", "\n") == final


@pytest.mark.parametrize("lookup", ["reporter", "fallback", "official_index"])
def test_newsroom_opens_specific_sources_when_search_keeps_returning_entry_pages(
    course_rooms, monkeypatch, lookup,
):
    human, turns = course_rooms
    room = "room_group_newsroom"
    site = "https://college.example.org/"
    article = site + "news/robotics-lab-opening"
    fact = "The college opened a robotics lab for students on October 12."
    report = f"# New robotics lab\n\n{fact}\n\n## Newsletter\n{fact}\n\nSource: {article}\n"
    searched = []
    opened = []

    def search(query):
        searched.append(query)
        return f"Search results:\n1. College homepage\n   URL: {site}\n2. Admissions\n   URL: {site}admissions"

    def download(url, timeout):
        opened.append(url)
        if url == site:
            page = (
                '<title>College homepage</title><main>'
                '<a href="/news/art-prize">College announces a student art prize</a>'
                '<a href="/news/robotics-lab-opening">New teaching facilities</a>'
                '</main>'
            )
        else:
            assert url == article
            page = (
                '<title>Robotics lab opening</title><main><p>' + ('Background. ' * 145)
                + '</p><p>' + fact + '</p><a href="/news">More college news</a></main>'
            )
        return page, url, "text/html"

    monkeypatch.setattr(newsroom_workflow.web_sources, "search", search)
    monkeypatch.setattr(newsroom_workflow.web_sources, "_download", download)
    turns["Editor-in-Chief"] = deque([{
        "type": "plan", "summary": "College robotics news", "brief": "Report a recent robotics event and prepare a newsletter item.",
        "use_web_sources": True, "search_query": "college robotics lab announcement",
        "source_url": site if lookup == "official_index" else "",
    }])

    def save_with_source(messages):
        assert fact in messages[-1]["content"]
        return tool("write_file", path="robotics.md", content=report)

    first = {
        "reporter": [tool("search", query="college robotics lab announcement")],
        "fallback": [reply("")],
        "official_index": [],
    }[lookup]
    follow_index = [tool("search", query="college student robotics lab launch")] if first else []
    turns["Reporter"] = deque([
        *first,
        tool("search", query="college recent robotics lab"),
        *follow_index,
        save_with_source, reply("Saved the article and newsletter."),
    ])

    def read_current(actor):
        def action(messages):
            root = workspace(actor)
            file, = (root / "handoff").rglob("robotics.md")
            assert file.read_text(encoding="utf-8") == report
            path = file.relative_to(root).as_posix()
            assert path in messages[-1]["content"]
            return tool("read_file", path=path)
        return action

    turns["Fact-Checker"] = deque([
        read_current("agent:fact_checker"), tool("fetch_url", url=article),
        review(True, "Both versions match the official lab announcement."),
    ])
    turns["Editor"] = deque([read_current("agent:editor"), reply("The two checked versions are ready.")])

    api.post_message(room, human, "task", "Choose a recent college robotics event and report it for students.")
    orch.handle_turn(room)

    assert searched == (["college robotics lab announcement"] if first else [])
    assert opened == [site, article, article]
    assert api.get_room(room).pause.question == "Deliver this result?"


def test_newsroom_retries_off_topic_results_before_saving_the_report(course_rooms, monkeypatch):
    human, turns = course_rooms
    room = "room_group_newsroom"
    query = "municipal library reopening"
    refined = "municipal library reopening council"
    unrelated = "https://weather.example.org/forecast"
    source = "https://council.example.org/library/reopening"
    fact = "The municipal library reopened on October 12."
    queries = []
    fetched = []

    def search(query):
        queries.append(query)
        if query == refined:
            return f"Search results:\n1. Municipal library reopening\n   URL: {source}"
        return f"Search results:\n1. Weather forecast\n   URL: {unrelated}"

    def fetch(url):
        fetched.append(url)
        body = fact if url == source else "Check the coastal rainfall forecast."
        return f"Source: {url}\n\n{body}"

    monkeypatch.setattr(newsroom_workflow.web_sources, "search", search)
    monkeypatch.setattr(newsroom_workflow.web_sources, "fetch", fetch)
    turns["Editor-in-Chief"] = deque([{
        "type": "plan", "summary": "Library reopening", "brief": "Prepare a local news article.",
        "use_web_sources": True, "search_query": query,
    }])
    report = f"# Municipal library reopening\n\n{fact}\n\n{source}\n"
    turns["Reporter"] = deque([
        tool("search", query=query), reply("I will refine the search."),
        tool("fetch_url", url=unrelated),
        tool("write_file", path="placeholder.md", content="The event is unresolved."),
        tool("search", query=refined), reply("Use the council announcement."),
        tool("write_file", path="report.md", content=report), reply("Saved the sourced article."),
    ])

    def read_report(_):
        root = workspace("agent:fact_checker")
        draft, = (root / "handoff").rglob("report.md")
        return tool("read_file", path=draft.relative_to(root).as_posix())

    def final_note(messages):
        assert report.strip() in messages[-1]["content"]
        return reply("The checked article is ready.")

    turns["Fact-Checker"] = deque([
        read_report, tool("fetch_url", url=source), review(True, "The date matches the council announcement."),
    ])
    turns["Editor"] = deque([final_note])
    api.post_message(room, human, "task", "Investigate the municipal library reopening.")
    orch.handle_turn(room)

    assert queries == [query, refined]
    assert fetched == [unrelated, source, source]
    assert not (workspace("agent:reporter") / "placeholder.md").exists()
    assert api.get_room(room).pause.question == "Deliver this result?"
    assert all(not queue for queue in turns.values())


def test_newsroom_reserves_a_draft_after_research_and_retries_a_cut_tool_call(course_rooms, monkeypatch):
    human, turns = course_rooms
    room = "room_group_newsroom"
    source = "https://observatory.example.org/news/student-observation-night"
    fact = "The observatory announced a student observation night for November 14."
    report = f"# Student observation night\n\n{fact}\n\n## Bulletin\n{fact}\n\nSource: {source}\n"

    def fetch(url):
        return f"Source: {source}\n\n{fact}" if url == source else "Fetch failed: page unavailable"

    monkeypatch.setattr(newsroom_workflow.web_sources, "fetch", fetch)
    turns["Editor-in-Chief"] = deque([{
        "type": "plan", "summary": "Observatory announcement", "brief": "Write an article and bulletin for students.",
        "use_web_sources": True,
    }])

    def cut_write(messages):
        assert fact in messages[-1]["content"]
        assert "- fetch_url:" not in messages[0]["content"]
        return '{"type":"tool","name":"write_file","args":{"path":"reports/observation.md","content":"'

    def complete_write(messages):
        assert fact in messages[-1]["content"]
        assert "previous response saved no file" in messages[-1]["content"]
        return tool("write_file", path="reports/observation.md", content=report)

    turns["Reporter"] = deque([
        *[tool("fetch_url", url=f"https://observatory.example.org/archive/{index}")
          for index in range(newsroom_workflow.LIMITS[newsroom_workflow.DRAFT] - 1)],
        tool("fetch_url", url=source),
        cut_write, complete_write, reply("Saved both versions in reports/observation.md."),
    ])

    def read_report(actor):
        def action(_):
            root = workspace(actor)
            path, = (root / "handoff").rglob("observation.md")
            assert path.read_text(encoding="utf-8") == report
            return tool("read_file", path=path.relative_to(root).as_posix())
        return action

    turns["Fact-Checker"] = deque([
        read_report("agent:fact_checker"), tool("fetch_url", url=source),
        review(True, "The announcement supports the date in both versions."),
    ])
    turns["Editor"] = deque([read_report("agent:editor"), reply("The article and bulletin are ready.")])
    api.post_message(room, human, "task", "Report a recent observatory event for students.")
    orch.handle_turn(room)

    assert api.get_room(room).pause is not None
    assert api.get_room(room).pause.question == "Deliver this result?"
    assert all(not queue for queue in turns.values())


@pytest.mark.parametrize("pause_before_verdict", [False, True])
def test_newsroom_finishes_the_review_on_the_existing_draft(course_rooms, monkeypatch, pause_before_verdict):
    human, turns = course_rooms
    room = "room_group_newsroom"
    source = "https://museum.example.org/news/student-exhibit"
    fact = "The museum opened its student exhibition on November 14."
    report = f"# Student exhibition opens\n\n{fact}\n\n## Bulletin\n{fact}\n\n{source}\n"
    lookups = []

    def fetch(url):
        lookups.append(url)
        assert url == source
        return f"Source: {source}\n\n{fact}"

    monkeypatch.setattr(newsroom_workflow.web_sources, "fetch", fetch)
    turns["Editor-in-Chief"] = deque([{
        "type": "plan", "summary": "Museum exhibition", "brief": "Write an article and bulletin for students.",
        "use_web_sources": True,
    }])
    turns["Reporter"] = deque([
        tool("fetch_url", url=source), tool("write_file", path="exhibition.md", content=report),
        reply("Saved both versions."),
    ])

    def read_report(actor):
        def action(_):
            root = workspace(actor)
            draft, = (root / "handoff").rglob("exhibition.md")
            assert draft.read_text(encoding="utf-8") == report
            return tool("read_file", path=draft.relative_to(root).as_posix())
        return action

    def verdict(messages):
        assert "- fetch_url:" not in messages[0]["content"]
        assert fact in messages[-1]["content"]
        assert f"Source: {source}" in messages[-1]["content"]
        return "Verdict: PASS\nThe announcement confirms the date in the article and bulletin."

    missing_verdicts = [reply("")] * 4 if pause_before_verdict else [reply("I checked the evidence.")]
    turns["Fact-Checker"] = deque([
        read_report("agent:fact_checker"),
        review(True, "Looks accurate."),
        tool("fetch_url", url=source),
        reply("The report and source are ready to compare."),
        *missing_verdicts,
        verdict,
        *[reply("")] * 6,
    ])
    turns["Editor"] = deque([read_report("agent:editor"), reply("The two checked versions are ready.")])
    api.post_message(room, human, "task", "Report a recent museum event for students.")
    orch.handle_turn(room)

    if pause_before_verdict:
        pause = api.get_room(room).pause
        assert pause is not None and pause.asked_by == "agent:fact_checker"
        checked_task = pause.task_id
        assert len(turns["Editor"]) == 2
        api.resume_room(room, human.id, "retry")
        orch.handle_turn(room)
        assert [task.id for task in api.list_tasks(room) if task.assignee == "agent:fact_checker"] == [checked_task]
    assert api.get_room(room).pause is not None
    assert api.get_room(room).pause.question == "Deliver this result?"
    [check_task] = [task for task in api.list_tasks(room) if task.assignee == "agent:fact_checker"]
    assert "confirms the date" in check_task.result
    assert lookups == [source, source]


@pytest.mark.parametrize("has_trailing_comma", [False, True])
def test_fund_team_saves_the_introduction_without_asking_the_user_to_repair_json(
    course_rooms, has_trailing_comma,
):
    human, turns = course_rooms
    room = "room_group_fund"
    introduction = "# Simulated proposal\n\nWhich risks should I know?\n\nThe example assumes a long time horizon.\n"
    save = tool("write_file", path="client_introduction.md", content=introduction)
    malformed = json.dumps(save).replace(r"\n", "\n")
    turns["Fund Manager"] = deque([{"type": "plan", "mode": "other", "summary": "Prepare the simulated proposal introduction", "stages": [
        {"id": "explain", "assignee": "agent:marketing", "goal": "Save the plain-language introduction",
         "kind": "work", "depends_on": []},
        {"id": "review", "assignee": "agent:risk", "goal": "Review the saved introduction", "kind": "review",
         "depends_on": ["explain"]},
    ]}])

    def correct(messages):
        assert "complete JSON file-writing action" in messages[-1]["content"]
        return save

    write_actions = [malformed[:-1] + ",}", correct] if has_trailing_comma else [malformed]
    turns["Marketing Specialist"] = deque([*write_actions, reply("Saved the introduction.")])

    def read_saved_file(_):
        root = workspace("agent:risk")
        file, = (root / "handoff").rglob("client_introduction.md")
        assert file.read_text(encoding="utf-8") == introduction
        return tool("read_file", path=file.relative_to(root).as_posix())

    turns["Risk Manager"] = deque([
        read_saved_file, review(True, "The introduction clearly states that the profile is a simulation assumption."),
    ])
    api.post_message(room, human, "task", "Write and review an introduction to a simulated proposal.")
    orch.handle_turn(room)

    assert (workspace("agent:marketing") / "client_introduction.md").is_file()
    assert api.get_room(room).pause.question == "Deliver this result?"


@pytest.mark.parametrize("review_passes", [True, False])
def test_fund_team_reviews_the_saved_revision_before_release(course_rooms, review_passes):
    human, turns = course_rooms
    room = "room_group_fund"
    initial = "# Simulated proposal\n\nRisk tolerance is high.\n"
    revised = "# Simulated proposal\n\nHigh risk tolerance is a simulation assumption.\n"
    feedback = "Label the risk tolerance as a simulation assumption."
    turns["Fund Manager"] = deque([{"type": "plan", "mode": "other", "summary": "Prepare and review a simulated proposal", "stages": [
        {"id": "proposal", "assignee": "agent:research", "goal": "Save the proposal", "kind": "work", "depends_on": []},
        {"id": "check", "assignee": "agent:risk", "goal": "Review the saved proposal", "kind": "review",
         "depends_on": ["proposal"], "revises": "proposal"},
        {"id": "explain", "assignee": "agent:marketing", "goal": "Write the client introduction for the reviewed proposal",
         "kind": "work", "depends_on": ["check"]},
    ]}])

    def save_revision(messages):
        assert feedback in messages[-1]["content"]
        return tool("write_file", path="proposal.md", content=revised)

    def read_proposal(content):
        def action(messages):
            root = workspace("agent:risk")
            candidates = [file for file in (root / "handoff").rglob("proposal.md")
                          if file.read_text(encoding="utf-8") == content]
            file, = candidates
            assert file.read_text(encoding="utf-8") == content
            path = file.relative_to(root).as_posix()
            assert path in messages[-1]["content"]
            return tool("read_file", path=path)
        return action

    turns["Investment Research Analyst"] = deque([
        tool("write_file", path="proposal.md", content=initial), reply("Saved the proposal."),
        reply("Saved the revision."), tool("write_file", path="proposal.md", content=initial),
        reply("Saved the revision again."), save_revision, reply("Saved the rewritten proposal."),
    ])
    turns["Risk Manager"] = deque([
        read_proposal(initial), review(False, feedback), read_proposal(revised),
        review(review_passes, "The assumption is labelled." if review_passes else "The proposal still needs evidence."),
    ])
    turns["Marketing Specialist"] = deque([
        tool("write_file", path="client_introduction.md", content="This is a simulated proposal."),
        reply("Saved the client introduction."),
    ])
    api.post_message(room, human, "task", "Prepare a simulated investment proposal for coursework.")
    orch.handle_turn(room)

    assert (workspace("agent:research") / "proposal.md").read_text(encoding="utf-8") == revised
    if review_passes:
        assert (workspace("agent:marketing") / "client_introduction.md").is_file()
        assert api.get_room(room).pause.question == "Deliver this result?"
    else:
        assert len(turns["Marketing Specialist"]) == 2
        assert api.get_room(room).status == "stopped"
        assert api.get_room(room).pause is None


@pytest.mark.parametrize("wait_for_verdict", [False, True])
def test_fund_proposal_uses_one_analyst_draft_and_hands_over_the_checked_copy(
    course_rooms, monkeypatch, wait_for_verdict,
):
    human, turns = course_rooms
    room = "room_group_fund"
    initial_path = "initial.md"
    path = "proposal.md"
    initial_opening = (
        "# Simulated allocation\n\nThe two sample weights are 60% and 45%.\n\n"
        + ("Initial simulation note. " * 350)
    )
    initial = (
        initial_opening[:3998] + "\n100,000 units in this illustrative line.\n"
        + initial_opening[3998:]
        + "\n\nThe provisional allocation assumptions follow this scenario.\n"
    )
    partial_revision = (
        "# Simulated allocation\n\nThe two sample weights are 60% and 40%. "
        "These weights and the horizon are simulation assumptions.\n"
    )
    revised = (
        "# Simulated allocation\n\nThe two sample weights are 60% and 40%. "
        "These weights and the horizon are simulation assumptions.\n\n"
        + ("Detailed simulation note. " * 315)
        + "\n\n## Client introduction\nThe example explains diversification. Live market figures were not verified.\n"
    )
    finding = "The weights must add up to 100% and the stated horizon must be labelled as an assumption."
    second_finding = "Add the requested plain-language introduction to the checked document."
    queries = []

    def search(query):
        queries.append(query)
        return "No usable search results."

    monkeypatch.setattr(newsroom_workflow.web_sources, "search", search)
    turns["Fund Manager"] = deque([{
        "type": "plan", "mode": "proposal", "summary": "Sample portfolio", "brief": "Prepare a written simulation.",
        "use_web_sources": True, "search_query": "sample fund methodology",
    }])

    def revise(messages):
        assert finding in messages[-1]["content"]
        assert "The two sample weights are 60% and 45%." in messages[-1]["content"]
        action = tool("write_file", path=path, content=partial_revision)
        return json.dumps(action).replace(r"\n", "\n")

    def add_introduction(messages):
        assert second_finding in messages[-1]["content"]
        assert "The two sample weights are 60% and 40%." in messages[-1]["content"]
        return tool("write_file", path=path, content=revised)

    research_queries = ["sample fund methodology"]
    if wait_for_verdict:
        research_queries += [f"sample source {index}" for index in range(newsroom_workflow.LIMITS[newsroom_workflow.DRAFT] - 4)]
    turns["Investment Research Analyst"] = deque([
        *[tool("search", query=query) for query in research_queries],
        tool("write_file", path=initial_path, content=initial),
        tool("write_file", path="alternate.md", content="# A second, inconsistent allocation"),
        reply("Saved the initial proposal."),
        reply("I have the risk findings."), revise, reply("Saved the corrected calculation."),
        add_introduction, reply("Saved the simulation and client introduction."),
    ])

    def inspect_current_and_review(filename, beginning, ending, verdict):
        def action(messages):
            evidence = messages[-1]["content"]
            assert filename in evidence
            assert beginning in evidence
            assert ending in evidence
            assert "alternate.md" not in evidence
            if filename == path:
                assert initial_path not in evidence
            else:
                assert "100,000 units in this illustrative line." in evidence
            assert "- read_file:" not in messages[0]["content"]
            return verdict
        return action

    final_review = inspect_current_and_review(
        path, "The two sample weights are 60% and 40%.", "The example explains diversification.",
        review(True, "The weights sum to 100% and the assumptions are clearly labelled."),
    )
    turns["Risk Manager"] = deque([
        inspect_current_and_review(
            initial_path, "The two sample weights are 60% and 45%.",
            "The provisional allocation assumptions follow this scenario.", review(False, finding),
        ),
        inspect_current_and_review(
            path, "The two sample weights are 60% and 40%.",
            "These weights and the horizon are simulation assumptions.", review(False, second_finding),
        ),
        *([reply("Reviewed the draft.")] * newsroom_workflow.CHECK_VERDICT_ATTEMPTS if wait_for_verdict else []),
        final_review,
    ])

    def explain(messages):
        assert "The two sample weights are 60% and 40%." in messages[-1]["content"]
        assert "The example explains diversification." in messages[-1]["content"]
        return reply("The checked copy includes the plain-language introduction.")

    turns["Marketing Specialist"] = deque([explain])
    api.post_message(room, human, "task", "Develop a simulated investment proposal and an introduction for coursework.")
    orch.handle_turn(room)

    if wait_for_verdict:
        pause = api.get_room(room).pause
        assert pause is not None
        assert pause.asked_by == "agent:risk"
        assert "retry to continue this risk review" in pause.question
        assert len(turns["Marketing Specialist"]) == 1
        api.resume_room(room, human.id, "retry")
        orch.handle_turn(room)
        [risk_task] = [task for task in api.list_tasks(room) if task.assignee == "agent:risk"]
        assert risk_task.id == pause.task_id

    assert queries == research_queries
    assert not (workspace("agent:research") / "alternate.md").is_file()
    assert all(not queue for queue in turns.values())
    assert api.get_room(room).pause.question == "Deliver this result?"
    tasks = api.list_tasks(room)
    parent, = [task for task in tasks if task.parent_id is None]
    assert len(tasks) == 4
    api.resume_room(room, human.id, "yes")
    orch.handle_turn(room)
    [saved] = [entry for records in delivery_manifest(room, parent.id)["artifacts"].values() for entry in records]
    assert saved["content"].replace("\r\n", "\n") == revised


def test_fund_team_keeps_ordinary_planning_for_other_requested_outputs(course_rooms):
    human, turns = course_rooms
    room = "room_group_fund"
    turns["Fund Manager"] = deque([
        {"type": "plan", "mode": "other"},
        {"type": "plan", "summary": "Prepare a slide deck", "stages": [
            {"id": "slides", "assignee": "agent:marketing", "goal": "Save the HTML slides",
             "kind": "work", "depends_on": []},
            {"id": "check", "assignee": "agent:risk", "goal": "Review the slide file",
             "kind": "review", "depends_on": ["slides"]},
        ]},
    ])
    turns["Marketing Specialist"] = deque([
        tool("write_file", path="slides.html", content="<section data-slide>Coursework slide</section>"),
        reply("Saved the slide deck."),
    ])
    turns["Risk Manager"] = deque([review(True, "The slide file matches the requested demonstration format.")])
    api.post_message(room, human, "task", "Prepare an HTML slide deck based on the existing proposal.")
    orch.handle_turn(room)

    assert (workspace("agent:marketing") / "slides.html").is_file()
    assert api.get_room(room).pause.question == "Deliver this result?"
    assert all(not queue for queue in turns.values())
