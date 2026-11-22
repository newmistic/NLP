"""Offline boundaries for exercising the real orchestrator and session API.

Only storage, model responses, profiles, context, tools, and memory are replaced.
The production TaskDispatcher, orchestrator, models, and supplied session API run.
No fake application modules are written into src/ or left in sys.modules.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import threading
import types
from collections import defaultdict, deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src import models
from src import task_dispatcher


class OfflineRuntime:
    def __init__(self, root: Path):
        self.root = root
        self.rooms = {}
        self.messages = defaultdict(list)
        self.tasks = defaultdict(list)
        self.locks = defaultdict(threading.RLock)
        self.responses = defaultdict(deque)
        self.calls = []
        self.tool_calls = []
        self.lessons = []
        self.experiences = []
        self.counter = 0

    def __enter__(self):
        names = ("src.session", "src.session.store", "src.session.api", "src.agents",
                 "src.context", "src.llm", "src.memory", "src.tools",
                 "src.evolution", "src.progress", "src.sandbox", "src.materials")
        modules = {name: types.ModuleType(name) for name in names}
        modules["src.session"].__path__ = []
        modules["src.session"].store = store = modules["src.session.store"]
        store.room_lock = lambda rid: self.locks[rid]
        store.load_room = lambda rid: copy.deepcopy(self.rooms.get(rid))
        store.save_room = lambda room: self.rooms.__setitem__(room.id, copy.deepcopy(room))
        store.load_messages = lambda rid: copy.deepcopy(self.messages[rid])
        store.save_messages = lambda rid, msgs: self.messages.__setitem__(rid, copy.deepcopy(msgs))
        store.append_message = lambda msg: self.messages[msg.room_id].append(copy.deepcopy(msg))
        store.load_tasks = lambda rid: copy.deepcopy(self.tasks[rid])
        store.save_tasks = lambda rid, tasks: self.tasks.__setitem__(rid, copy.deepcopy(tasks))
        store.data_root = lambda: self.root / "rooms"
        agent_ids = [agent["id"] for agent in models.AGENTS]
        modules["src.agents"].FOLDERS = {aid: aid.split(":")[1] for aid in agent_ids}
        modules["src.agents"].load_profile = lambda aid: SimpleNamespace(
            tools=("write_file", "read_file", "delete_file", "git_push", "run_python"),
            summary=f"Role {aid}",
        )
        modules["src.context"].build = lambda aid, rid, instruction, **kw: [
            {"role": "system", "content": aid},
            {"role": "user", "content": instruction + kw.get("observations", "")},
        ]
        modules["src.context"].read_material = lambda aid, rid, ref: "Historical material"
        class FakeMaterialCache:
            def __init__(self, *args, **kwargs):
                pass

            def snapshot(self):
                return {}

            def fetch(self, ref, prompt):
                return "Historical material"

        modules["src.materials"].MaterialCache = FakeMaterialCache
        modules["src.progress"].sync_progress = lambda rid: None
        modules["src.sandbox"].SandboxError = type("SandboxError", (Exception,), {})
        modules["src.evolution"].record_plan = self.record_plan
        modules["src.evolution"].record_episode = lambda *a, **kw: None
        modules["src.evolution"].record_failure = lambda *a, **kw: None
        modules["src.evolution"].record_tool_result = lambda *a, **kw: None
        self.LLMError = type("LLMError", (RuntimeError,), {})
        modules["src.llm"].LLMError = self.LLMError
        modules["src.llm"].iter_content = self.iter_content
        modules["src.memory"].add_lesson = lambda aid, **kw: self.lessons.append((aid, kw))
        modules["src.tools"].GATED = {"delete_file", "git_push"}
        modules["src.tools"].run = self.run_tool
        modules["src.tools"].run_execution = self.run_execution
        self.module_patch = patch.dict(sys.modules, modules)
        self.module_patch.start()
        # The real dispatcher lazily imports src.session.api. Keep the package
        # attribute scoped too, so running these tests cannot replace team code.
        import src
        self.parent_patch = patch.object(src, "session", modules["src.session"], create=True)
        self.parent_patch.start()
        api_path = Path(__file__).resolve().parents[2] / "src" / "session" / "api.py"
        self.api = modules["src.session.api"]
        exec(compile(api_path.read_bytes(), str(api_path), "exec"), self.api.__dict__)
        # Use deterministic ids in tests; leave production id generation intact.
        self.api.new_id = self.new_id
        modules["src.session"].api = self.api
        self.orch = self.reload_orchestrator()
        self.human = models.Member("human:test", "human", "Test")
        self.api.ensure_default_rooms(self.human)
        return self

    def __exit__(self, *exc):
        self.parent_patch.stop()
        self.module_patch.stop()

    def new_id(self, prefix):
        self.counter += 1
        return f"{prefix}_{self.counter:04x}"

    def reload_orchestrator(self):
        source = Path(__file__).resolve().parents[2] / "src" / "orchestrator.py"
        spec = importlib.util.spec_from_file_location("d_orchestrator_under_test", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.orch = module
        return module

    def queue(self, agent, *actions):
        aid = agent if agent.startswith("agent:") else f"agent:{agent}"
        self.responses[aid].extend(actions)

    def iter_content(self, messages, stop=None, *, json_response=False):
        aid = messages[0]["content"].splitlines()[0]
        instruction = messages[-1]["content"]
        statuses = {task.assignee: task.status for task in self.api.list_tasks("room_group")}
        self.calls.append((aid, instruction, statuses))
        if not self.responses[aid]:
            raise AssertionError(f"Unexpected model call for {aid}: {instruction}")
        action = self.responses[aid].popleft()
        if isinstance(action, Exception):
            raise action
        if callable(action):
            action = action()
        raw = action if isinstance(action, str) else json.dumps(action)
        # Split JSON mid-string to exercise production streaming and draft updates.
        cut = max(1, len(raw) // 2)
        yield raw[:cut]
        if stop is None or not stop():
            yield raw[cut:]

    def run_tool(self, agent, name, args, approved=False):
        self.tool_calls.append((agent, name, args, approved))
        if name == "list_files":
            return "hello.py"
        if name == "read_file":
            return "print('Hello')"
        return "Tool completed"

    def run_execution(self, agent, name, args):
        output = self.run_tool(agent, name, args)
        return SimpleNamespace(ok=True, exit_code=0, output=output, status="passed")

    def record_plan(self, room_id, parent_id):
        group = task_dispatcher.TaskDispatcher.load(room_id, parent_id, backend=self.api).snapshot()
        event = (room_id, parent_id, group.parent.status)
        if event in self.experiences:
            return
        self.experiences.append(event)
        if group.parent.status == "done":
            self.lessons.extend((task.assignee, {"task_id": task.id})
                                for task in (group.parent, *group.children))

    def send(self, text="Write hello.py that prints Hello", room="room_group"):
        self.api.post_message(room, self.human, "chat", text)
        self.orch.handle_turn(room)

    def answer(self, text="yes", room="room_group"):
        self.api.resume_room(room, self.human.id, text)
        self.orch.handle_turn(room)

    def group(self):
        tasks = self.api.list_tasks("room_group")
        parent = next(task for task in reversed(tasks) if task.parent_id is None)
        return task_dispatcher.TaskDispatcher.load("room_group", parent.id, backend=self.api).snapshot()
