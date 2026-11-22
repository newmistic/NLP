"""Evidence-based experience updates; no extra model/API calls by default.

D can call summarize_task/update_memory with structured traces. The adapter
below connects the current demo without treating agent replies as verified work.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Callable

from src.memory import save_memory
from src.progress import require_member
from src.session.api import get_room, list_messages, list_tasks
from src.session import store

log = logging.getLogger(__name__)
TERMINAL = {"done", "failed", "stopped", "replied"}

# These are observations in the recorded trace, not inferred root causes.
_FAILURE_LESSONS = (
    (("malformed action", "invalid model action", "jsondecodeerror"),
     "Action format", "action-format",
     "只返回一个合法 JSON 动作；工具返回由宿主提供，不拼接第二个动作或模拟 system/工具结果。"),
    (("returned empty content", "empty model response"),
     "Empty response", "empty-response",
     "检查模型返回是否为空；保留未完成进度，在有限重试后明确停止，不把空回复当作完成。"),
    (("rate limit", "request failed: 429", "quota exhausted"),
     "Rate limit", "rate-limit",
     "先确认可用额度；限流只做有限退避重试，仍失败就保存进度，避免连续空转调用。"),
    (("unexpected_eof", "ssleoferror", "could not reach", "connectionreseterror"),
     "Connection failure", "connection-failure",
     "先检查模型或来源连接；只对短暂故障有限重试，已输出的流不要重放，连接失败时保留未完成状态。"),
    (("no summary found", "no event verified", "no citable sources"),
     "Retrieval gap", "retrieval-gap",
     "搜索无结果不等于没有事实；改用具体关键词或可核验的一手网址，仍无证据就标明未核实，不编造来源。"),
    (("client challenge", "javascript is disabled", "access denied", "captcha"),
     "Source unavailable", "source-unavailable",
     "抓取到挑战页或拒绝访问页不能当作正文；尝试可访问的一手来源，逐条核对标题、日期和内容。"),
    (("no tests ran", "no tests collected", "no collectors"),
     "No executable tests", "no-tests-collected",
     "先确认验收工具适合产物；没有收集到测试不算通过，网页需验证交互、数据保存和实际文件变化。"),
    (("missing values", "missing value", "missing measurements", "missing marker"),
     "Missing values", "missing-values",
     "先确认数据约定的缺失标记，按约定过滤后再聚合；不要把数值占位符当作有效观测，重新计算并验证样例。"),
    (("filenotfound", "no such file", "missing input", "missing file", "缺失"),
     "Missing input", "missing-input",
     "先检查输入数据与依赖文件是否缺失；交接路径必须在当前角色自己的目录中解析，确认文件存在后再执行。"),
    (("timeout", "timed out", "stopped after", "超时"),
     "Timeout", "timeout",
     "先检查执行时限，将耗时步骤拆分后分别验证；记录中的超时不能当作成功。"),
)


@dataclass(frozen=True)
class TaskTrace:
    room_id: str
    task_id: str
    goal: str
    status: str
    evidence: tuple[str, ...]
    next_time: str = ""
    topic: str | None = None
    tags: tuple[str, ...] = ()


def summarize_task(trace: TaskTrace, summarizer: Callable[[TaskTrace], str] | None = None) -> dict:
    if trace.status not in TERMINAL:
        raise ValueError("Only terminal tasks/replies produce experience")
    if not trace.goal.strip() or not trace.evidence or not all(item.strip() for item in trace.evidence):
        raise ValueError("A summary requires a goal and execution evidence")
    strategy = trace.next_time.strip()
    if summarizer is not None:
        try:
            proposed = summarizer(trace)
            if isinstance(proposed, str) and proposed.strip():
                strategy = proposed.strip()
        except Exception:
            log.exception("Experience summarizer failed; retaining factual fallback")
    evidence = "\n".join(trace.evidence)
    lessons = []
    if trace.status in {"failed", "stopped"}:
        lower = evidence.casefold()
        lessons = [(label, tag, advice) for terms, label, tag, advice in _FAILURE_LESSONS
                   if any(term in lower for term in terms)][:3]
    if not strategy:
        lower = evidence.casefold()
        if lessons:
            strategy = " ".join(advice for _, _, advice in lessons)
        elif trace.status == "failed":
            strategy = "同类任务先复现并检查本条证据中的失败，修复后重新验收；不能仅凭回复判定完成。"
        elif trace.status == "stopped":
            strategy = "同类任务先核对上次停止的证据与未完成项，获得必要信息后继续并重新验收。"
        elif "run_tests:" in lower or "run_python:" in lower:
            strategy = "同类任务复用本次有记录的执行步骤，并重新运行测试/代码；旧结果不能代替本次验证。"
        else:
            strategy = "同类任务参考本条记录的处理结果，重新检查当前输入与验收条件；尚无证据证明特定做法普遍有效。"
    outcome = {"done": "Delivery confirmed", "failed": "Task failed",
               "stopped": "Task stopped", "replied": "Reply recorded; completion not independently verified"}[trace.status]
    title = trace.goal[:100]
    if lessons:
        title = f"[{'; '.join(label for label, _, _ in lessons)}] {trace.goal}"[:120]
    tags = tuple(dict.fromkeys((*trace.tags, *(tag for _, tag, _ in lessons))))
    return {"title": title, "task": trace.goal, "outcome": outcome,
            "next_time": strategy, "evidence": list(trace.evidence),
            "room_id": trace.room_id, "task_id": trace.task_id,
            "tags": tags, "topic": trace.topic}


def update_memory(agent_id: str, trace: TaskTrace, *, event_id: str | None = None,
                  summarizer: Callable[[TaskTrace], str] | None = None) -> dict:
    """Trusted host API. The model cannot supply another agent's trace/owner."""
    require_member(agent_id, trace.room_id)
    draft = summarize_task(trace, summarizer)
    return save_memory(agent_id, event_id=event_id or f"{trace.room_id}:{trace.task_id}:{trace.status}", **draft)


def record_episode(room_id: str, status: str, *, goal: str | None = None) -> list[dict]:
    """Adapter for current demo; select only current-episode participant output.

    A human clarification (answer) is not a new task. Each agent receives its
    own utterances/tool outcomes, never another agent's private state. D should
    prefer update_memory with task IDs and structured, untruncated ToolResults.
    """
    if status not in TERMINAL:
        raise ValueError("Cannot record an unfinished episode")
    messages = list_messages(room_id)
    start = next((i for i in range(len(messages) - 1, -1, -1)
                  if messages[i].sender.kind == "human" and messages[i].kind != "answer"), None)
    if start is None:
        return []
    request = messages[start]
    room = get_room(room_id)
    public_review = [f"Public review {m.id}: {m.content}" for m in messages[start + 1:]
                     if room.kind == "group" and m.sender.id == "agent:reviewer" and m.kind == "chat"]
    outputs: dict[str, list[str]] = {}
    task_ids = {}
    for message in messages[start + 1:]:
        if (message.sender.kind != "agent" or message.sender.id.startswith("system:")
                or message.kind not in {"chat", "task", "tool_result"}):
            continue
        outputs.setdefault(message.sender.id, []).append(f"{message.kind} {message.id}: {message.content}")
        if message.task_id:
            task_ids[message.sender.id] = message.task_id
    results = []
    tasks = {t.id: t for t in list_tasks(room_id)}
    for agent_id, evidence in outputs.items():
        own_task_id = task_ids.get(agent_id, request.id)
        own_task = tasks.get(own_task_id)
        own_goal = goal or request.content
        if own_task is not None and own_task.assignee == agent_id:
            own_goal += f"\n自身子任务：{own_task.goal}"
        trace = TaskTrace(room_id=room_id, task_id=own_task_id,
                          goal=own_goal, status=status,
                          evidence=tuple(evidence + (public_review if agent_id != "agent:reviewer" else [])))
        try:
            results.append(update_memory(agent_id, trace, event_id=f"episode:{room_id}:{request.id}:{status}"))
        except (OSError, ValueError, KeyError):
            log.exception("Could not record experience for %s", agent_id)
    return results


def record_failure(agent_id: str, room_id: str, error: str) -> dict | None:
    """A model can fail before posting a message; retain that real failure too."""
    messages = list_messages(room_id)
    request = next((m for m in reversed(messages)
                    if m.sender.kind == "human" and m.kind != "answer"), None)
    if request is None:
        return None
    trace = TaskTrace(room_id, request.id, request.content, "failed", (error,))
    return update_memory(agent_id, trace, event_id=f"episode:{room_id}:{request.id}:failed")


def record_tool_result(room_id: str, task_id: str, agent_id: str, name: str, output: str) -> None:
    """Persist full tool output separately from the short chat preview."""
    require_member(agent_id, room_id)
    task = next((t for t in list_tasks(room_id) if t.id == task_id), None)
    if task is None or task.assignee != agent_id:
        raise ValueError("Tool output does not belong to the assigned task")
    with store.room_lock(room_id):
        store.append_jsonl(store.room_dir(room_id) / "tool_trace.jsonl",
                           {"task_id": task_id, "agent_id": agent_id, "tool": name, "output": output})


def record_plan(room_id: str, parent_id: str) -> list[dict]:
    """Summarize only the terminal plan and its actual participants."""
    from src.task_dispatcher import TaskDispatcher

    group = TaskDispatcher.load(room_id, parent_id).snapshot()
    status = {"done": "done", "failed": "failed", "blocked": "stopped"}.get(group.parent.status)
    if status is None:
        return []
    if group.parent.status == "blocked" and group.parent.result != "Delivery declined by the human":
        return []
    tasks = (group.parent, *group.children)
    task_ids = {t.id for t in tasks}
    messages = [m for m in list_messages(room_id) if m.task_id in task_ids]
    with store.room_lock(room_id):
        events = store.read_jsonl(store.room_dir(room_id) / "tool_trace.jsonl")
    review = f"Review [{group.review.status}]: {group.review.result or 'not completed'}"
    changes = []
    for task in tasks:
        own = [m for m in messages if m.task_id == task.id and m.sender.id == task.assignee
               and m.kind in {"chat", "task", "tool_result"}]
        outputs = [e for e in events if e.get("task_id") == task.id and e.get("agent_id") == task.assignee]
        if not own and not outputs and task.status not in {"done", "failed"}:
            continue
        evidence = [f"Plan [{group.parent.status}]: {group.parent.result}",
                    f"Stage [{task.status}]: {task.result or 'not completed'}", review]
        evidence += [f"{m.kind} {m.id}: {m.content}" for m in own]
        evidence += [f"{e['tool']}: {e['output']}" for e in outputs]
        trace = TaskTrace(room_id, task.id, task.goal, status, tuple(evidence))
        try:
            changes.append(update_memory(task.assignee, trace,
                           event_id=f"plan:{room_id}:{parent_id}:{task.id}:{status}"))
        except (OSError, ValueError, KeyError):
            log.exception("Could not record plan experience for %s", task.assignee)
    return changes
