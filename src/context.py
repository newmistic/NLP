"""把身份、最近发言和经验拼成一次模型请求。"""

from __future__ import annotations

from src.agents import load_profile
from src.memory import format_lessons
from src.session.api import list_recent


def build(agent_id: str, room_id: str, instruction: str) -> list[dict[str, str]]:
    profile = load_profile(agent_id)
    transcript = "\n".join(
        f"{message.sender.name}: {message.content}"
        for message in list_recent(room_id, 12)
    )
    tool_text = "、".join(profile.tools) if profile.tools else "无"
    system = f"""你是 {profile.name}。
{profile.body}

简介：{profile.summary}
可用工具：{tool_text}
工作目录只属于你。不要访问别人的目录。
删除文件和 git push 不能直接执行，必须先向人请求许可。

以前的经验：
{format_lessons(agent_id)}

只输出一个 JSON 对象，不要加解释。格式是下面其中一种：
{{"type":"reply","content":"给页面上的人看的英文"}}
{{"type":"tool","name":"工具名","args":{{}}}}
{{"type":"pause","question":"要问人的英文问题"}}
{{"type":"plan","summary":"英文拆分说明","research":"交给 Researcher 的英文任务","code":"交给 Coder 的英文任务"}}
{{"type":"review","passed":true,"content":"英文验证结论"}}
给人看的 content 和 question 用英文。
"""
    user = f"{instruction}\n\n最近的发言：\n{transcript or '没有'}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
