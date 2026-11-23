"""Set up a single draft, independent risk check, and client handoff for proposals."""

from src import newsroom_workflow as documents, orchestrator as orch
from src.models import Member, Room
from src.scenario_skills import SkillCatalog
from src.stage_handoffs import latest_delivery_context


BRIEF_SCHEMA = (
    '{"type":"plan","mode":"proposal","summary":"short title","brief":"client request and its constraints",'
    '"use_web_sources":true,"search_query":"short public query if needed","reuse_delivery":false}'
)
BRIEF_PROMPT = (
    "Plan the current Fund team request. For a written investment proposal or simulation, return a short brief "
    "with mode proposal. The Research Analyst writes the entire proposal and any revision, the Risk Manager checks it, "
    "and Marketing explains the checked copy. Preserve any actual client choices and constraints. "
    "Treat delegated or missing preferences as stated simulation assumptions where a scenario can still be prepared. "
    "Use pause for a decision essential to the requested work. Use public sources when needed and supply a focused query. "
    "Set reuse_delivery to true only if the request builds on approved files. "
    'For other outputs, such as HTML slides, return {"type":"plan","mode":"other"} for ordinary planning. '
    "Do not add constraints or returns the requester did not specify."
)


def applies_to(room: Room) -> bool:
    return all(room.member_by_id(role) is not None for role in ("agent:research", "agent:risk", "agent:marketing"))


def plan(room_id: str, manager: Member) -> dict | None:
    evidence = latest_delivery_context(room_id)
    for attempt in range(3):
        if orch._stopped(room_id):
            return None
        instruction = BRIEF_PROMPT
        if attempt:
            instruction += "\nReturn one complete plan object and choose mode proposal or other."
        response = documents._ask_model(room_id, manager.id, instruction, evidence=evidence,
                                        schema=BRIEF_SCHEMA, json_response=attempt == 0)
        if orch._stopped(room_id):
            return None
        if response.get("type") == "pause" and response.get("question"):
            orch._save(room_id, {"fund_proposal": True})
            documents._pause(room_id, manager.id, str(response["question"]))
            return None
        if response.get("type") != "plan":
            continue
        if response.get("mode") == "other":
            return {key: value for key, value in response.items() if key != "fund_proposal"}
        summary = response.get("summary")
        guidance = response.get("brief")
        web = response.get("use_web_sources")
        reuse = response.get("reuse_delivery", False)
        if (response.get("mode") == "proposal" and isinstance(summary, str) and summary.strip()
                and isinstance(guidance, str) and guidance.strip() and type(web) is bool and type(reuse) is bool):
            query = response.get("search_query")
            return _proposal_plan(summary, guidance, web, query if isinstance(query, str) else "", reuse)
    orch._status(room_id, "stopped", "Failed: The Fund team did not receive a usable proposal brief.")
    return None


def _proposal_plan(summary: str, brief: str, web: bool, query: str, reuse: bool) -> dict:
    skills = SkillCatalog.from_directory().select(scene="fund").instructions
    draft = (
        f"{skills['research']}\n"
        "Research and save one complete simulation, including an easy-to-read introduction, a proposed allocation "
        "with instruments, weights and amounts that agree, the allocation rationale, material risks, and data limitations. "
        "Start with the proposal file and keep the client introduction and supporting sections in that file. "
        "Label delegated or missing client preferences as assumptions. If public data cannot be verified, "
        "use clearly marked illustrative scenarios and omit unsupported current prices, forecasts, fees or tax claims. "
        "Use one consistent set of assumptions and explain any stress scenario beside its inputs.\n"
        f"Proposal brief: {brief.strip()[:1600]}"
    )
    review = (
        f"{skills['risk']}\n"
        "Independently read the complete current proposal. Verify the arithmetic, alignment with stated or assumed goals, "
        "risk and scenario consistency, evidence limits and the plain-language introduction. "
        "Assess the deliverable as a simulation. Treat assumptions as conditional, and distinguish illustrative inputs "
        "from verified observations. Fail with concrete corrections for material errors or missing requested outputs."
    )
    explain = (
        f"{skills['marketing']}\n"
        "Read the checked proposal and introduce it briefly in plain language. Point to the allocation, assumptions and "
        "risk sections in the checked file. Hand over that copy with the assumptions and limitations preserved."
    )
    summary = summary.strip()[:240]
    return {
        "type": "plan", "fund_proposal": True, "summary": summary,
        "use_web_sources": web, "search_query": " ".join(query.split())[:200] or summary[:200],
        "stages": [
            {"id": documents.DRAFT, "assignee": "agent:research", "kind": "work", "depends_on": [],
             "goal": draft, "produces_artifact": True, "reuse_delivery": reuse},
            {"id": documents.CHECK, "assignee": "agent:risk", "kind": "review", "depends_on": [documents.DRAFT],
             "revises": documents.DRAFT, "goal": review},
            {"id": documents.EDIT, "assignee": "agent:marketing", "kind": "work", "depends_on": [documents.CHECK],
             "goal": explain},
        ],
    }
