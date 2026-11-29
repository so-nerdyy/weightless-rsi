"""Mutable task-solving planner supporting direct 1-shot and Layer-6 CoSPlay self-play."""

from __future__ import annotations

from core.llm_client import LLMClient
from core.schemas import RouteDecision, SkillBundle
from harness.tool_wrappers import check_syntax, extract_python_code, format_skill_context


def solve_task(
    task_id: str,
    task_prompt: str,
    starter_code: str,
    system_prompt: str,
    active_skills: list[SkillBundle],
    llm_client: LLMClient,
    route_decision: RouteDecision | None = None,
) -> str:
    """Generate a candidate Python solution for a single coding/agentic task."""
    if route_decision is not None and route_decision.mode == "cosplay":
        from core.search_router import run_cosplay

        code, _trace = run_cosplay(
            task_id=task_id,
            task_prompt=task_prompt,
            starter_code=starter_code,
            system_prompt=system_prompt,
            active_skills=active_skills,
            llm_client=llm_client,
            n_codes=route_decision.n_codes,
            n_tests=route_decision.n_tests,
            rounds=route_decision.rounds,
        )
        return code

    skill_block = format_skill_context(active_skills)
    sections = [
        f"## Task: {task_id}",
        task_prompt.strip(),
        "## Starter Code",
        f"```python\n{starter_code.strip()}\n```",
    ]
    if skill_block:
        sections.extend(["## Verified Active Skills", skill_block])

    user_prompt = "\n\n".join(sections)
    raw = llm_client.complete(system_prompt=system_prompt, user_prompt=user_prompt)
    code = extract_python_code(raw, fallback=starter_code)
    ok, _ = check_syntax(code)
    return code if ok else starter_code
