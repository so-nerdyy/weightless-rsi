"""Mutable task-solving planner (seed H_0 for AHE / AIDE² evolution)."""

from __future__ import annotations

from core.llm_client import LLMClient
from core.schemas import SkillBundle
from harness.tool_wrappers import check_syntax, extract_python_code, format_skill_context


def solve_task(
    task_id: str,
    task_prompt: str,
    starter_code: str,
    system_prompt: str,
    active_skills: list[SkillBundle],
    llm_client: LLMClient,
) -> str:
    """Generate a candidate Python solution for a single coding/agentic task."""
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
