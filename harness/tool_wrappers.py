"""Mutable helper utilities for formatting prompts and extracting candidate code."""

from __future__ import annotations

import ast
import re
from typing import Iterable

from core.schemas import SkillBundle


def extract_python_code(raw_response: str, fallback: str = "") -> str:
    """Extract the first fenced python code block, or return raw text / fallback."""
    match = re.search(r"```python\s*\n(.*?)```", raw_response, flags=re.DOTALL)
    if match:
        return match.group(1).strip() + "\n"
    generic = re.search(r"```\s*\n(.*?)```", raw_response, flags=re.DOTALL)
    if generic:
        return generic.group(1).strip() + "\n"
    stripped = raw_response.strip()
    return (stripped + "\n") if stripped else fallback


def format_skill_context(active_skills: Iterable[SkillBundle]) -> str:
    """Format verified active SKILL.md entries for prompt injection."""
    chunks: list[str] = []
    for skill in active_skills:
        chunks.append(f"### Skill: {skill.skill_id} (v{skill.profile.version})\n{skill.skill_md.strip()}")
    return "\n\n".join(chunks)


def check_syntax(source: str) -> tuple[bool, str]:
    """Quick local syntax verification before submitting to Modal sandbox."""
    try:
        ast.parse(source)
        return True, "ok"
    except SyntaxError as exc:
        return False, f"SyntaxError line {exc.lineno}: {exc.msg}"
