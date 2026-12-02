"""Mutable helper utilities for formatting prompts, routing skills, and extracting candidate code."""

from __future__ import annotations

import ast
import re
from typing import Iterable

from core.schemas import SkillBundle

_WORD_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{2,}")


def extract_python_code(raw_response: str, fallback: str = "") -> str:
    """Extract the LAST syntactically valid fenced Python block (ideal for reasoning models).

    Falls back to the last fenced block, then raw stripped text, then `fallback`.
    """
    py_blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", raw_response, flags=re.DOTALL | re.IGNORECASE)
    gen_blocks = re.findall(r"```\s*\n(.*?)```", raw_response, flags=re.DOTALL)

    # Prefer the LAST syntactically valid python block (reasoning models often show examples before final code)
    for block in reversed(py_blocks):
        cand = block.strip()
        if cand:
            ok, _ = check_syntax(cand)
            if ok:
                return cand + "\n"

    for block in reversed(gen_blocks):
        cand = block.strip()
        if cand:
            ok, _ = check_syntax(cand)
            if ok:
                return cand + "\n"

    if py_blocks:
        return py_blocks[-1].strip() + "\n"
    if gen_blocks:
        return gen_blocks[-1].strip() + "\n"

    # Handle truncated unclosed ```python fence
    if "```python" in raw_response:
        tail = raw_response.rsplit("```python", 1)[1].strip()
        if tail:
            return tail + "\n"

    stripped = raw_response.strip()
    return (stripped + "\n") if stripped else fallback


def route_skills(
    task_prompt: str,
    active_skills: Iterable[SkillBundle],
    category: str = "",
    top_k: int = 2,
    min_overlap: float = 0.08,
) -> list[SkillBundle]:
    """Task-aware Layer-2 skill router (prevents context bloat and negative transfer across domains)."""
    skills = list(active_skills)
    if not skills or top_k <= 0:
        return []

    query_tokens = {t.lower() for t in _WORD_RE.findall(f"{category} {task_prompt}")}
    if not query_tokens:
        return skills[:top_k]

    scored: list[tuple[float, SkillBundle]] = []
    for sk in skills:
        skill_text = f"{sk.skill_id.replace('_', ' ')} {sk.skill_md}"
        skill_tokens = {t.lower() for t in _WORD_RE.findall(skill_text)}
        if not skill_tokens:
            continue
        inter = query_tokens & skill_tokens
        # Weighted overlap normalized by skill size (rewards focused, relevant skills)
        score = len(inter) / max(1.0, (len(skill_tokens) ** 0.5) * 4.0)
        # Category keyword boost
        cat_low = category.lower()
        sid_low = sk.skill_id.lower()
        if any(tok in sid_low for tok in cat_low.split("_") if len(tok) >= 3):
            score += 0.25
        if score >= min_overlap:
            scored.append((score, sk))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [sk for _, sk in scored[:top_k]]


def format_skill_context(active_skills: Iterable[SkillBundle]) -> str:
    """Format verified active SKILL.md entries for prompt injection."""
    chunks: list[str] = []
    for skill in active_skills:
        chunks.append(f"### Skill: {skill.skill_id} (v{skill.profile.version})\n{skill.skill_md.strip()}")
    return "\n\n".join(chunks)


def check_syntax(source: str) -> tuple[bool, str]:
    """Quick local syntax verification before submitting to sandbox."""
    try:
        ast.parse(source)
        return True, "ok"
    except SyntaxError as exc:
        return False, f"SyntaxError line {exc.lineno}: {exc.msg}"
