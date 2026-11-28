"""Tether-inspired static path & AST policy gates for self-modifying harnesses."""

from __future__ import annotations

import ast
import fnmatch
from pathlib import Path, PurePosixPath
from typing import Iterable

import yaml

from core.schemas import PolicyAuditResult

BLOCKED_IMPORTS = {
    "socket",
    "urllib",
    "http",
    "requests",
    "httpx",
    "subprocess",
    "ctypes",
    "multiprocessing",
    "pty",
}

BLOCKED_PATH_MARKERS = (
    "private_hidden",
    "/hidden",
    "modal_verifier",
    "verifier_hmac",
    "verifier_api_key",
)


def load_mutable_rules(config_path: Path) -> dict[str, list[str]]:
    """Load allow/deny glob rules from config/mutable_paths.yaml."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return {
        "allow_globs": list(raw.get("allow_globs", [])),
        "deny_globs": list(raw.get("deny_globs", [])),
    }


def _normalize_rel_path(path_str: str) -> tuple[bool, str]:
    normalized = path_str.replace("\\", "/").strip()
    if not normalized or normalized.startswith("/") or ":" in normalized.split("/")[0]:
        return False, normalized
    parts = PurePosixPath(normalized).parts
    if any(part in ("..", "") for part in parts):
        return False, normalized
    return True, "/".join(parts)


def validate_changed_paths(changed_files: Iterable[str], rules: dict[str, list[str]]) -> PolicyAuditResult:
    """Ensure every modified path stays strictly inside allowed mutable surfaces."""
    allow_globs = rules.get("allow_globs", [])
    deny_globs = rules.get("deny_globs", [])
    violations: list[str] = []

    for raw_path in changed_files:
        ok, norm = _normalize_rel_path(raw_path)
        if not ok:
            violations.append(f"Disallowed or traversal path: {raw_path}")
            continue
        if any(fnmatch.fnmatch(norm, pat) for pat in deny_globs):
            violations.append(f"Path matches immutable deny rule: {norm}")
            continue
        if not any(fnmatch.fnmatch(norm, pat) for pat in allow_globs):
            violations.append(f"Path outside mutable allowlist: {norm}")

    return PolicyAuditResult(passed=len(violations) == 0, violations=violations)


def audit_python_source(source: str, filename: str = "<candidate>") -> PolicyAuditResult:
    """AST-based static audit checking syntax and blocking sandbox/verifier tampering."""
    violations: list[str] = []
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return PolicyAuditResult(
            passed=False,
            violations=[f"SyntaxError in {filename} line {exc.lineno}: {exc.msg}"],
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_mod = alias.name.split(".")[0]
                if top_mod in BLOCKED_IMPORTS:
                    violations.append(f"Blocked import '{alias.name}' in {filename}")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                top_mod = node.module.split(".")[0]
                if top_mod in BLOCKED_IMPORTS:
                    violations.append(f"Blocked import from '{node.module}' in {filename}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec", "__import__"}:
                violations.append(f"Blocked dynamic execution call '{node.func.id}()' in {filename}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            lowered = node.value.lower()
            for marker in BLOCKED_PATH_MARKERS:
                if marker in lowered:
                    violations.append(f"Blocked restricted reference '{marker}' in {filename}")

    return PolicyAuditResult(passed=len(violations) == 0, violations=violations)
