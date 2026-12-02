"""Layer 5/2 Read-Only Environment & Starter-Contract Introspector (zero-LLM, zero-cheating).

Inspects installed versions and `inspect.signature` of symbols imported in `starter_code`, plus extracts
module-level constants that must be preserved verbatim. Works identically on A100, Colab Pro L4, Kaggle, and Modal.
"""

from __future__ import annotations

import ast
import importlib
import inspect
from typing import Any


def extract_starter_contract(starter_code: str) -> dict[str, Any]:
    """Parse starter_code via AST to extract required module constants, imports, and function signatures."""
    if not starter_code.strip():
        return {"constants": [], "imports": [], "functions": []}
    try:
        tree = ast.parse(starter_code)
    except SyntaxError:
        return {"constants": [], "imports": [], "functions": []}

    constants: list[str] = []
    imports: list[tuple[str, str | None]] = []
    functions: list[str] = []

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id.isupper():
                    seg = ast.get_source_segment(starter_code, node)
                    constants.append(seg.strip() if seg else tgt.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((alias.name, None))
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                imports.append((node.module, alias.name))
        elif isinstance(node, ast.FunctionDef):
            args = [a.arg for a in node.args.args]
            functions.append(f"def {node.name}({', '.join(args)})")

    return {"constants": constants, "imports": imports, "functions": functions}


def probe_starter_environment(starter_code: str, libs: list[str] | None = None) -> str:
    """Return a compact, grounded summary of installed library versions, imported symbol signatures, and starter constants."""
    contract = extract_starter_contract(starter_code)
    lines: list[str] = []

    if contract["constants"]:
        lines.append("Preserve these starter module constants verbatim:")
        for c in contract["constants"][:8]:
            lines.append(f"  - `{c}`")

    seen_vers: dict[str, str] = {}
    for mod_name in list(libs or []) + [m for m, _ in contract["imports"]]:
        top = mod_name.split(".")[0]
        if top in seen_vers or top in {"os", "sys", "re", "json", "math", "time", "csv", "typing", "collections", "itertools", "functools", "pathlib", "random", "datetime"}:
            continue
        try:
            mod = importlib.import_module(top)
            ver = getattr(mod, "__version__", None)
            if ver:
                seen_vers[top] = str(ver)
        except Exception:
            pass

    if seen_vers:
        ver_str = ", ".join(f"{k}=={v}" for k, v in sorted(seen_vers.items()))
        lines.append(f"Installed library versions: {ver_str}")

    sig_lines: list[str] = []
    for mod_name, sym in contract["imports"][:8]:
        if sym is None or sym == "*":
            continue
        try:
            mod = importlib.import_module(mod_name)
            obj = getattr(mod, sym, None)
            if callable(obj):
                sig = str(inspect.signature(obj))
                if len(sig) <= 120:
                    sig_lines.append(f"  - `{mod_name}.{sym}{sig}`")
        except Exception:
            continue
    if sig_lines:
        lines.append("Verified callable signatures from starter imports:")
        lines.extend(sig_lines[:6])

    return "\n".join(lines)


def check_starter_constants_preserved(starter_code: str, candidate_code: str) -> list[str]:
    """Deterministic AST check ensuring uppercase module constants from starter_code weren't dropped."""
    if not starter_code.strip() or not candidate_code.strip():
        return []
    try:
        s_tree = ast.parse(starter_code)
        c_tree = ast.parse(candidate_code)
    except SyntaxError:
        return []

    req_consts = {
        tgt.id
        for node in s_tree.body
        if isinstance(node, ast.Assign)
        for tgt in node.targets
        if isinstance(tgt, ast.Name) and tgt.id.isupper()
    }
    if not req_consts:
        return []

    present = {
        tgt.id
        for node in c_tree.body
        if isinstance(node, ast.Assign)
        for tgt in node.targets
        if isinstance(tgt, ast.Name)
    }
    return sorted(req_consts - present)
