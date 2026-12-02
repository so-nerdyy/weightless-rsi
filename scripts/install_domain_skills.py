"""Seed domain-generalizable Layer-2 SKILL.md bundles (with zero-LLM M_0 preflight probes) into skills/."""

from __future__ import annotations

import json
from pathlib import Path

from core.preflight import check_skill, load_active_skills
from core.schemas import PreflightProbe, SkillProfile, utc_now_iso

DOMAIN_SKILLS = [
    {
        "skill_id": "scientific_numerical_rigor",
        "imports": ["numpy", "scipy", "math"],
        "skill_md": """# Skill: Scientific Computing & Numerical Rigor

When writing numerical, statistical, matrix, or plotting code:
1. Avoid dense $O(N^2)$ matrices for sparse graphs/grids; use `scipy.sparse.csr_matrix` or vectorized `numpy` ops.
2. Guard against floating-point pitfalls: check `math.isfinite`, use `float64` accumulators, avoid division by zero, and conserve invariants (e.g., probability mass for dangling nodes).
3. For plotting (`matplotlib`/`seaborn`), never call `plt.show()`; work headless (`Agg`), return the exact requested `(fig, ax)` or `Axes` object, and label/order categories deterministically.
4. Preserve exact DataFrame column names, index semantics, and dtypes specified in the docstring; copy inputs before in-place transforms.
""",
    },
    {
        "skill_id": "competitive_algo_io",
        "imports": ["sys", "collections", "heapq", "bisect"],
        "skill_md": """# Skill: Algorithmic Optimization & Fast I/O

When solving algorithmic or competitive programming tasks:
1. Check constraints first: for $N \\ge 10^5$, an $O(N^2)$ Python loop will time out. Choose $O(N)$ or $O(N \\log N)$ algorithms (monotonic stack/deque, prefix sums, Fenwick/segment tree, DP with binary search, union-find, Dijkstra/BFS).
2. For `stdin` scripts, read all input at once via `sys.stdin.buffer.read().split()` and collect output lines in a list before a single `sys.stdout.write("\\n".join(out) + "\\n")`.
3. Set `sys.setrecursionlimit(200000)` if using recursion, or prefer iterative DFS/BFS/DP to avoid stack overflow and Python call overhead.
4. Use exact integer arithmetic (`//`, `% MOD`) rather than floats for large integers ($> 2^{53}$), and verify minimal/boundary cases ($N=1$, all equal, strictly decreasing, negative values).
""",
    },
    {
        "skill_id": "verifier_parser_safety",
        "imports": ["re", "json", "ast"],
        "skill_md": """# Skill: Strict Parsers, State Machines & Verifiers

When building parsers, validators, state machines, or transactional stores:
1. Remember Python's `bool` subclasses `int`: always reject `isinstance(x, bool)` when validating integers or numbers.
2. Validate inputs and detect cycles/conflicts BEFORE mutating internal state (atomic commit/rollback semantics).
3. Never use `eval()` or `exec()` for expression parsing; implement a clean tokenizer + recursive-descent parser respecting exact operator precedence and quoting/escaping rules.
4. Distinguish `None` (SQL NULL / tombstone delete) from missing keys using a private sentinel object (`_TOMBSTONE = object()`).
""",
    },
    {
        "skill_id": "bigcode_library_contracts",
        "imports": ["os", "pathlib", "re", "csv"],
        "skill_md": """# Skill: Exact Library & API Contracts

When implementing multi-library Python functions (`task_func` / utility modules):
1. Match the exact function name, parameter names, default parameter values, return type, and exception types specified in the prompt.
2. Include ALL required `import` statements at the top of the final code block (never assume imports exist outside your block).
3. Handle empty inputs, missing files, whitespace/encoding (`utf-8`), and deterministic tie-breaking/sorting explicitly.
4. When using `random`, `numpy.random`, or `sklearn`, respect any `seed`/`random_state` parameter passed in; when creating files or dirs, use `os.makedirs(..., exist_ok=True)` and close file handles via context managers.
""",
    },
]


def install_domain_skills(repo_root: Path) -> dict[str, list[str]]:
    skills_root = repo_root / "skills"
    installed: list[str] = []
    failed: list[str] = []
    for entry in DOMAIN_SKILLS:
        sid = entry["skill_id"]
        sdir = skills_root / sid
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "SKILL.md").write_text(entry["skill_md"].strip() + "\n", encoding="utf-8")
        probes = [PreflightProbe(type="file_exists", target=f"skills/{sid}/SKILL.md")]
        for mod in entry["imports"]:
            probes.append(PreflightProbe(type="python_import", target=mod))
        prof = SkillProfile(
            skill_id=sid,
            version=1,
            status="active",
            created_git_sha="m4_domain_skills",
            last_verified_at=utc_now_iso(),
            preflight_probes=probes,
        )
        (sdir / "profile.json").write_text(prof.model_dump_json(indent=2) + "\n", encoding="utf-8")
        ok, errs = check_skill(sdir, repo_root)
        if ok:
            installed.append(sid)
        else:
            failed.append(f"{sid}: {errs}")
    active, stale = load_active_skills(skills_root, repo_root)
    return {"installed": installed, "failed": failed, "active": [s.skill_id for s in active], "stale": stale}


if __name__ == "__main__":
    print(json.dumps(install_domain_skills(Path.cwd()), indent=2))
