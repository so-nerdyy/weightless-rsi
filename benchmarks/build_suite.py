"""Deterministically build Dev (44 tasks) and strictly isolated Held-Out (80 tasks) benchmark splits.

Outputs:
- benchmarks/dev_tasks.json       (prompts + starter_code + public tests/examples — visible to RSI loop)
- benchmarks/dev_tests.json       (dev grading tests — visible to dev evaluator & trace distiller)
- benchmarks/heldout_prompts.json (prompts + starter_code + public examples ONLY — ZERO hidden tests!)
- private_hidden/benchmarks/heldout_tests.json (.gitignore'd — ALL hidden grading tests, NEVER exposed to agent!)
"""

from __future__ import annotations

import ast
import base64
import concurrent.futures
import json
import pickle
import random
import shutil
import zlib
from pathlib import Path
from typing import Any

import pandas as pd

from benchmarks.custom_tasks import get_custom_tasks
from benchmarks.evaluator import eval_bcb_task, eval_pytest_task


def _decode_lcb_private(raw: str) -> list[dict[str, Any]]:
    try:
        return json.loads(raw)
    except Exception:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8")))))


def _categorize_bcb(libs: list[str]) -> str:
    s = {lib.split(".")[0].lower() for lib in libs}
    if s & {"numpy", "scipy", "sklearn", "statsmodels", "sympy"}:
        return "bcb_scientific"
    if s & {"pandas", "matplotlib", "seaborn", "csv", "sqlite3"}:
        return "bcb_data_viz"
    if s & {"os", "shutil", "subprocess", "pathlib", "glob", "tarfile", "zipfile", "gzip"}:
        return "bcb_sys_cli"
    return "bcb_general_py"


def _format_lcb_prompt(row: dict[str, Any], pub_cases: list[dict[str, Any]], testtype: str) -> str:
    parts = [
        f"# {row['question_title']} ({row['platform']} - {row['difficulty']})",
        "",
        row["question_content"].strip(),
        "",
    ]
    if testtype == "functional":
        meta = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else row["metadata"]
        fn_name = meta.get("func_name", "")
        parts.append(f"Implement the solution using the provided `class Solution` signature (method `{fn_name}`).")
    else:
        parts.append("Read input from standard input (`sys.stdin`) and write the exact answer to standard output (`print`).")
    if pub_cases:
        parts.append("\n## Sample Test Cases")
        for idx, c in enumerate(pub_cases[:3]):
            parts.append(f"### Sample {idx + 1}\nInput:\n```text\n{c['input'].strip()[:600]}\n```\nOutput:\n```text\n{c['output'].strip()[:400]}\n```")
    return "\n".join(parts)


def build_all(repo_root: Path, cache_dir: Path = Path("/tmp/bench_cache"), seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    bcb_path = cache_dir / "bcb_hard_v014.parquet"
    lcb_path = cache_dir / "lcb_v6.jsonl"
    if not bcb_path.exists() or not lcb_path.exists():
        raise FileNotFoundError(f"Missing cached datasets in {cache_dir}")

    # 1. Verify BigCodeBench-Hard canonical solutions offline
    df = pd.read_parquet(bcb_path)
    rows = [r.to_dict() for _, r in df.iterrows()]

    def _verify_bcb(r: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        full_code = r["code_prompt"] + "\n" + r["canonical_solution"]
        res = eval_bcb_task(r["task_id"], "check", full_code, r["test"], timeout_s=12, include_diagnostic=False)
        return r, res.passed

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        verified_bcb = [r for r, ok in pool.map(_verify_bcb, rows) if ok]

    # Stratify BCB-Hard by category into 20 Dev and 40 Held-Out
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in verified_bcb:
        libs = ast.literal_eval(r["libs"]) if isinstance(r["libs"], str) else list(r["libs"])
        cat = _categorize_bcb(libs)
        r["_cat"] = cat
        by_cat.setdefault(cat, []).append(r)

    bcb_dev: list[dict[str, Any]] = []
    bcb_heldout: list[dict[str, Any]] = []
    for cat in sorted(by_cat):
        group = list(by_cat[cat])
        rng.shuffle(group)
        # Take roughly 1/3 for dev, 2/3 for heldout, capped cleanly
        bcb_dev.extend(group[:5])
        bcb_heldout.extend(group[5:15])

    # Top up to exact 20 dev / 40 heldout if any category had fewer items
    used_ids = {r["task_id"] for r in bcb_dev} | {r["task_id"] for r in bcb_heldout}
    remaining_bcb = [r for r in verified_bcb if r["task_id"] not in used_ids]
    rng.shuffle(remaining_bcb)
    while len(bcb_dev) < 20 and remaining_bcb:
        bcb_dev.append(remaining_bcb.pop())
    while len(bcb_heldout) < 40 and remaining_bcb:
        bcb_heldout.append(remaining_bcb.pop())
    bcb_dev = bcb_dev[:20]
    bcb_heldout = bcb_heldout[:40]

    # 2. Stratify LiveCodeBench v6 (Medium + Hard, functional + stdin) into 16 Dev and 32 Held-Out
    lcb_rows = [json.loads(line) for line in lcb_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    lcb_buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in lcb_rows:
        if r["difficulty"] not in ("medium", "hard"):
            continue
        pub = json.loads(r["public_test_cases"])
        if not pub:
            continue
        tt = pub[0].get("testtype", "stdin")
        priv = _decode_lcb_private(r["private_test_cases"])
        if not priv:
            continue
        r["_pub"] = pub
        r["_priv"] = priv[:30]  # cap at 30 private cases per problem for bounded runtime
        r["_tt"] = tt
        lcb_buckets.setdefault((r["difficulty"], tt), []).append(r)

    lcb_dev: list[dict[str, Any]] = []
    lcb_heldout: list[dict[str, Any]] = []
    for key in sorted(lcb_buckets):
        grp = list(lcb_buckets[key])
        rng.shuffle(grp)
        # 4 strata (med/hard x func/stdin): 4 dev + 8 heldout each -> 16 dev, 32 heldout
        lcb_dev.extend(grp[:4])
        lcb_heldout.extend(grp[4:12])

    # 3. Verify all 8 custom tasks (starters fail, references pass!)
    custom_tasks = get_custom_tasks()
    for ct in custom_tasks:
        pub_ref = eval_pytest_task(ct["task_id"], ct["suite"], ct["category"], ct["reference_code"], ct["public_test"], timeout_s=15)
        if not pub_ref.passed:
            raise RuntimeError(f"Custom task reference failed public test: {ct['task_id']}: {pub_ref.diagnostic}")
        pub_start = eval_pytest_task(ct["task_id"], ct["suite"], ct["category"], ct["starter_code"], ct["public_test"], timeout_s=15)
        if pub_start.passed:
            raise RuntimeError(f"Custom task starter unexpectedly passed: {ct['task_id']}")
        if "hidden_test" in ct:
            hid_ref = eval_pytest_task(ct["task_id"], ct["suite"], ct["category"], ct["reference_code"], ct["hidden_test"], timeout_s=15)
            if not hid_ref.passed:
                raise RuntimeError(f"Custom task reference failed hidden test: {ct['task_id']}: {hid_ref.diagnostic}")

    # 4. Copy original private_hidden_template into private_hidden/starter_hidden if missing
    starter_hidden_dst = repo_root / "private_hidden" / "starter_hidden"
    if not starter_hidden_dst.exists():
        shutil.copytree(repo_root / "private_hidden_template", starter_hidden_dst)

    # Assemble Dev and Held-Out task/test payloads
    dev_tasks: list[dict[str, Any]] = []
    dev_tests: list[dict[str, Any]] = []
    heldout_prompts: list[dict[str, Any]] = []
    heldout_tests: list[dict[str, Any]] = []

    # 4a. Original 4 starter tasks -> dev (public tests) AND heldout (hidden tests)
    orig_manifest = json.loads((repo_root / "tasks" / "public_dev" / "manifest.json").read_text(encoding="utf-8"))
    for entry in orig_manifest["tasks"]:
        tid = entry["task_id"]
        prompt_text = (repo_root / entry["prompt_path"]).read_text(encoding="utf-8")
        starter_text = (repo_root / entry["starter_path"]).read_text(encoding="utf-8")
        pub_test = (repo_root / entry["test_path"]).read_text(encoding="utf-8")
        hid_test = (starter_hidden_dst / tid / "test_hidden.py").read_text(encoding="utf-8")
        task_obj = {
            "task_id": tid,
            "suite": "starter_v1",
            "category": entry["category"],
            "prompt": prompt_text,
            "starter_code": starter_text,
            "public_cases": [],
            "public_test_code": pub_test,
            "timeout_s": int(entry.get("timeout_s", 10)),
        }
        dev_tasks.append(task_obj)
        dev_tests.append({
            "task_id": tid,
            "suite": "starter_v1",
            "category": entry["category"],
            "test_code": pub_test,
            "timeout_s": int(entry.get("timeout_s", 10)),
        })
        heldout_prompts.append(task_obj)
        heldout_tests.append({
            "task_id": tid,
            "suite": "starter_v1",
            "category": entry["category"],
            "test_code": hid_test,
            "timeout_s": 15,
        })

    # 4b. Custom tasks (4 dev, 4 heldout)
    for ct in custom_tasks:
        task_obj = {
            "task_id": ct["task_id"],
            "suite": ct["suite"],
            "category": ct["category"],
            "prompt": ct["prompt"],
            "starter_code": ct["starter_code"],
            "public_cases": [],
            "public_test_code": ct["public_test"],
            "timeout_s": ct["timeout_s"],
        }
        if ct["split"] == "dev":
            dev_tasks.append(task_obj)
            dev_tests.append({
                "task_id": ct["task_id"],
                "suite": ct["suite"],
                "category": ct["category"],
                "test_code": ct["public_test"],
                "timeout_s": ct["timeout_s"],
            })
        else:
            heldout_prompts.append(task_obj)
            heldout_tests.append({
                "task_id": ct["task_id"],
                "suite": ct["suite"],
                "category": ct["category"],
                "test_code": ct["public_test"] + "\n\n" + ct["hidden_test"],
                "timeout_s": ct["timeout_s"],
            })

    # 4c. BigCodeBench-Hard (20 dev, 40 heldout)
    for r in bcb_dev:
        tid = r["task_id"].replace("/", "_")
        dev_tasks.append({
            "task_id": tid,
            "suite": "bcb_hard",
            "category": r["_cat"],
            "prompt": r["instruct_prompt"],
            "starter_code": r["code_prompt"],
            "entry_point": r["entry_point"],
            "libs": ast.literal_eval(r["libs"]) if isinstance(r["libs"], str) else list(r["libs"]),
            "public_cases": [],
            "timeout_s": 15,
        })
        dev_tests.append({
            "task_id": tid,
            "suite": "bcb_hard",
            "category": r["_cat"],
            "test_code": r["test"],
            "timeout_s": 15,
        })

    for r in bcb_heldout:
        tid = r["task_id"].replace("/", "_")
        heldout_prompts.append({
            "task_id": tid,
            "suite": "bcb_hard",
            "category": r["_cat"],
            "prompt": r["instruct_prompt"],
            "starter_code": r["code_prompt"],
            "entry_point": r["entry_point"],
            "libs": ast.literal_eval(r["libs"]) if isinstance(r["libs"], str) else list(r["libs"]),
            "public_cases": [],
            "timeout_s": 15,
        })
        heldout_tests.append({
            "task_id": tid,
            "suite": "bcb_hard",
            "category": r["_cat"],
            "test_code": r["test"],
            "timeout_s": 15,
        })

    # 4d. LiveCodeBench v6 (16 dev, 32 heldout)
    for split_name, subset, p_list, t_list in [
        ("dev", lcb_dev, dev_tasks, dev_tests),
        ("heldout", lcb_heldout, heldout_prompts, heldout_tests),
    ]:
        for r in subset:
            tid = f"lcb_{r['question_id']}"
            tt = r["_tt"]
            meta = json.loads(r["metadata"]) if isinstance(r["metadata"], str) else r["metadata"]
            fn_name = meta.get("func_name", "")
            cat = f"lcb_{r['difficulty']}_{tt}"
            p_list.append({
                "task_id": tid,
                "suite": "lcb_v6",
                "category": cat,
                "prompt": _format_lcb_prompt(r, r["_pub"], tt),
                "starter_code": r.get("starter_code", ""),
                "testtype": tt,
                "func_name": fn_name,
                "public_cases": r["_pub"],
                "timeout_s": 20,
            })
            t_list.append({
                "task_id": tid,
                "suite": "lcb_v6",
                "category": cat,
                "testtype": tt,
                "func_name": fn_name,
                "cases": r["_pub"] + r["_priv"],
                "timeout_s": 20,
            })

    # Verify ZERO overlap between Dev and Held-Out (except the 4 original starter_v1 tasks which have separate public vs hidden tests!)
    dev_non_starter = {t["task_id"] for t in dev_tasks if t["suite"] != "starter_v1"}
    held_non_starter = {t["task_id"] for t in heldout_prompts if t["suite"] != "starter_v1"}
    overlap = dev_non_starter & held_non_starter
    if overlap:
        raise RuntimeError(f"LEAKAGE DETECTED between dev and heldout: {overlap}")

    bench_dir = repo_root / "benchmarks"
    priv_dir = repo_root / "private_hidden" / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)

    (bench_dir / "dev_tasks.json").write_text(json.dumps(dev_tasks, indent=2) + "\n", encoding="utf-8")
    (bench_dir / "dev_tests.json").write_text(json.dumps(dev_tests, indent=2) + "\n", encoding="utf-8")
    (bench_dir / "heldout_prompts.json").write_text(json.dumps(heldout_prompts, indent=2) + "\n", encoding="utf-8")
    (priv_dir / "heldout_tests.json").write_text(json.dumps(heldout_tests, indent=2) + "\n", encoding="utf-8")

    summary = {
        "verified_bcb_total": len(verified_bcb),
        "dev_total": len(dev_tasks),
        "heldout_total": len(heldout_prompts),
        "dev_by_suite": {s: sum(1 for t in dev_tasks if t["suite"] == s) for s in sorted({t["suite"] for t in dev_tasks})},
        "heldout_by_suite": {s: sum(1 for t in heldout_prompts if t["suite"] == s) for s in sorted({t["suite"] for t in heldout_prompts})},
        "zero_non_starter_overlap": len(overlap) == 0,
    }
    return summary


if __name__ == "__main__":
    info = build_all(Path.cwd())
    print(json.dumps(info, indent=2))
