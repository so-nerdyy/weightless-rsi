import json
import shutil
import subprocess
from pathlib import Path

from core.dream_replay import replay_tree_offline
from core.loop import load_tree_nodes, run_loop
from core.meta_evox import (
    detect_stagnation,
    load_active_strategy_name,
    load_strategy_history,
    select_next_strategy,
    validate_custom_strategy,
)
from core.modal_client import LocalSandboxVerifier
from core.schemas import HarnessNode
from tests.test_sandbox_and_loop import REFERENCE_SOLUTIONS


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_evox_stagnation_hotswap_and_custom_strategy_validation(tmp_path: Path):
    nodes = [
        HarnessNode(node_id="node_0000", git_sha="a", dev_score=0.25, heldout_score=0.25, status="promoted"),
        HarnessNode(node_id="node_0001", parent_id="node_0000", git_sha="a", dev_score=0.25, heldout_score=0.25, status="rejected"),
        HarnessNode(node_id="node_0002", parent_id="node_0000", git_sha="a", dev_score=0.25, heldout_score=0.25, status="rejected"),
    ]
    assert detect_stagnation(nodes, window_size=3, threshold=0.01, max_consecutive_rejections=2) is True
    next_strat = select_next_strategy("ucb_ahe", tmp_path / "strategy_history.jsonl")
    assert next_strat == "gepa_pareto"

    ok, msg = validate_custom_strategy(REPO_ROOT / "harness" / "search_strategy.py", nodes)
    assert ok is True, msg


def test_dream_rsi_offline_replay(tmp_path: Path):
    tree_path = tmp_path / "tree.jsonl"
    nodes = [
        HarnessNode(node_id="node_0000", git_sha="a", dev_score=0.25, heldout_score=0.25, status="promoted"),
        HarnessNode(node_id="node_0001", parent_id="node_0000", git_sha="a", dev_score=0.25, heldout_score=0.25, status="rejected"),
        HarnessNode(node_id="node_0002", parent_id="node_0000", git_sha="b", dev_score=0.75, heldout_score=0.75, status="promoted"),
    ]
    tree_path.write_text("\n".join(n.model_dump_json() for n in nodes) + "\n", encoding="utf-8")
    out_path = tmp_path / "dream_policy.json"
    res = replay_tree_offline(tree_path, output_path=out_path)
    assert res.episodes_replayed == 3
    assert res.pareto_auc > 0.25
    assert out_path.exists()


def test_integrated_8layer_stagnation_triggers_gepa_promotion(tmp_path: Path):
    for folder in ("config", "harness", "skills", "tasks", "private_hidden_template", "ledger"):
        shutil.copytree(REPO_ROOT / folder, tmp_path / folder)

    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "rsi-test"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.email", "rsi-test@example.com"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "seed"], cwd=str(tmp_path), check=True, capture_output=True)

    class StagnationThenGepaLLM:
        def complete(self, system_prompt: str, user_prompt: str, temperature=None, json_mode=False, slot_id=None) -> str:
            if "AHE Harness Evolver" in system_prompt:
                # Propose no-op / bad edits during AHE phase to trigger EvoX stagnation
                return json.dumps(
                    {
                        "root_cause_tag": "stalled_ahe_attempt",
                        "edits": [
                            {
                                "file_path": "harness/planner.py",
                                "intent": "Bad stub",
                                "falsifiable_prediction": "Fixes py_lru_ttl_bugfix",
                                "target_tasks": ["py_lru_ttl_bugfix"],
                                "new_content": "def solve_task(*a, **k): return 'pass'\n",
                            }
                        ],
                    }
                )
            if "GEPA reflective prompt optimizer" in system_prompt:
                return "[GEPA_SOLVE_ALL]\nReturn complete verified code."

            for tid, ref_code in REFERENCE_SOLUTIONS.items():
                if f"Task: {tid}" in user_prompt:
                    if "[GEPA_SOLVE_ALL]" in system_prompt or tid == "py_lru_ttl_bugfix":
                        return f"```python\n{ref_code}\n```"
                    return "```python\n# incomplete\n```"
            return ""

    verifier = LocalSandboxVerifier(
        dev_dir=tmp_path / "tasks" / "public_dev",
        heldout_dir=tmp_path / "private_hidden_template",
    )
    # Iter 1 & 2 reject under ucb_ahe -> EvoX detects 2 consecutive rejections -> swaps to gepa_pareto on Iter 3 -> promotes!
    results = run_loop(repo_root=tmp_path, iterations=3, verifier=verifier, llm_client=StagnationThenGepaLLM())
    assert results[0].status == "rejected"
    assert results[1].status == "rejected"
    assert results[2].status == "promoted"
    assert results[2].heldout_score == 1.0

    assert load_active_strategy_name(tmp_path / "ledger" / "strategy_state.json") == "gepa_pareto"
    hist = load_strategy_history(tmp_path / "ledger" / "strategy_history.jsonl")
    assert len(hist) == 1 and hist[0].swapped_to == "gepa_pareto"
    assert len(load_tree_nodes(tmp_path / "ledger" / "tree.jsonl")) == 4
