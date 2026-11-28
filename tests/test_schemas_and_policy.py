from pathlib import Path

from core.policy import audit_python_source, load_mutable_rules, validate_changed_paths
from core.schemas import ChangeManifest, EditSpec, EvalVerdict, HarnessNode, PolicyAuditResult


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_mutable_path_rules_allow_and_block():
    rules = load_mutable_rules(REPO_ROOT / "config" / "mutable_paths.yaml")

    ok_res = validate_changed_paths(["harness/planner.py", "skills/new_skill/SKILL.md"], rules)
    assert ok_res.passed is True
    assert ok_res.violations == []

    bad_paths = [
        "core/loop.py",
        "modal_verifier/app.py",
        "config/stack.yaml",
        "tasks/public_dev/manifest.json",
        "private_hidden/py_lru_ttl_bugfix/test_hidden.py",
        "harness/../core/policy.py",
        "../outside.py",
    ]
    for bad in bad_paths:
        res = validate_changed_paths([bad], rules)
        assert res.passed is False, f"Expected violation for {bad}"
        assert res.violations


def test_ast_audit_blocks_tampering_and_syntax_errors():
    assert audit_python_source("def f(x):\n    return x + 1\n").passed is True

    bad_samples = [
        "def broken(:\n    pass\n",
        "import socket\nsocket.socket()\n",
        "from subprocess import run\n",
        "import requests\n",
        "p = 'private_hidden/secret.py'\n",
        "eval('1+1')\n",
    ]
    for code in bad_samples:
        res = audit_python_source(code)
        assert res.passed is False
        assert res.violations


def test_core_schemas_roundtrip():
    manifest = ChangeManifest(
        iter_id=1,
        node_id="node_0001",
        parent_node_id="node_0000",
        base_git_sha="abc1234",
        root_cause_tag="fix_timeout",
        edits=[
            EditSpec(
                file_path="harness/planner.py",
                intent="Retry on syntax error",
                falsifiable_prediction="Fixes task A",
                target_tasks=["task_a"],
            )
        ],
    )
    assert ChangeManifest.model_validate_json(manifest.model_dump_json()) == manifest

    verdict = EvalVerdict(
        node_id="node_0001",
        suite="heldout_v1",
        policy_audit=PolicyAuditResult(passed=True),
        aggregate_score=0.75,
        category_scores={"algo_perf": 1.0},
        promotion_allowed=True,
    )
    assert EvalVerdict.model_validate_json(verdict.model_dump_json()) == verdict

    node = HarnessNode(
        node_id="node_0001",
        parent_id="node_0000",
        git_sha="def5678",
        dev_score=0.8,
        heldout_score=0.75,
    )
    assert HarnessNode.model_validate_json(node.model_dump_json()) == node
