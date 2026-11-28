import subprocess
from pathlib import Path

from core.git_ops import GitOps, append_rejection_ledger, compute_edit_hash, load_rejection_hashes
from core.schemas import RejectionEntry


def _init_temp_git(repo_dir: Path) -> GitOps:
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "test-bot"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo_dir), check=True)
    (repo_dir / "harness").mkdir()
    (repo_dir / "harness" / "a.py").write_text("v1_a\n", encoding="utf-8")
    (repo_dir / "harness" / "b.py").write_text("v1_b\n", encoding="utf-8")
    git_ops = GitOps(repo_dir)
    git_ops.commit_all("initial")
    return git_ops


def test_file_level_rollback_preserves_good_file(tmp_path: Path):
    git_ops = _init_temp_git(tmp_path)
    base_sha = git_ops.current_sha()

    git_ops.create_branch("exp/node_0001", base_sha)
    (tmp_path / "harness" / "a.py").write_text("v2_good_a\n", encoding="utf-8")
    (tmp_path / "harness" / "b.py").write_text("v2_bad_b\n", encoding="utf-8")
    (tmp_path / "harness" / "temp_extra.py").write_text("untracked\n", encoding="utf-8")

    rolled = git_ops.rollback_files(["harness/b.py", "harness/temp_extra.py"], base_ref=base_sha)
    assert set(rolled) == {"harness/b.py", "harness/temp_extra.py"}
    assert (tmp_path / "harness" / "a.py").read_text(encoding="utf-8") == "v2_good_a\n"
    assert (tmp_path / "harness" / "b.py").read_text(encoding="utf-8") == "v1_b\n"
    assert not (tmp_path / "harness" / "temp_extra.py").exists()


def test_rejection_ledger_deduplication(tmp_path: Path):
    ledger_path = tmp_path / "rejection_ledger.jsonl"
    h = compute_edit_hash("timeout_fix", ["harness/planner.py"], "failed dev gate")
    entry = RejectionEntry(
        edit_hash=h,
        node_id="node_0001",
        parent_node_id="node_0000",
        root_cause_tag="timeout_fix",
        file_paths=["harness/planner.py"],
        reason="failed dev gate",
    )
    assert append_rejection_ledger(ledger_path, entry) is True
    assert append_rejection_ledger(ledger_path, entry) is False
    assert load_rejection_hashes(ledger_path) == {h}
