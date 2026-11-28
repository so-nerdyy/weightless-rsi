"""Git operations, AHE file-level rollback, and deduplicated rejection ledger."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Iterable

from core.schemas import RejectionEntry


class GitOps:
    """Thin, deterministic wrapper around git CLI operations."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root

    def _run(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(self.repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=check,
        )

    def current_sha(self) -> str:
        return self._run("rev-parse", "HEAD").stdout.strip()

    def current_branch(self) -> str:
        return self._run("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()

    def create_branch(self, name: str, base_ref: str = "HEAD") -> None:
        self._run("checkout", "-B", name, base_ref)

    def checkout(self, ref: str) -> None:
        self._run("checkout", ref)

    def checkout_paths(self, ref: str, paths: Iterable[str]) -> None:
        """Restore specific directories/files from ref without altering other tracked files."""
        path_list = [p.replace("\\", "/") for p in paths]
        if path_list:
            self._run("checkout", ref, "--", *path_list)

    def clean_paths(self, paths: Iterable[str]) -> None:
        """Remove untracked files strictly inside the specified paths."""
        path_list = [p.replace("\\", "/") for p in paths]
        if path_list:
            self._run("clean", "-fd", "--", *path_list)

    def merge_ff(self, ref: str) -> None:
        """Fast-forward current branch to ref."""
        self._run("merge", "--ff-only", ref)

    def changed_files(self, base_ref: str = "HEAD") -> list[str]:
        diff_proc = self._run("diff", "--name-only", base_ref)
        untracked = self._run("ls-files", "--others", "--exclude-standard")
        paths = {
            line.strip().replace("\\", "/")
            for line in (diff_proc.stdout + "\n" + untracked.stdout).splitlines()
            if line.strip()
        }
        return sorted(paths)

    def commit_all(self, message: str) -> str:
        self._run("add", "-A")
        status = self._run("status", "--porcelain").stdout.strip()
        if status:
            self._run("commit", "-m", message)
        return self.current_sha()

    def rollback_files(self, file_paths: Iterable[str], base_ref: str = "HEAD") -> list[str]:
        """AHE file-level rollback: restore specified files to base_ref (or delete if untracked)."""
        rolled_back: list[str] = []
        for rel in file_paths:
            norm = rel.replace("\\", "/")
            tracked = self._run("cat-file", "-e", f"{base_ref}:{norm}", check=False).returncode == 0
            if tracked:
                self._run("checkout", base_ref, "--", norm)
            else:
                target = self.repo_root / norm
                if target.exists():
                    target.unlink()
            rolled_back.append(norm)
        return rolled_back

    def reset_hard(self, ref: str = "HEAD") -> None:
        self._run("reset", "--hard", ref)
        self._run("clean", "-fd")


def compute_edit_hash(root_cause_tag: str, file_paths: Iterable[str], diff_summary: str) -> str:
    payload = f"{root_cause_tag}|{'|'.join(sorted(file_paths))}|{diff_summary}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def load_rejection_hashes(ledger_path: Path) -> set[str]:
    if not ledger_path.exists():
        return set()
    hashes: set[str] = set()
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        entry = RejectionEntry.model_validate_json(line)
        hashes.add(entry.edit_hash)
    return hashes


def append_rejection_ledger(ledger_path: Path, entry: RejectionEntry) -> bool:
    """Append a rejected edit if its edit_hash is not already recorded. Returns True if appended."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_rejection_hashes(ledger_path)
    if entry.edit_hash in existing:
        return False
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(entry.model_dump_json() + "\n")
    return True
