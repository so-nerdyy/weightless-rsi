"""AHE trace distiller & manifest attribution (arXiv:2604.25850)."""

from __future__ import annotations

from pathlib import Path

from core.schemas import ChangeManifest, EvalVerdict


def distill_traces(
    verdict: EvalVerdict,
    traces_dir: Path,
    prior_manifest: ChangeManifest | None = None,
) -> Path:
    """Write normalized per-task trace files and a cross-task overview.md."""
    detail_dir = traces_dir / "detail"
    detail_dir.mkdir(parents=True, exist_ok=True)

    passed_ids = [d.task_id for d in verdict.details if d.passed]
    failed_details = [d for d in verdict.details if not d.passed]

    for detail in verdict.details:
        detail_path = detail_dir / f"{detail.task_id}.md"
        lines = [
            f"# Task Trace: {detail.task_id}",
            f"- Category: `{detail.category}`",
            f"- Passed: `{detail.passed}` (score={detail.score:.3f}, duration={detail.duration_s:.2f}s)",
            "",
            "## Diagnostic Output",
            "```text",
            detail.stderr.strip() or "(no stderr)",
            "```",
        ]
        detail_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    overview_lines = [
        f"# Trace Overview ({verdict.node_id})",
        f"- Dev Aggregate Score: `{verdict.aggregate_score:.4f}`",
        f"- Category Scores: `{verdict.category_scores}`",
        f"- Passed ({len(passed_ids)}): {', '.join(passed_ids) if passed_ids else 'none'}",
        f"- Failed ({len(failed_details)}): {', '.join(d.task_id for d in failed_details) if failed_details else 'none'}",
        "",
    ]

    if prior_manifest is not None:
        overview_lines.append("## Prior Manifest Attribution")
        overview_lines.append(f"- Root Cause Tag: `{prior_manifest.root_cause_tag}`")
        overview_lines.append(f"- Outcome: `{prior_manifest.outcome}`")
        for edit in prior_manifest.edits:
            overview_lines.append(
                f"- `{edit.file_path}` targets `{edit.target_tasks}` -> {edit.falsifiable_prediction}"
            )
        overview_lines.append("")

    if failed_details:
        overview_lines.append("## Failing Task Summaries")
        for d in failed_details:
            snippet = (d.stderr.strip().splitlines() or ["(no stderr)"])[-1][:180]
            overview_lines.append(f"- **{d.task_id}** (`{d.category}`): `{snippet}`")

    overview_path = traces_dir / "overview.md"
    overview_path.write_text("\n".join(overview_lines) + "\n", encoding="utf-8")
    return overview_path


def identify_ineffective_files(
    manifest: ChangeManifest,
    parent_details: dict[str, bool],
    candidate_details: dict[str, bool],
) -> list[str]:
    """Return edited file paths whose targeted tasks regressed or failed to improve."""
    ineffective: list[str] = []
    for edit in manifest.edits:
        if not edit.target_tasks:
            continue
        any_improved = False
        any_regressed = False
        for tid in edit.target_tasks:
            before = parent_details.get(tid, False)
            after = candidate_details.get(tid, False)
            if not before and after:
                any_improved = True
            if before and not after:
                any_regressed = True
        if any_regressed or not any_improved:
            ineffective.append(edit.file_path)
    return ineffective
