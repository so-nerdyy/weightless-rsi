"""Starter naive O(N^2) interval merger."""

from __future__ import annotations


def merge_and_count_gaps(intervals: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], int]:
    if not intervals:
        return [], 0
    work = list(intervals)
    changed = True
    while changed:
        changed = False
        out: list[tuple[int, int]] = []
        while work:
            s1, e1 = work.pop(0)
            merged_flag = False
            for idx, (s2, e2) in enumerate(out):
                if s1 <= e2 and s2 <= e1:
                    out[idx] = (min(s1, s2), max(e1, e2))
                    merged_flag = True
                    changed = True
                    break
            if not merged_flag:
                out.append((s1, e1))
        work = out
    work.sort()
    return work, 0
