"""Deterministic AST helper for spotting nested-loop hotspots in candidate code."""

from __future__ import annotations

import ast


def count_nested_loops(source: str) -> int:
    """Return the count of loop statements nested directly inside another loop."""
    tree = ast.parse(source)
    nested = 0

    def visit(node: ast.AST, depth: int) -> None:
        nonlocal nested
        is_loop = isinstance(node, (ast.For, ast.AsyncFor, ast.While))
        if is_loop and depth > 0:
            nested += 1
        next_depth = depth + 1 if is_loop else depth
        for child in ast.iter_child_nodes(node):
            visit(child, next_depth)

    visit(tree, 0)
    return nested
