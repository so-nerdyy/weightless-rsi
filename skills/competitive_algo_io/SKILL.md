# Skill: Algorithmic Optimization & Fast I/O

When solving algorithmic or competitive programming tasks:
1. Check constraints first: for $N \ge 10^5$, an $O(N^2)$ Python loop will time out. Choose $O(N)$ or $O(N \log N)$ algorithms (monotonic stack/deque, prefix sums, Fenwick/segment tree, DP with binary search, union-find, Dijkstra/BFS).
2. For `stdin` scripts, read all input at once via `sys.stdin.buffer.read().split()` and collect output lines in a list before a single `sys.stdout.write("\n".join(out) + "\n")`.
3. Set `sys.setrecursionlimit(200000)` if using recursion, or prefer iterative DFS/BFS/DP to avoid stack overflow and Python call overhead.
4. Use exact integer arithmetic (`//`, `% MOD`) rather than floats for large integers ($> 2^{53}$), and verify minimal/boundary cases ($N=1$, all equal, strictly decreasing, negative values).
