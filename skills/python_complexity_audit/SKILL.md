# Skill: Python Complexity & Scaling Audit

When implementing algorithms or stateful data structures:
1. Avoid $O(N^2)$ scans inside loops over input collections (e.g., repeated list removals, nested scans over already-sorted ranges, or quadratic interval merging).
2. Sort once ($O(N \log N)$) when order enables a linear sweep.
3. For caches with TTL + LRU eviction, use `collections.OrderedDict` and track lazy/eager expiry accurately in `size()`.
