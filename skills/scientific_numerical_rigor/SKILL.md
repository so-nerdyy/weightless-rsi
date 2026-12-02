# Skill: Scientific Computing & Numerical Rigor

When writing numerical, statistical, matrix, or plotting code:
1. Avoid dense $O(N^2)$ matrices for sparse graphs/grids; use `scipy.sparse.csr_matrix` or vectorized `numpy` ops.
2. Guard against floating-point pitfalls: check `math.isfinite`, use `float64` accumulators, avoid division by zero, and conserve invariants (e.g., probability mass for dangling nodes).
3. For plotting (`matplotlib`/`seaborn`), never call `plt.show()`; work headless (`Agg`), return the exact requested `(fig, ax)` or `Axes` object, and label/order categories deterministically.
4. Preserve exact DataFrame column names, index semantics, and dtypes specified in the docstring; copy inputs before in-place transforms.
