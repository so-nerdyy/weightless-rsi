# Skill: Exact Library & API Contracts

When implementing multi-library Python functions (`task_func` / utility modules):
1. Match the exact function name, parameter names, default parameter values, return type, and exception types specified in the prompt.
2. Include ALL required `import` statements at the top of the final code block (never assume imports exist outside your block).
3. Handle empty inputs, missing files, whitespace/encoding (`utf-8`), and deterministic tie-breaking/sorting explicitly.
4. When using `random`, `numpy.random`, or `sklearn`, respect any `seed`/`random_state` parameter passed in; when creating files or dirs, use `os.makedirs(..., exist_ok=True)` and close file handles via context managers.
