# Skill: Strict Parsers, State Machines & Verifiers

When building parsers, validators, state machines, or transactional stores:
1. Remember Python's `bool` subclasses `int`: always reject `isinstance(x, bool)` when validating integers or numbers.
2. Validate inputs and detect cycles/conflicts BEFORE mutating internal state (atomic commit/rollback semantics).
3. Never use `eval()` or `exec()` for expression parsing; implement a clean tokenizer + recursive-descent parser respecting exact operator precedence and quoting/escaping rules.
4. Distinguish `None` (SQL NULL / tombstone delete) from missing keys using a private sentinel object (`_TOMBSTONE = object()`).
