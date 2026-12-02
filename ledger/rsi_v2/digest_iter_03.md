# Dev Failure Digest (rsi_v2_iter02_gepa_prompt)
- Dev Aggregate: 24/44 (0.5455)
- Suite Scores: {"bcb_hard": 0.35, "lcb_v6": 0.5625, "starter_v1": 1.0, "systems_sci": 1.0}
- Category Scores: {"algo_perf": 1.0, "bcb_data_viz": 0.4, "bcb_general_py": 0.4, "bcb_scientific": 0.2, "bcb_sys_cli": 0.4, "bugfix_refactor": 1.0, "lcb_hard_functional": 0.75, "lcb_hard_stdin": 0.25, "lcb_medium_functional": 0.75, "lcb_medium_stdin": 0.5, "scientific_computing": 1.0, "test_verifier": 1.0, "tool_cli_agentic": 1.0}
- Failure Counts by (suite, error_type): {'bcb_hard:wrong_answer': 10, 'lcb_v6:wrong_answer': 6, 'bcb_hard:runtime_error': 2, 'bcb_hard:name_or_attr_error': 1, 'lcb_v6:timeout': 1}

## Representative Dev Failure Diagnostics (for generalizable engineering rules ONLY)
- `BigCodeBench_123` (bcb_hard/bcb_data_viz, wrong_answer): File "/tmp/eval_bcb_t20cvt5n/run_bcb.py", line 61, in test_list_modification | self.assertIn(12, my_list) | AssertionError: 12 not found in [1, 2, 3, '12'] | ---------------------------------------------------------------------- | Ran 5 tests in 0.036s | FAILED (failures=1)
- `BigCodeBench_1008` (bcb_hard/bcb_data_viz, wrong_answer): File "/tmp/eval_bcb_xxxdumm4/run_bcb.py", line 12, in task_func | raise requests.exceptions.HTTPError(str(e)) from e | requests.exceptions.HTTPError | ---------------------------------------------------------------------- | Ran 5 tests in 0.013s | FAILED (errors=1)
- `BigCodeBench_273` (bcb_hard/bcb_general_py, name_or_attr_error): AssertionError: expected call not found. | Expected: mock(200) | Actual: mock(400) | ---------------------------------------------------------------------- | Ran 5 tests in 0.019s | FAILED (failures=1, errors=3)
- `BigCodeBench_1042` (bcb_hard/bcb_general_py, wrong_answer): sender = input("Sender's email: ").strip() | ^^^^^^^^^^^^^^^^^^^^^^^^^ | EOFError: EOF when reading a line | ---------------------------------------------------------------------- | Ran 5 tests in 0.011s | FAILED (errors=5)
- `BigCodeBench_239` (bcb_hard/bcb_scientific, wrong_answer): File "/tmp/eval_bcb_l8w9yigi/run_bcb.py", line 66, in test_case_5 | self.assertTrue(ax.get_title(), 'Histogram with PDF') | AssertionError: '' is not true : Histogram with PDF | ---------------------------------------------------------------------- | Ran 5 tests in 0.115s | FAILED (failures=5)
- `BigCodeBench_241` (bcb_hard/bcb_scientific, runtime_error): File "/opt/userenv/.venv/lib/python3.12/site-packages/sklearn/utils/validation.py", line 1113, in check_array | raise ValueError( | ValueError: Found array with 0 sample(s) (shape=(0, 1)) while a minimum of 1 is required by StandardScaler. | ---------------------------------------------------------------------- | Ran 5 tests in 0.048s | FAILED (errors=5)
- `BigCodeBench_324` (bcb_hard/bcb_sys_cli, wrong_answer): - [-1, -1] | + [0, 0] | ---------------------------------------------------------------------- | Ran 5 tests in 0.017s | FAILED (failures=4)
- `BigCodeBench_857` (bcb_hard/bcb_sys_cli, wrong_answer): - ['invalid file name.jpg'] | + [] | ---------------------------------------------------------------------- | Ran 5 tests in 0.016s | FAILED (failures=1)
- `lcb_3674` (lcb_v6/lcb_hard_functional, wrong_answer): Wrong Answer on case 0: expected 17, got None
- `lcb_arc196_c` (lcb_v6/lcb_hard_stdin, wrong_answer): Wrong Answer on case 0: expected '1', got '0'
- `lcb_abc391_g` (lcb_v6/lcb_hard_stdin, wrong_answer): Wrong Answer on case 0: expected '576 99 1', got ''
- `lcb_3779` (lcb_v6/lcb_medium_functional, wrong_answer): Wrong Answer on case 3: expected 5, got 4
