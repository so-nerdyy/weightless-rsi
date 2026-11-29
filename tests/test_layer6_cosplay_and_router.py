from core.search_router import route_task_budget, run_cosplay


def test_complexity_router_direct_vs_cosplay():
    cfg = {"search_routing": {"enabled": True, "cosplay_n_codes": 3, "cosplay_n_tests": 3, "cosplay_rounds": 2}}
    simple = route_task_budget("t_simple", "Add two ints.", failing_history=set(), config=cfg)
    assert simple.mode == "direct"

    failed_before = route_task_budget("t_fail", "Add two ints.", failing_history={"t_fail"}, config=cfg)
    assert failed_before.mode == "cosplay"
    assert failed_before.n_codes == 3


def test_cosplay_self_play_repairs_and_selects_passing_code():
    class MockCoSPlayLLM:
        def __init__(self) -> None:
            self.code_calls = 0

        def complete(self, system_prompt: str, user_prompt: str, temperature=None) -> str:
            if "pytest unit tests" in system_prompt:
                if "normal cases" in user_prompt:
                    return "```python\nfrom solution import add_pos\ndef test_ok():\n    assert add_pos(2, 3) == 5\n```"
                return "```python\nimport pytest\nfrom solution import add_pos\ndef test_neg():\n    with pytest.raises(ValueError):\n        add_pos(-1, 2)\n```"

            if "Fix the candidate" in user_prompt:
                return (
                    "```python\n"
                    "def add_pos(a: int, b: int) -> int:\n"
                    "    if a < 0 or b < 0:\n"
                    "        raise ValueError('neg')\n"
                    "    return a + b\n"
                    "```"
                )

            self.code_calls += 1
            if self.code_calls == 1:
                # Passes normal case, fails ValueError check -> repaired in round 2
                return "```python\ndef add_pos(a: int, b: int) -> int:\n    return a + b\n```"
            return "```python\ndef add_pos(a: int, b: int) -> int:\n    return 0\n```"

    code, trace = run_cosplay(
        task_id="add_pos",
        task_prompt="Implement add_pos(a, b) raising ValueError if a < 0 or b < 0.",
        starter_code="def add_pos(a: int, b: int) -> int:\n    return 0\n",
        system_prompt="Return Python code.",
        active_skills=[],
        llm_client=MockCoSPlayLLM(),
        n_codes=2,
        n_tests=2,
        rounds=2,
        timeout_s=5,
    )
    assert "raise ValueError" in code
    assert trace.best_pass_rate == 1.0
    assert trace.rounds_run == 2
