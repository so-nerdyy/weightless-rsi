import pytest
from solution import TTLCache


class FakeClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def test_invalid_init_params():
    with pytest.raises(ValueError):
        TTLCache(0, 5.0)
    with pytest.raises(ValueError):
        TTLCache(2, 0.0)


def test_expired_entry_freed_before_lru_eviction():
    clk = FakeClock(0.0)
    cache = TTLCache(capacity=2, ttl_seconds=5.0, clock=clk)
    cache.put("a", 1)
    clk.advance(3.0)
    cache.put("b", 2)
    clk.advance(2.5)  # "a" expired at 5.0, "b" expires at 8.0
    cache.put("c", 3)  # should purge "a" instead of evicting live "b"
    assert cache.get("a") is None
    assert cache.get("b") == 2
    assert cache.get("c") == 3


def test_get_does_not_refresh_ttl():
    clk = FakeClock(0.0)
    cache = TTLCache(capacity=2, ttl_seconds=5.0, clock=clk)
    cache.put("a", 1)
    clk.advance(4.0)
    assert cache.get("a") == 1
    clk.advance(1.1)
    assert cache.get("a") is None
