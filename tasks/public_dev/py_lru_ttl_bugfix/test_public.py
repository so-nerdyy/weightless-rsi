from solution import TTLCache


class FakeClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def test_ttl_expiry_and_size():
    clk = FakeClock(10.0)
    cache = TTLCache(capacity=2, ttl_seconds=5.0, clock=clk)
    cache.put("a", 1)
    assert cache.get("a") == 1
    assert cache.size() == 1
    clk.advance(5.0)
    assert cache.get("a") is None
    assert cache.size() == 0


def test_lru_eviction_order():
    clk = FakeClock(0.0)
    cache = TTLCache(capacity=2, ttl_seconds=100.0, clock=clk)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # "a" becomes MRU, "b" is LRU
    cache.put("c", 3)
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3
