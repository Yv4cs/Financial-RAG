"""Request rate limits (M6): a sliding window per key, in memory.

Why, next to the daily budget: the budget caps what a workspace can spend in a day, but a
script or a leaked key can still burn the whole day's budget in a minute, fill the single
ingestion queue, or try passwords from many accounts. A rate limit spreads use over time.

In memory, so per process: right for the single instance this app runs as (M8, one free
host). Several instances would need a shared store (Postgres or Redis) instead.
"""

import os
import threading
import time
from collections import deque


class RateLimiter:
    def __init__(self, limit: int, window_s: float):
        self.limit, self.window = limit, window_s
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._calls = 0

    def hit(self, key: str) -> float | None:
        """Count one request for `key`. None if it is allowed, else seconds until it would be."""
        now = time.monotonic()
        with self._lock:
            self._calls += 1
            if self._calls % 1000 == 0:   # forget keys that have been quiet for a whole window
                for k in [k for k, q in self._hits.items() if not q or q[-1] <= now - self.window]:
                    del self._hits[k]
            q = self._hits.setdefault(key, deque())
            while q and q[0] <= now - self.window:
                q.popleft()
            if len(q) >= self.limit:
                return max(0.0, q[0] + self.window - now)
            q.append(now)
            return None


def limiter(name: str, default: int, window_s: float) -> RateLimiter:
    """A limiter whose limit can be changed with FINRAG_RATE_<NAME> (requests per window)."""
    return RateLimiter(int(os.getenv(f"FINRAG_RATE_{name}", default)), window_s)
