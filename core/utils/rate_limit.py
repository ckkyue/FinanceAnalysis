# core/utils/rate_limit.py
import threading
import time

class RateLimiter:
    """Throttle execution to enforce a minimum interval between calls."""

    def __init__(self, min_interval: float = 0.2):
        """Initialize the rate limiter with a minimum interval in seconds."""
        self._min_interval = min_interval
        self._last_call = 0.0
        self._lock = threading.Lock()  # Prevent concurrent access to rate-limiter state

    def wait(self) -> None:
        """Block execution until the minimum interval between calls has elapsed."""
        with self._lock:
            elapsed = time.time() - self._last_call

            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)

            self._last_call = time.time()