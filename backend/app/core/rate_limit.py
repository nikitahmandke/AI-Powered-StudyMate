"""Thread-safe sliding-window in-process rate limiter for REST API and heavy AI routes."""

from __future__ import annotations

from collections import defaultdict, deque
import threading
import time
from fastapi import HTTPException, Request, status


class SlidingWindowRateLimiter:
    """Tracks per-key request timestamps within a sliding time window."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def check(self, key: str, max_requests: int, window_seconds: int = 60) -> None:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= max_requests:
                retry_after = max(1, int(window_seconds - (now - q[0])) + 1)
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"Rate limit exceeded ({max_requests} requests per {window_seconds}s). Retry later.",
                    headers={"Retry-After": str(retry_after)},
                )
            q.append(now)


_RATE_LIMITER = SlidingWindowRateLimiter()


def get_rate_limiter() -> SlidingWindowRateLimiter:
    return _RATE_LIMITER


def rate_limit_dependency(bucket: str, default_limit: int, window_seconds: int = 60):
    """Create a FastAPI dependency enforcing configurable per-client sliding-window limits."""

    def _checker(request: Request) -> None:
        app_state = getattr(request.app, "state", None)
        overrides = getattr(app_state, "rate_limit_overrides", {}) if app_state else {}
        limit = int(overrides.get(bucket, default_limit))
        if limit <= 0:
            return
        client_host = request.client.host if request.client else "unknown"
        auth_hdr = request.headers.get("authorization", "")[-16:]
        identity = f"{bucket}:{client_host}:{auth_hdr}"
        _RATE_LIMITER.check(identity, max_requests=limit, window_seconds=window_seconds)

    return _checker
