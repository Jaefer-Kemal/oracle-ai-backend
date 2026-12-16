"""Small in-memory rate limiter.

The demo runs as a single instance, so memory is enough. If you scale to several
instances, move these counters to Redis.
"""
import logging
import os
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

import config


class SlidingWindow:
    def __init__(self) -> None:
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, key: str, limit: int, window_seconds: int) -> bool:
        """Record a hit. Returns False when the key is over its limit."""
        if limit <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > window_seconds:
                hits.popleft()
            if len(hits) >= limit:
                return False
            hits.append(now)
            if len(self._hits) > 20000:
                self._prune(now)
            return True

    def _prune(self, now: float) -> None:
        for key in list(self._hits):
            if not self._hits[key] or now - self._hits[key][-1] > 86400:
                del self._hits[key]

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = SlidingWindow()


def client_ip(request: Request) -> str:
    """The visitor's address. Proxies append to X-Forwarded-For, so the entries a caller wrote sit on the left;
    only the entry added by our own proxy chain (TRUSTED_PROXY_HOPS from the right) can be trusted."""
    entries = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()]
    if request.headers.get("x-xff-debug") == "1":  # TEMPORARY: measuring the proxy chain
        logging.getLogger("oracle.xff").info("XFF_DEBUG entries=%s peer=%s", entries, request.client.host if request.client else None)
    if entries:
        hops = config.TRUSTED_PROXY_HOPS
        if hops > 0 and len(entries) >= hops:
            return entries[-hops]
        return entries[0]
    return request.client.host if request.client else "unknown"


def enforce(key: str, limit: int, window_seconds: int, message: str) -> None:
    if not limiter.hit(key, limit, window_seconds):
        raise HTTPException(status_code=429, detail=message)
