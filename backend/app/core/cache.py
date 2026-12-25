"""Fast thread-safe in-memory TTL cache for high-traffic read endpoints."""

from __future__ import annotations

import threading
import time
from typing import Any

_LOCK = threading.RLock()
_STORE: dict[str, tuple[float, Any]] = {}


def cache_get(key: str) -> Any | None:
    now = time.monotonic()
    with _LOCK:
        entry = _STORE.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if now >= expires_at:
            _STORE.pop(key, None)
            return None
        return value


def cache_set(key: str, value: Any, ttl_seconds: float = 15.0) -> Any:
    with _LOCK:
        _STORE[key] = (time.monotonic() + ttl_seconds, value)
    return value


def cache_invalidate_prefix(prefix: str) -> None:
    with _LOCK:
        for k in [k for k in _STORE if k.startswith(prefix)]:
            _STORE.pop(k, None)


def cache_clear() -> None:
    with _LOCK:
        _STORE.clear()
