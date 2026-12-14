"""Short, renewed job leases that recover after a crash without stealing a live run.

A lease is held for a short time-to-live and renewed by a background thread while
the owning job reports progress. Abrupt termination stops renewal, so another
worker can take over once the short expiry passes instead of after hours. A job
that stalls without progress also stops being renewed. Writers call ``alive()``
before writing as an early exit. Enforcement is in the database: inside fenced(),
every write transaction re-checks ownership atomically (storage.fenced), so an old
run cannot write beside its replacement even between a check and a write.
"""

from __future__ import annotations

import os
import socket
import threading
import uuid
from time import monotonic

from . import storage

INGEST_LEASE_SECONDS = 300
RENEW_EVERY_SECONDS = 60
# An Azure embedding batch may retry for several minutes; a run with no progress
# for longer than this is treated as hung and its lease is allowed to expire.
INGEST_STALL_SECONDS = 1200
_CHECK_EVERY_SECONDS = 10


LeaseLost = storage.LeaseLost  # Ownership lapsed; the run must stop before writing again.


def owner_label() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"


class HeldLease:
    def __init__(self, name: str, ttl: int = INGEST_LEASE_SECONDS,
                 renew_every: int = RENEW_EVERY_SECONDS, max_stall: int = INGEST_STALL_SECONDS):
        if renew_every >= ttl:
            raise ValueError("Lease renewal must happen well before expiry")
        self.name, self.ttl, self.renew_every, self.max_stall = name, ttl, renew_every, max_stall
        self.holder = uuid.uuid4().hex
        self._lost = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_progress = self._last_check = monotonic()

    def acquire(self) -> bool:
        if not storage.claim_lease(self.name, self.holder, self.ttl, owner_label()):
            return False
        self._last_progress = self._last_check = monotonic()
        self._thread = threading.Thread(target=self._renew_loop, name=f"lease-{self.name}", daemon=True)
        self._thread.start()
        return True

    def _renew_loop(self) -> None:
        while not self._stop.wait(self.renew_every):
            if monotonic() - self._last_progress > self.max_stall:
                # Hung job: stop renewing so the bounded expiry makes it recoverable.
                continue
            try:
                if not storage.renew_lease(self.name, self.holder, self.ttl):
                    self._lost.set()
                    return
            except Exception:
                # A transient database error is retried; expiry bounds the risk.
                continue

    def progress(self) -> None:
        self._last_progress = monotonic()

    def alive(self) -> bool:
        """Record progress and confirm ownership. Call before each write."""
        if self._lost.is_set():
            return False
        self.progress()
        now = monotonic()
        if now - self._last_check >= _CHECK_EVERY_SECONDS:
            self._last_check = now
            try:
                renewed = storage.renew_lease(self.name, self.holder, self.ttl, progress=True)
            except LeaseLost:
                renewed = False
            if not renewed:
                self._lost.set()
                return False
        return True

    def fenced(self):
        """Writes in this context are refused by the database unless this run still
        owns the lease (see storage.fenced). alive() is only an early exit; this is
        the enforcement, applied inside each write transaction."""
        return storage.fenced(self.name, self.holder)

    def require(self) -> None:
        if not self.alive():
            raise LeaseLost(f"{self.name} lease was lost; stopping before further writes")

    def release(self) -> bool:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)
        return storage.release_lease(self.name, self.holder)

    def __enter__(self) -> "HeldLease":
        return self

    def __exit__(self, *_exc) -> None:
        self.release()


def lease_state(name: str, stall_seconds: int = INGEST_STALL_SECONDS) -> dict:
    """Describe a lease for operators: running, stale_recoverable, expired or idle."""
    from datetime import datetime, timezone
    info = storage.lease_info(name)
    if not info:
        return {"state": "idle"}
    def age(value: str) -> float | None:
        try:
            return (datetime.now(timezone.utc) - datetime.fromisoformat(value)).total_seconds()
        except (TypeError, ValueError):
            return None
    progress_age = age(info.get("progress_at") or "")
    state = ("expired" if not info["active"] else
             "stale_recoverable" if progress_age is not None and progress_age > stall_seconds else "running")
    return {"state": state, "owner": info.get("owner", ""), "acquired_at": info.get("acquired_at", ""),
            "renewed_at": info.get("renewed_at", ""), "last_progress_at": info.get("progress_at", ""),
            "expires_at": info["expires_at"]}
