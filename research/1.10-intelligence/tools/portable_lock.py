"""Cross-process advisory locks for the evidence ledger and the Holdout log.

``fcntl`` only exists on POSIX, but the append-only run ledger and the Holdout
access log must serialise concurrent writers on every platform CI runs on. This
module is the single place that knows how to take an exclusive advisory lock:

* POSIX uses ``fcntl.flock(LOCK_EX)`` on the whole file.
* Windows uses ``msvcrt.locking(LK_NBLCK)`` on the first byte.

Both variants retry until a deadline and then raise :class:`LockTimeout`, so a
busy peer can never hang a CI job indefinitely. Nothing here replaces locking
with a lock-free scheme: writers still hold a real OS lock while they read,
append and re-read the file. Process death releases the lock in both kernels,
which is what makes a crashed writer recoverable.
"""

from __future__ import annotations

import contextlib
import errno
import os
import time
from collections.abc import Iterator

if os.name == "nt":  # pragma: no cover - exercised by the Windows CI matrix
    import msvcrt

    BACKEND = "msvcrt"
else:
    import fcntl

    BACKEND = "fcntl"

DEFAULT_TIMEOUT_S = 30.0
POLL_INTERVAL_S = 0.005
# Byte range locked on Windows; the whole file is locked on POSIX, so one fixed
# byte is enough to exclude every writer that goes through this module.
WINDOWS_LOCK_OFFSET = 0
WINDOWS_LOCK_BYTES = 1

_CONTENTION_ERRNOS = frozenset(
    code
    for code in (
        errno.EACCES,
        errno.EAGAIN,
        getattr(errno, "EDEADLK", None),
        getattr(errno, "EDEADLOCK", None),
        getattr(errno, "EWOULDBLOCK", None),
    )
    if code is not None
)


class LockTimeout(RuntimeError):
    """The exclusive lock could not be taken before the deadline."""


def _try_lock(descriptor: int) -> bool:
    """Take the lock if it is free; return False when another writer holds it."""
    if os.name == "nt":  # pragma: no cover - exercised by the Windows CI matrix
        os.lseek(descriptor, WINDOWS_LOCK_OFFSET, os.SEEK_SET)
        try:
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, WINDOWS_LOCK_BYTES)
        except OSError as error:
            if error.errno in _CONTENTION_ERRNOS or error.errno is None:
                return False
            raise
        return True
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        if error.errno in _CONTENTION_ERRNOS:
            return False
        raise
    return True


def lock(descriptor: int, timeout: float = DEFAULT_TIMEOUT_S) -> None:
    """Take an exclusive lock, retrying until *timeout* seconds elapse."""
    if timeout < 0:
        raise ValueError("timeout must not be negative")
    deadline = time.monotonic() + timeout
    while True:
        if _try_lock(descriptor):
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise LockTimeout(f"exclusive lock not acquired within {timeout}s")
        time.sleep(min(POLL_INTERVAL_S, remaining))


def unlock(descriptor: int) -> None:
    """Release a lock previously taken by :func:`lock`."""
    if os.name == "nt":  # pragma: no cover - exercised by the Windows CI matrix
        os.lseek(descriptor, WINDOWS_LOCK_OFFSET, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, WINDOWS_LOCK_BYTES)
        return
    fcntl.flock(descriptor, fcntl.LOCK_UN)


@contextlib.contextmanager
def locked(descriptor: int, timeout: float = DEFAULT_TIMEOUT_S) -> Iterator[int]:
    """Hold the exclusive lock for the duration of the ``with`` block."""
    lock(descriptor, timeout)
    try:
        yield descriptor
    finally:
        unlock(descriptor)
