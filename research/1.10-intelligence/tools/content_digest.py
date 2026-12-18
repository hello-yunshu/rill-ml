"""Content digests shared by the evidence tooling.

Git checks text files out with CRLF on Windows (``core.autocrlf``), so a raw
byte hash made the same commit disagree between Linux, macOS and Windows: the
Windows evidence checker failed on archived records and run fixtures while
Linux passed. Text payloads are therefore decoded as UTF-8 and their line
endings folded to LF before hashing. Model exports are UTF-8 JSON text, so
they take the normalized path too; only genuinely non-UTF-8 payloads
(compressed archives, native binaries) are hashed exactly as stored.

Use :func:`raw` only where the byte sequence is itself the contract: the
``--model-sha256`` pin the runtime compares against the on-disk file, and
native build artifacts.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


def text(data: bytes) -> str:
    """SHA-256 of a text payload, line-ending insensitive."""
    try:
        decoded = data.decode("utf-8")
    except UnicodeDecodeError:
        return hashlib.sha256(data).hexdigest()
    canonical = decoded.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def raw(data: bytes) -> str:
    """SHA-256 of the exact bytes (model files, binaries)."""
    return hashlib.sha256(data).hexdigest()


def file(path: str | Path) -> str:
    """Normalized digest of a file's contents."""
    return text(Path(path).read_bytes())


def raw_file(path: str | Path) -> str:
    """Byte-exact digest of a file's contents."""
    return raw(Path(path).read_bytes())
