"""Security, integrity, and safe I/O primitives for offline execution.

Enforces:
- Strict path-traversal containment within authorized workspace roots.
- SHA-256 streaming file digests and constant-time comparison.
- Deterministic canonical JSON hashing (rejects NaN/Inf).
- Strict prohibition of unsafe pickle-family deserialization formats.
- Safe atomic file writes for CSV/JSON outputs.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from typing import Any

BLOCKED_MODEL_EXTENSIONS: frozenset[str] = frozenset(
    {".pkl", ".pickle", ".joblib", ".dill", ".cloudpickle"}
)
_HASH_CHUNK = 1024 * 1024


class SecurityViolationError(RuntimeError):
    """Raised when a path, artifact, or data-integrity policy is violated."""


class LeakageViolationError(RuntimeError):
    """Raised if future-arriving packets (available_step > cutoff_step) are accessed."""


def resolve_safe_path(base_dir: Path | str, candidate: Path | str) -> Path:
    """Resolve ``candidate`` inside ``base_dir`` and block traversal/null-byte escapes."""
    base = Path(base_dir).resolve(strict=False)
    cand_str = str(candidate)
    if "\x00" in cand_str:
        raise SecurityViolationError("Path contains null byte.")
    cand = Path(candidate)
    resolved = cand.resolve(strict=False) if cand.is_absolute() else (base / cand).resolve(strict=False)
    try:
        resolved.relative_to(base)
    except ValueError as exc:
        raise SecurityViolationError(f"Path '{resolved}' escapes authorized root '{base}'.") from exc
    return resolved


def compute_sha256(file_path: Path | str) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    path = Path(file_path)
    if not path.is_file():
        raise SecurityViolationError(f"Cannot hash non-existent file: '{path}'.")
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(file_path: Path | str, expected_hex: str) -> str:
    """Verify file SHA-256 using constant-time comparison."""
    expected = expected_hex.strip().lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise SecurityViolationError(f"Invalid SHA-256 digest string: {expected_hex!r}")
    actual = compute_sha256(file_path)
    if not hmac.compare_digest(actual, expected):
        raise SecurityViolationError(f"Integrity check failed for '{file_path}': {actual} != {expected}.")
    return actual


def assert_safe_model_path(path: Path | str) -> Path:
    """Reject pickle-family model extensions to prevent arbitrary code execution."""
    p = Path(path)
    if p.suffix.lower() in BLOCKED_MODEL_EXTENSIONS:
        raise SecurityViolationError(
            f"Blocked unsafe serialization format '{p.suffix}' for '{p}'. "
            "Use JSON or NPZ (allow_pickle=False) artifacts only."
        )
    return p


def canonical_json_bytes(payload: Any) -> bytes:
    """Deterministic JSON serialization rejecting NaN/Infinity."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def write_json_atomic(path: Path | str, payload: Any, *, indent: int = 2) -> Path:
    """Write JSON atomically via temp file + replace, rejecting NaN/Inf."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=indent, sort_keys=False, ensure_ascii=True, allow_nan=False)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    tmp.replace(target)
    return target
