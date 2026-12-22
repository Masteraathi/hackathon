"""Security and integrity primitives for offline local execution.

Provides:
- Strict path-traversal containment within an authorized base directory.
- Streaming SHA-256 computation and constant-time checksum verification.
- Deterministic canonical JSON serialization and hashing.
- Unsafe model serialization extension screening (pickle-family blocked by default).
"""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from typing import Any

from fireline.core.errors import IntegrityError, ModelLoadError, PathSecurityError

# Arbitrary-code-execution serialization formats blocked by default for external models.
BLOCKED_MODEL_EXTENSIONS: frozenset[str] = frozenset(
    {".pkl", ".pickle", ".joblib", ".dill", ".cloudpickle"}
)

_HASH_CHUNK_BYTES = 1024 * 1024


def resolve_safe_path(base_dir: Path | str, candidate: Path | str) -> Path:
    """Resolve ``candidate`` inside ``base_dir`` and reject traversal or symlink escapes.

    Raises PathSecurityError if the resolved path is not equal to or inside
    the resolved ``base_dir``.
    """
    base = Path(base_dir).resolve(strict=False)
    cand_path = Path(candidate)
    if "\x00" in str(cand_path):
        raise PathSecurityError("Path contains null byte.")

    resolved = cand_path.resolve(strict=False) if cand_path.is_absolute() else (base / cand_path).resolve(strict=False)
    try:
        resolved.relative_to(base)
    except ValueError as exc:
        raise PathSecurityError(
            f"Resolved path '{resolved}' escapes authorized directory '{base}'."
        ) from exc
    return resolved


def compute_sha256(file_path: Path | str) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a local file."""
    path = Path(file_path)
    if not path.is_file():
        raise IntegrityError(f"Cannot hash missing or non-file path: '{path}'.")
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_sha256(file_path: Path | str, expected_hex: str) -> str:
    """Verify file SHA-256 digest using constant-time comparison.

    Returns the verified lowercase hex digest, or raises IntegrityError.
    """
    if not isinstance(expected_hex, str):
        raise IntegrityError("Expected SHA-256 digest must be a hex string.")
    expected = expected_hex.strip().lower()
    if len(expected) != 64 or any(ch not in "0123456789abcdef" for ch in expected):
        raise IntegrityError(f"Expected SHA-256 digest is not valid 64-char hex: {expected_hex!r}")

    actual = compute_sha256(file_path)
    if not hmac.compare_digest(actual, expected):
        raise IntegrityError(
            f"SHA-256 mismatch for '{file_path}': expected {expected}, got {actual}."
        )
    return actual


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize a JSON-compatible value into deterministic canonical UTF-8 bytes."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(payload: Any) -> str:
    """Return SHA-256 hex digest of canonically serialized JSON data."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def assert_safe_model_extension(model_path: Path | str) -> None:
    """Reject pickle-family model extensions to prevent arbitrary code execution."""
    suffix = Path(model_path).suffix.lower()
    if suffix in BLOCKED_MODEL_EXTENSIONS:
        raise ModelLoadError(
            f"Refusing to load unsafe serialized model extension '{suffix}' from '{model_path}'. "
            "Use native LightGBM text or XGBoost JSON/UBJ artifacts instead."
        )
