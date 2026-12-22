"""Atomic, integrity-verified storage for reproducible simulation run manifests."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from fireline.core.errors import IntegrityError
from fireline.core.security import canonical_json_bytes, canonical_sha256, resolve_safe_path

_TRACKED_PACKAGES: tuple[str, ...] = (
    "numpy",
    "scipy",
    "pydantic",
    "PyYAML",
    "jsonschema",
    "pandas",
    "scikit-learn",
    "lightgbm",
    "xgboost",
    "streamlit",
)


def collect_environment_metadata() -> dict[str, str]:
    """Capture local Python/OS/package versions without network calls."""
    env: dict[str, str] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for pkg in _TRACKED_PACKAGES:
        try:
            env[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            env[pkg] = "not_installed"
    return env


@dataclass(frozen=True)
class RunManifest:
    """Immutable provenance record for a single simulation or evaluation run."""

    run_id: str
    created_utc: str
    master_seed: int
    grid_spec: Mapping[str, Any]
    config_sha256: str
    input_sha256: Mapping[str, str]
    model_sha256: Mapping[str, str]
    environment: Mapping[str, str]
    extra: Mapping[str, Any]
    manifest_sha256: str

    def body_dict(self) -> dict[str, Any]:
        """Return manifest payload excluding the self-referential hash."""
        data = asdict(self)
        data.pop("manifest_sha256", None)
        return data

    def to_dict(self) -> dict[str, Any]:
        """Return full manifest dictionary including ``manifest_sha256``."""
        return asdict(self)


def build_manifest(
    *,
    run_id: str,
    master_seed: int,
    grid_spec: Mapping[str, Any],
    config_payload: Any,
    input_sha256: Mapping[str, str] | None = None,
    model_sha256: Mapping[str, str] | None = None,
    extra: Mapping[str, Any] | None = None,
    created_utc: str | None = None,
) -> RunManifest:
    """Construct a RunManifest with canonical self-hash and environment metadata."""
    timestamp = created_utc or datetime.now(timezone.utc).isoformat()
    body: dict[str, Any] = {
        "run_id": run_id,
        "created_utc": timestamp,
        "master_seed": master_seed,
        "grid_spec": dict(grid_spec),
        "config_sha256": canonical_sha256(config_payload),
        "input_sha256": dict(sorted((input_sha256 or {}).items())),
        "model_sha256": dict(sorted((model_sha256 or {}).items())),
        "environment": collect_environment_metadata(),
        "extra": dict(extra or {}),
    }
    digest = canonical_sha256(body)
    return RunManifest(**body, manifest_sha256=digest)


def atomic_write_bytes(target_path: Path, data: bytes) -> None:
    """Atomically write bytes via temp file + fsync + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target_path.parent, prefix=".tmp_", suffix=".fireline")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class ArtifactStore:
    """Confines run artifact reads/writes within a single base directory."""

    def __init__(self, base_dir: Path | str) -> None:
        self.base_dir = Path(base_dir).resolve(strict=False)

    def write_manifest(self, manifest: RunManifest, filename: str = "manifest.json") -> Path:
        """Atomically persist a RunManifest under ``<base_dir>/<run_id>/<filename>``."""
        target = resolve_safe_path(self.base_dir, Path(manifest.run_id) / filename)
        atomic_write_bytes(target, canonical_json_bytes(manifest.to_dict()))
        return target

    def load_manifest(self, run_id: str, filename: str = "manifest.json") -> RunManifest:
        """Load and verify integrity of a stored RunManifest."""
        target = resolve_safe_path(self.base_dir, Path(run_id) / filename)
        if not target.is_file():
            raise IntegrityError(f"Manifest file not found: '{target}'.")
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise IntegrityError(f"Manifest '{target}' is not valid JSON: {exc}") from exc

        if not isinstance(data, dict) or "manifest_sha256" not in data:
            raise IntegrityError(f"Manifest '{target}' is missing required fields.")

        recorded = data["manifest_sha256"]
        body = {k: v for k, v in data.items() if k != "manifest_sha256"}
        computed = canonical_sha256(body)
        if recorded != computed:
            raise IntegrityError(
                f"Manifest integrity check failed for '{target}': recorded {recorded}, computed {computed}."
            )
        return RunManifest(**data)
