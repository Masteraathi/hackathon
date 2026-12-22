"""Unit tests for security guards, strict config loading, schema validation, and manifests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fireline.core.errors import (
    ConfigValidationError,
    IntegrityError,
    ModelLoadError,
    PathSecurityError,
    SchemaValidationError,
)
from fireline.core.grid import GridSpec
from fireline.core.security import (
    assert_safe_model_extension,
    canonical_sha256,
    compute_sha256,
    resolve_safe_path,
    verify_sha256,
)
from fireline.io.artifact_store import ArtifactStore, build_manifest
from fireline.io.config_loader import GridConfig, load_strict_config
from fireline.io.schema_validator import validate_grid_array, validate_json_schema


class TestSecurityAndIO(unittest.TestCase):
    def test_path_traversal_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "sandbox"
            base.mkdir()
            safe = resolve_safe_path(base, "sub/file.yaml")
            self.assertTrue(str(safe).startswith(str(base.resolve())))

            with self.assertRaises(PathSecurityError):
                resolve_safe_path(base, "../outside.yaml")
            with self.assertRaises(PathSecurityError):
                resolve_safe_path(base, Path(tmp) / "other.yaml")
            with self.assertRaises(PathSecurityError):
                resolve_safe_path(base, "bad\x00name.yaml")

    def test_sha256_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "sample.bin"
            fp.write_bytes(b"fireline-offline-integrity")
            digest = compute_sha256(fp)
            self.assertEqual(verify_sha256(fp, digest), digest)
            self.assertEqual(verify_sha256(fp, digest.upper()), digest)

            wrong = "0" * 64
            with self.assertRaises(IntegrityError):
                verify_sha256(fp, wrong)
            with self.assertRaises(IntegrityError):
                verify_sha256(fp, "not-a-hash")

    def test_unsafe_model_extensions_blocked(self) -> None:
        for ext in (".pkl", ".pickle", ".joblib", ".dill", ".cloudpickle"):
            with self.assertRaises(ModelLoadError):
                assert_safe_model_extension(f"model{ext}")
        assert_safe_model_extension("model.txt")
        assert_safe_model_extension("model.json")
        assert_safe_model_extension("model.ubj")

    def test_strict_config_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "grid.yaml"
            cfg_path.write_text("rows: 64\ncols: 64\ncell_size_m: 100.0\nstep_minutes: 10\n", encoding="utf-8")
            cfg = load_strict_config(tmp, "grid.yaml", GridConfig)
            self.assertEqual((cfg.rows, cfg.cols, cfg.cell_size_m, cfg.step_minutes), (64, 64, 100.0, 10))

            bad_path = Path(tmp) / "bad.yaml"
            bad_path.write_text("rows: 64\nunknown_field: 99\n", encoding="utf-8")
            with self.assertRaises(ConfigValidationError):
                load_strict_config(tmp, "bad.yaml", GridConfig)

    def test_grid_array_and_json_schema_validation(self) -> None:
        grid = GridSpec(rows=8, cols=8)
        arr = np.zeros((8, 8), dtype=np.float32)
        validate_grid_array(arr, grid, allowed_dtypes=[np.float32, np.float64])

        with self.assertRaises(SchemaValidationError):
            validate_grid_array(np.zeros((8, 7)), grid)
        with self.assertRaises(SchemaValidationError):
            validate_grid_array(np.zeros((8, 8), dtype=np.int32), grid, allowed_dtypes=[np.float32])

        nan_arr = arr.copy()
        nan_arr[0, 0] = np.nan
        with self.assertRaises(SchemaValidationError):
            validate_grid_array(nan_arr, grid)

        inf_arr = arr.copy()
        inf_arr[0, 0] = np.inf
        with self.assertRaises(SchemaValidationError):
            validate_grid_array(inf_arr, grid)

        schema = {
            "type": "object",
            "required": ["id"],
            "additionalProperties": False,
            "properties": {"id": {"type": "string"}},
        }
        validate_json_schema({"id": "ok"}, schema)
        with self.assertRaises(SchemaValidationError):
            validate_json_schema({"id": 123}, schema)
        with self.assertRaises(SchemaValidationError):
            validate_json_schema({"id": "ok", "extra": True}, schema)

    def test_manifest_roundtrip_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ArtifactStore(tmp)
            manifest = build_manifest(
                run_id="run_001",
                master_seed=42,
                grid_spec={"rows": 64, "cols": 64, "cell_size_m": 100.0, "step_minutes": 10},
                config_payload={"b": 2, "a": 1},
                input_sha256={"layer": "a" * 64},
            )
            self.assertEqual(manifest.config_sha256, canonical_sha256({"a": 1, "b": 2}))

            path = store.write_manifest(manifest)
            loaded = store.load_manifest("run_001")
            self.assertEqual(loaded.manifest_sha256, manifest.manifest_sha256)
            self.assertEqual(loaded.master_seed, 42)

            # Tamper with stored manifest and confirm integrity check fails loudly.
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw["master_seed"] = 999
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(IntegrityError):
                store.load_manifest("run_001")

            with self.assertRaises(PathSecurityError):
                store.load_manifest("../escape")


if __name__ == "__main__":
    unittest.main()
