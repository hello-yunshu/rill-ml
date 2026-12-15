from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "release_prepared_assets", ROOT / "scripts/release_prepared_assets.py"
)
assets = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = assets
spec.loader.exec_module(assets)

SOURCE = "a" * 40
WORKFLOW = "b" * 40
SCOPE = "c" * 64
PREFLIGHT = "d" * 64
WORKFLOW_SCOPE = "e" * 64


class PreparedAssetsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "runtime").write_bytes(b"runtime")
        (self.root / "model").write_bytes(b"model")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def build(self):
        return assets.build(
            self.root, ["runtime", "model"], version="1.9.0",
            source_sha=SOURCE, workflow_sha=WORKFLOW, scope_sha256=SCOPE,
            workflow_scope_sha256=WORKFLOW_SCOPE,
            preflight_sha256=PREFLIGHT,
        )

    def test_build_binds_bytes_and_identity(self) -> None:
        manifest = self.build()
        self.assertEqual([a["path"] for a in manifest["assets"]], ["model", "runtime"])
        self.assertEqual(manifest["assets"][1]["sha256"], hashlib.sha256(b"runtime").hexdigest())
        assets.verify(self.root, manifest, source_sha=SOURCE, workflow_sha=WORKFLOW,
                      version="1.9.0", scope_sha256=SCOPE,
                      workflow_scope_sha256=WORKFLOW_SCOPE, preflight_sha256=PREFLIGHT)

    def test_changed_payload_fails(self) -> None:
        manifest = self.build()
        (self.root / "runtime").write_bytes(b"Runtime")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            assets.verify(self.root, manifest)

    def test_missing_payload_fails(self) -> None:
        manifest = self.build()
        (self.root / "model").unlink()
        with self.assertRaisesRegex(ValueError, "missing prepared asset"):
            assets.verify(self.root, manifest)

    def test_identity_mismatch_fails(self) -> None:
        manifest = self.build()
        with self.assertRaisesRegex(ValueError, "release_source_sha mismatch"):
            assets.verify(self.root, manifest, source_sha="d" * 40)
        with self.assertRaisesRegex(ValueError, "release_workflow_sha mismatch"):
            assets.verify(self.root, manifest, workflow_sha="e" * 40)
        with self.assertRaisesRegex(ValueError, "version mismatch"):
            assets.verify(self.root, manifest, version="1.9.1")
        with self.assertRaisesRegex(ValueError, "scope_sha256 mismatch"):
            assets.verify(self.root, manifest, scope_sha256="f" * 64)
        with self.assertRaisesRegex(ValueError, "preflight_sha256 mismatch"):
            assets.verify(self.root, manifest, preflight_sha256="e" * 64)
        with self.assertRaisesRegex(ValueError, "workflow_scope_sha256 mismatch"):
            assets.verify(self.root, manifest, workflow_scope_sha256="f" * 64)

    def test_missing_preflight_binding_fails(self) -> None:
        manifest = self.build()
        del manifest["preflight_sha256"]
        with self.assertRaisesRegex(ValueError, "preflight_sha256"):
            assets.verify(self.root, manifest)

    def test_missing_workflow_scope_binding_fails(self) -> None:
        manifest = self.build()
        del manifest["workflow_scope_sha256"]
        with self.assertRaisesRegex(ValueError, "workflow_scope_sha256"):
            assets.verify(self.root, manifest)

    def test_path_escape_and_duplicates_fail(self) -> None:
        manifest = self.build()
        manifest["assets"].append(dict(manifest["assets"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            assets.verify(self.root, manifest)
        manifest = self.build()
        manifest["assets"][0]["path"] = "../outside"
        with self.assertRaisesRegex(ValueError, "unsafe asset path"):
            assets.verify(self.root, manifest)

    def test_empty_and_missing_file_set_fail(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one"):
            assets.build(self.root, [], version="1.9.0", source_sha=SOURCE,
                         workflow_sha=WORKFLOW, scope_sha256=SCOPE,
                         workflow_scope_sha256=WORKFLOW_SCOPE,
                         preflight_sha256=PREFLIGHT)
        with self.assertRaisesRegex(ValueError, "missing or empty"):
            assets.build(self.root, ["absent"], version="1.9.0", source_sha=SOURCE,
                         workflow_sha=WORKFLOW, scope_sha256=SCOPE,
                         workflow_scope_sha256=WORKFLOW_SCOPE,
                         preflight_sha256=PREFLIGHT)


if __name__ == "__main__":
    unittest.main()
