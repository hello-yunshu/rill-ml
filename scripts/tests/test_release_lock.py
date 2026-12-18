from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[2]
VERSION = tomllib.loads((ROOT / "release-plan.toml").read_text())["stable"]["version"]
SPEC = importlib.util.spec_from_file_location(
    "release_lock", ROOT / "scripts/release_lock.py")
release_lock = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release_lock)


class ReleaseLockTests(unittest.TestCase):
    def document(self):
        return {
            "schema": release_lock.SCHEMA,
            "release_enabled": False,
            "target_version": "1.9.0",
            "protected_prepare_required": True,
            "protected_publish_required": True,
        }

    def test_default_lock_denies(self):
        admitted, reasons = release_lock.evaluate_lock(self.document(), "1.9.0")
        self.assertFalse(admitted)
        self.assertTrue(any("locked" in reason for reason in reasons))

    def test_missing_file_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            admitted, reasons = release_lock.check(Path(directory))
        self.assertFalse(admitted)
        self.assertTrue(any("release-control.json" in reason for reason in reasons))

    def test_wrong_schema_and_version_deny_even_if_enabled(self):
        doc = self.document()
        doc.update(release_enabled=True, schema="relaxed", target_version="1.8.0")
        admitted, reasons = release_lock.evaluate_lock(doc, "1.9.0")
        self.assertFalse(admitted)
        self.assertEqual(len(reasons), 2)

    def test_disabling_protected_approval_denies(self):
        for field in ("protected_prepare_required", "protected_publish_required"):
            with self.subTest(field=field):
                doc = self.document()
                doc.update(release_enabled=True, **{field: False})
                admitted, reasons = release_lock.evaluate_lock(doc, "1.9.0")
                self.assertFalse(admitted)

    def test_exact_enabled_version_admits_only_source_lock(self):
        doc = self.document()
        doc["release_enabled"] = True
        admitted, reasons = release_lock.evaluate_lock(doc, "1.9.0")
        self.assertTrue(admitted, reasons)

    def test_repository_lock_keeps_both_protected_approvals_required(self):
        doc = json.loads((ROOT / "release-control.json").read_text())
        self.assertIn(doc["release_enabled"], (True, False))
        self.assertEqual(doc["schema"], release_lock.SCHEMA)
        self.assertEqual(doc["target_version"], VERSION)
        self.assertIs(doc["protected_prepare_required"], True)
        self.assertIs(doc["protected_publish_required"], True)


if __name__ == "__main__":
    unittest.main()
