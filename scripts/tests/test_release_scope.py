from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("release_scope", ROOT / "scripts/release_scope.py")
scope_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = scope_module
spec.loader.exec_module(scope_module)


class ReleaseScopeTest(unittest.TestCase):
    def test_checked_in_scope_matches_generator(self) -> None:
        expected = scope_module.generate("1.9.0")
        actual = json.loads((ROOT / "release-scope.json").read_text(encoding="utf-8"))
        self.assertEqual(actual, expected)
        self.assertEqual(len(actual["stable_crates"]), 4)
        self.assertEqual(len(actual["runtime_targets"]), 13)
        self.assertEqual(actual["zig"]["production_pack_impl"], "rust")
        self.assertFalse(actual["zig"]["public_binary_assets"])
        self.assertIn("EXCLUDE_ALL_UNPUBLISHED_ADAPTIVE", actual["adaptive"]["decision"])

    def test_wrong_version_fails(self) -> None:
        with self.assertRaises(ValueError):
            scope_module.generate("1.9.1")


if __name__ == "__main__":
    unittest.main()
