from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[2]
VERSION = tomllib.loads((ROOT / "release-plan.toml").read_text())["stable"]["version"]
spec = importlib.util.spec_from_file_location("release_scope", ROOT / "scripts/release_scope.py")
scope_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = scope_module
spec.loader.exec_module(scope_module)


class ReleaseScopeTest(unittest.TestCase):
    def test_checked_in_scope_matches_generator(self) -> None:
        expected = scope_module.generate(VERSION)
        actual = json.loads((ROOT / "release-scope.json").read_text(encoding="utf-8"))
        self.assertEqual(actual, expected)
        plan = tomllib.loads((ROOT / "release-plan.toml").read_text())["stable"]
        self.assertEqual(len(actual["stable_crates"]), len(plan["crates"]))
        self.assertEqual(len(actual["runtime_targets"]), 14)
        self.assertEqual(len(actual["release_files"]), 27)
        paths = {item["path"] for item in actual["release_files"]}
        for crate in plan["crates"]:
            self.assertIn(f"crates/{crate}-{VERSION}.crate", paths)
        self.assertIn(f"rill-runtime-{VERSION}-ohos-aarch64", paths)
        self.assertIn("ohos-index.json", paths)
        self.assertIn(f"rill-runtime-{VERSION}-macos-aarch64.unsigned.json", paths)
        self.assertEqual(sum(item["github_release"] for item in actual["release_files"]), 22)
        ohos = next(item for item in actual["runtime_targets"] if item["triple"] == "aarch64-unknown-linux-ohos")
        self.assertFalse(ohos["stable_runtime"])
        self.assertTrue(ohos["published_asset"])
        self.assertEqual(actual["macos_runtime_signing"], "unsigned_not_notarized_frozen_policy")
        self.assertEqual(actual["zig"]["production_pack_impl"], "rust")
        self.assertFalse(actual["zig"]["public_binary_assets"])
        self.assertIn("EXCLUDE_ALL_UNPUBLISHED_ADAPTIVE", actual["adaptive"]["decision"])

    def test_prepared_file_set_is_exact(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "dist"
            for item in scope_module.generate(VERSION)["release_files"]:
                path = root / item["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(item["path"].encode())
            scope = scope_module.generate(VERSION)
            scope_module.verify_prepared_files(scope, root)
            (root / "unexpected-index-payload.json").write_bytes(b"stray")
            with self.assertRaisesRegex(ValueError, "unexpected files"):
                scope_module.verify_prepared_files(scope, root)

    def test_wrong_version_fails(self) -> None:
        with self.assertRaises(ValueError):
            scope_module.generate("1.9.1")


if __name__ == "__main__":
    unittest.main()
