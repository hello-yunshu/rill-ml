from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("release_licenses", ROOT / "scripts/release_licenses.py")
licenses = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = licenses
spec.loader.exec_module(licenses)


def package(package_id: str, name: str, directory: Path) -> dict:
    return {
        "id": package_id,
        "name": name,
        "version": "1.0.0",
        "license": "MIT",
        "manifest_path": str(directory / "Cargo.toml"),
        "source": "registry+test",
        "repository": None,
    }


class RuntimeLicenseTest(unittest.TestCase):
    def test_runtime_closure_excludes_dev_and_build_only_edges(self) -> None:
        metadata = {
            "packages": [
                {"id": "runtime", "name": "rill-runtime", "features": {"default": ["wasm"]}},
                {"id": "wasmtime", "name": "wasmtime"},
                {"id": "tool", "name": "generator"},
                {"id": "tests", "name": "dev-only"},
            ],
            "resolve": {"nodes": [
                {"id": "runtime", "deps": [
                    {"pkg": "wasmtime", "dep_kinds": [{"kind": None}]},
                    {"pkg": "tool", "dep_kinds": [{"kind": "build"}]},
                    {"pkg": "tests", "dep_kinds": [{"kind": "dev"}]},
                ]},
                {"id": "wasmtime", "deps": []},
                {"id": "tool", "deps": []},
                {"id": "tests", "deps": []},
            ]},
        }
        selected = licenses.runtime_packages(metadata)
        self.assertEqual(set(selected), {"wasmtime"})

    def test_collection_copies_text_and_records_digests(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            registry = root / "registry"
            dependency = registry / "dependency-1.0.0"
            dependency.mkdir(parents=True)
            (dependency / "Cargo.toml").write_text("[package]\n", encoding="utf-8")
            (dependency / "LICENSE-MIT").write_text("permission notice\n", encoding="utf-8")
            runtime = package("runtime", "rill-runtime", root)
            other = package("dep", "dependency", dependency)
            metadata = {
                "packages": [runtime, other],
                "resolve": {"nodes": [
                    {"id": "runtime", "deps": [{"pkg": "dep", "dep_kinds": [{"kind": None}]}]},
                    {"id": "dep", "deps": []},
                ]},
            }
            output = root / "dist/runtime-licenses"
            manifest = licenses.collect(metadata, output)
            self.assertEqual(manifest["package_count"], 1)
            copied = output / "dependency-1.0.0/LICENSE-MIT"
            self.assertEqual(copied.read_text(encoding="utf-8"), "permission notice\n")
            record = manifest["packages"][0]["files"][0]
            self.assertEqual(record["sha256"], hashlib.sha256(copied.read_bytes()).hexdigest())

    def test_missing_license_text_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dependency = root / "dependency"
            dependency.mkdir()
            (dependency / "Cargo.toml").write_text("[package]\n", encoding="utf-8")
            runtime = package("runtime", "rill-runtime", root)
            other = package("dep", "dependency", dependency)
            metadata = {
                "packages": [runtime, other],
                "resolve": {"nodes": [
                    {"id": "runtime", "deps": [{"pkg": "dep", "dep_kinds": [{"kind": None}]}]},
                    {"id": "dep", "deps": []},
                ]},
            }
            with self.assertRaisesRegex(ValueError, "missing license/notice"):
                licenses.collect(metadata, root / "dist")

    def test_published_stable_crates_include_license_files(self) -> None:
        # Structural companion to `cargo package --list`, checked in CI before
        # publication. The files must exist at the crate roots.
        for crate in (
            "rill-runtime",
            "rill-runtime-protocol",
            "rill-handler-api",
            "rill-intelligence",
        ):
            directory = ROOT / "crates" / crate
            self.assertTrue((directory / "LICENSE-MIT").is_file(), crate)
        self.assertTrue((ROOT / "LICENSE-MIT").is_file())
        sources = json.loads((ROOT / "scripts/release-licenses/UPSTREAM_SOURCES.json").read_text())
        self.assertEqual(len(sources["sources"]), 3)


if __name__ == "__main__":
    unittest.main()
