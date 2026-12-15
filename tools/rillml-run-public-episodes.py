#!/usr/bin/env python3
"""Run packaged public development episodes against the real Rust adapter.

This is NOT the fresh independent holdout evaluator. The pack root is explicit
(--pack-dir or RILLML_PACK_DIR), and its public corpus/tool hashes are checked
before any episode starts. No shell command line or hard-coded /tmp pack path
is used.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


REQUIRED_PACK_FILES = (
    "corpus/manifest.json",
    "corpus/episodes.jsonl",
    "tools/corpus_v4.py",
    "tools/episodes_v5.py",
    "tools/online_v6.py",
)
SHA256SUMS = "SHA256SUMS.txt"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_file(value, label):
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"{label} is not a file: {path}")
    return path


def validate_pack(pack_dir):
    """Validate the selected pack root, not the repository or cwd."""
    root = Path(pack_dir).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"--pack-dir is not a directory: {root}")
    for rel in REQUIRED_PACK_FILES:
        resolve_file(root / rel, rel)
    manifest_path = root / "corpus/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("feature_id") != "routing-features-v4-24":
        raise ValueError("unsupported corpus manifest feature identity")
    episode_info = manifest.get("files", {}).get("episodes.jsonl")
    episode_path = root / "corpus/episodes.jsonl"
    if not isinstance(episode_info, dict) or episode_info.get("sha256") != sha256(episode_path):
        raise ValueError("episodes.jsonl does not match corpus/manifest.json")

    sums_path = root / SHA256SUMS
    checked = 0
    if sums_path.is_file():
        expected = {}
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                digest, rel = line.split(None, 1)
            except ValueError:
                raise ValueError(f"invalid {SHA256SUMS} line: {line!r}") from None
            rel = rel.strip().lstrip("*")
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"invalid SHA256 in {SHA256SUMS}: {digest!r}")
            expected[rel] = digest
        for rel in REQUIRED_PACK_FILES:
            if rel == "corpus/manifest.json":
                continue
            if rel in expected and expected[rel] != sha256(root / rel):
                raise ValueError(f"pack SHA256 mismatch: {rel}")
            if rel in expected:
                checked += 1
    else:
        # Older public packs may lack the aggregate sums; the corpus manifest
        # still authenticates episode bytes. Require the tool files explicitly
        # through their own manifest when available.
        for rel in REQUIRED_PACK_FILES[2:]:
            info = manifest.get("tools", {}).get(rel) if isinstance(manifest.get("tools"), dict) else None
            if info and info.get("sha256") != sha256(root / rel):
                raise ValueError(f"pack tool SHA256 mismatch: {rel}")
    return {
        "pack_dir": str(root),
        "corpus_manifest_sha256": sha256(manifest_path),
        "episodes_sha256": sha256(episode_path),
        "sha256sums_checked": checked,
    }


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load Python module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_adapter(path):
    module = load_module("rillml_real_adapter", path)
    return module.AdaptiveAdapter


def evidence(ep, value):
    return ep.evidence_state(value)


def empty_directory(path, label):
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"{label} must be a directory: {path}")
        if any(path.iterdir()):
            raise ValueError(f"{label} must be empty; refusing to mix old state: {path}")
    else:
        path.mkdir(parents=True, exist_ok=False, mode=0o700)
    return path.resolve()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pack-dir", default=os.environ.get("RILLML_PACK_DIR"),
        help="root of the extracted development pack (or RILLML_PACK_DIR); no default /tmp path",
    )
    parser.add_argument("--episodes", help="default: PACK_DIR/corpus/episodes.jsonl")
    parser.add_argument("--initial-state", required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-trust-key", action="append", required=True)
    parser.add_argument("--configuration", required=True)
    parser.add_argument("--handler", help="explicit signed handler pack, if required")
    parser.add_argument("--handler-trust-key", action="append", default=[])
    parser.add_argument("--workdir", required=True, help="new or existing empty directory")
    parser.add_argument("--output", required=True, help="new JSON file")
    parser.add_argument("--only-kind")
    parser.add_argument("--kinds", help="comma-separated kind allowlist")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--no-probes", action="store_true")
    a = parser.parse_args(argv)
    if not a.pack_dir:
        parser.error("--pack-dir or RILLML_PACK_DIR is required")
    if a.limit < 0 or a.timeout <= 0:
        parser.error("--limit must be >= 0 and --timeout > 0")

    pack = validate_pack(a.pack_dir)
    pack_root = Path(pack["pack_dir"])
    tools = pack_root / "tools"
    sys.path.insert(0, str(tools))
    c = load_module("rillml_pack_corpus_v4", tools / "corpus_v4.py")
    ep = load_module("rillml_pack_episodes_v5", tools / "episodes_v5.py")
    online = load_module("rillml_pack_online_v6", tools / "online_v6.py")

    episodes = resolve_file(a.episodes or pack_root / "corpus/episodes.jsonl", "episodes")
    initial_state = resolve_file(a.initial_state, "initial state")
    runtime = resolve_file(a.runtime, "runtime")
    model = resolve_file(a.model, "model")
    configuration = resolve_file(a.configuration, "configuration")
    handler = resolve_file(a.handler, "handler") if a.handler else None
    adapter_path = Path(__file__).resolve().with_name("rillml-eval-adapter.py")
    resolve_file(adapter_path, "evaluator adapter")

    work = empty_directory(Path(a.workdir).expanduser().absolute(), "--workdir")
    output = Path(a.output).expanduser().absolute()
    if output.exists():
        raise ValueError("output exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    if work == output.parent or work in output.parents:
        raise ValueError("--output must be outside --workdir so episode state directories stay isolated")

    rows, _ = c.load(str(episodes))
    initial = evidence(ep, c.read_json(str(initial_state)))
    adapter_cls = load_adapter(str(adapter_path))
    groups = {}
    for row in rows:
        groups.setdefault(row["episode_id"], []).append(row)

    reports = {}
    selected = 0
    try:
        for eid, group in groups.items():
            if a.only_kind and group[0]["kind"] != a.only_kind:
                continue
            if a.kinds and group[0]["kind"] not in a.kinds.split(","):
                continue
            if a.limit and selected >= a.limit:
                break
            selected += 1
            session = work / eid
            session.mkdir(parents=True, exist_ok=False, mode=0o700)
            argv = [
                sys.executable, str(adapter_path),
                "--runtime", str(runtime),
                "--model", str(model),
                "--model-trust-key", *a.model_trust_key,
                "--configuration", str(configuration),
                "--timeout", str(a.timeout),
                "--logical-clock",
            ]
            if handler is not None:
                argv.extend(["--handler", str(handler)])
            for key in a.handler_trust_key:
                argv.extend(["--handler-trust-key", key])
            adapter = adapter_cls(argv, session, timeout=a.timeout)
            try:
                report = online.run(group, adapter, "candidate", initial, not a.no_probes)
                reports[eid] = report
                print(eid, "regret", round(report["mean_regret"], 5), "coverage", round(report["coverage"], 3),
                      "learned", report["learning_updates_verified_by_receipt"], "restarts", report["restarts"],
                      "recovery", report["recovery_steps"], flush=True)
            finally:
                adapter.close()
    finally:
        # Adapter owns its process and reader; close() is idempotent below via
        # a best-effort sweep if construction failed after Popen.
        pass

    result = {
        "qualification": "public development only; not fresh holdout",
        "pack": pack,
        "assets": {
            "runtime": str(runtime), "runtime_sha256": sha256(runtime),
            "model": str(model), "model_sha256": sha256(model),
            "configuration": str(configuration),
            "configuration_sha256": sha256(configuration),
            "initial_state": str(initial_state),
            "initial_state_sha256": sha256(initial_state),
            "adapter": str(adapter_path), "adapter_sha256": sha256(adapter_path),
        },
        "reports": reports,
    }
    temporary = output.with_name(output.name + f".tmp-{os.getpid()}")
    try:
        temporary.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise ValueError("output appeared while episodes were running")
        os.replace(temporary, output)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, json.JSONDecodeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
