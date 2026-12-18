#!/usr/bin/env python3
"""Independent acceptance for the stable base edition (v3).

The neural edition has its own promotion path (evidence/dev3). The stable base
edition must stay installable and safe with no experimental model at all, so
this entry point measures that path on its own instead of borrowing the neural
results. The required items are fixed by the reviewed spec in
``check_evidence.BASE_*``; this file only produces them:

* ``default_off`` — the runtime refuses to start without the explicit
  ``--enabled`` opt-in even when every other argument is valid;
* four cargo tests that must each run exactly one named test (a mistyped test
  name, a zero-match filter or an ignored test is a failure, not a pass);
* ``upgrade_rollback`` — the same two production tests that prove schema
  migration and previous-good rollback;
* ``preflight`` — regenerated from the committed protocol (no private input)
  and archived inside the repository;
* ``no_experimental_model_shipped`` — the staged stable package is scanned by
  content, with renamed-copy and extension-swap negative cases;
* ``api_protocol_compat`` and ``security_profile`` — the reviewed repository
  scripts, recorded with their exact command and output digest.

Every check records the command it ran and its exit code. Missing artifacts make
the record FAIL/BLOCKED; nothing is inferred.

Usage::

    base_acceptance.py --repo . --out research/1.10-intelligence/evidence/base/BASE.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_evidence  # noqa: E402  (shared code-tree binding)

SCHEMA = "rillml-base-acceptance-v3"
RUNTIME = Path("target/debug/rill-intelligence-runtime")
TEST_TARGET = "intelligence_runtime"
CARGO_TESTS = {
    "bad_model_digest_fails_closed": ("bad_model_digest_fails_closed",),
    "legacy_state_migrates": (
        "legacy_v1_handler_state_migrates_on_restore",
        "legacy_v2_handler_state_migrates_on_restore",
    ),
    "restart_preserves_learning": ("real_process_restart_preserves_learning",),
    "corrupt_state_keeps_previous_good": (
        "corrupt_state_is_rejected_and_previous_good_is_kept",
    ),
    "upgrade_rollback": (
        "legacy_v2_handler_state_migrates_on_restore",
        "corrupt_snapshot_file_is_rejected_without_overwrite",
    ),
    "model_size_capped": ("oversized_model_is_rejected",),
}
REVIEWED_COMMANDS = {
    "api_protocol_compat": "python3 scripts/check_wit_abi.py",
    "security_profile": (
        "python3 scripts/check_runtime_security_profile.py "
        "--target x86_64-unknown-linux-gnu"
    ),
}
PREFLIGHT_COMMAND = (
    "tools/rillml-intelligence-suite/target/release/rillml-intelligence-suite "
    "reliability --protocol research/1.10-intelligence/protocol/protocol.json "
    "--out research/1.10-intelligence/evidence/base/preflight.json"
)
SUITE = Path("tools/rillml-intelligence-suite/target/release/rillml-intelligence-suite")
PREFLIGHT_SECTIONS = ("lifecycle", "isolation", "feedback_attacks", "resources")
STAGED_FILES = (
    "models/example-default/manifest.json",
    "models/example-default/model.json",
    "models/example-default/PROVENANCE.md",
    "release-plan.toml",
)
EXPERIMENTAL_MARKERS = (
    b"tiny_mlp_residual",
    b"mlp_capacity_small",
    b"mlp_capacity_large",
    b"rillml-intelligence-run-v1",
    b"rillml-intelligence-export",
)
SUMMARY = re.compile(
    r"^test result: ok\. (?P<passed>\d+) passed; (?P<failed>\d+) failed; "
    r"(?P<ignored>\d+) ignored; (?P<measured>\d+) measured; "
    r"(?P<filtered_out>\d+) filtered out"
)


class AcceptanceError(Exception):
    pass


def sha_bytes(payload: bytes) -> str:
    return check_evidence.digest_text(payload)


def sha(path: Path) -> str:
    return check_evidence.digest(path)


def run(command: list[str], cwd: Path, timeout: int = 1800) -> dict:
    environment = dict(os.environ)
    environment.setdefault("CARGO_TERM_COLOR", "never")
    completed = subprocess.run(
        command, cwd=cwd, capture_output=True, text=True, env=environment, timeout=timeout
    )
    return {
        "command": " ".join(command),
        "exit_code": completed.returncode,
        "output": completed.stdout + completed.stderr,
    }


def shell(command: str, cwd: Path, timeout: int = 1800) -> dict:
    return run(command.split(), cwd, timeout)


def parse_cargo_test_output(text: str, test_name: str) -> dict:
    """Require evidence that exactly this test ran and passed.

    ``cargo test`` exits 0 when the filter matches nothing, and it also exits 0
    when the matched test is ignored, so the exit code alone can never prove a
    check ran. A mistyped test name therefore has to fail here.
    """
    observed = [
        line.strip()
        for line in text.splitlines()
        if line.strip().startswith("test ") and line.strip()[5:].startswith(test_name)
    ]
    if not observed:
        raise AcceptanceError(f"test {test_name} did not run (filter matched nothing)")
    if not any(line.endswith("ok") for line in observed):
        raise AcceptanceError(f"test {test_name} did not report ok")
    summary = None
    for line in text.splitlines():
        match = SUMMARY.match(line.strip())
        if match:
            summary = match.groupdict()
    if summary is None:
        raise AcceptanceError("cargo test summary line missing or unparseable")
    metrics = {key: int(value) for key, value in summary.items()}
    if metrics["passed"] != 1:
        raise AcceptanceError(f"expected exactly one passing test, saw {metrics['passed']}")
    if metrics["failed"] != 0:
        raise AcceptanceError("a test failed")
    if metrics["ignored"] != 0 or metrics["measured"] != 0:
        raise AcceptanceError("the test was ignored or measured away")
    return metrics


def cargo_tests(repo: Path, name: str, tests: tuple[str, ...]) -> dict:
    commands: list[str] = []
    metrics: list[dict] = []
    failure: str | None = None
    for test in tests:
        command = [
            "cargo",
            "test",
            "-p",
            "rill-runtime",
            "--test",
            TEST_TARGET,
            test,
            "--",
            "--exact",
        ]
        result = run(command, repo)
        commands.append(" ".join(command))
        if result["exit_code"] != 0:
            failure = f"{test}: cargo exited {result['exit_code']}"
            break
        try:
            metrics.append({"exit_code": 0, **parse_cargo_test_output(result["output"], test)})
        except AcceptanceError as error:
            failure = f"{test}: {error}"
            break
    payload = {
        "name": name,
        "passed": failure is None,
        "commands": commands,
        "test_names": list(tests),
        "metrics": metrics,
    }
    if failure:
        payload["reason"] = failure
    return payload


def runtime_digest(path: Path) -> str:
    """Byte-exact digest: the runtime pins the model by its on-disk bytes."""
    return check_evidence.raw_digest(path)


def display_command(command: list[str], repo: Path) -> str:
    """Record a command without the generation host's absolute paths."""
    root = str(repo.resolve())
    temporary = str(Path(tempfile.gettempdir()).resolve())
    shown: list[str] = []
    for token in command:
        text = str(token)
        if text == root or text.startswith(root + os.sep):
            text = Path(text).relative_to(root).as_posix()
        elif text.startswith(temporary + os.sep):
            text = "<tmp>" + text[len(temporary) :]
        shown.append(text)
    return " ".join(shown)


def default_off(repo: Path) -> dict:
    binary = repo / RUNTIME
    model = repo / "models" / "example-default" / "model.json"
    if not binary.is_file():
        return {"name": "default_off", "passed": False, "reason": f"runtime missing: {binary}"}
    with tempfile.TemporaryDirectory() as directory:
        state = Path(directory) / "state"
        command = [
            str(binary),
            "--model",
            str(model),
            "--model-sha256",
            runtime_digest(model),
            "--state-dir",
            str(state),
        ]
        result = run(command, repo, timeout=120)
        written = state.exists()
    message = result["output"].strip().splitlines()[-1] if result["output"].strip() else ""
    passed = (
        result["exit_code"] != 0 and "requires --enabled" in result["output"] and not written
    )
    return {
        "name": "default_off",
        "passed": passed,
        "arguments_complete": True,
        "state_written": written,
        "exit_code": result["exit_code"],
        "command": display_command(command, repo),
        "message": message,
    }


def preflight(repo: Path, out_dir: Path) -> dict:
    suite = repo / SUITE
    protocol = repo / "research" / "1.10-intelligence" / "protocol" / "protocol.json"
    artifact = out_dir / "preflight.json"
    if not suite.is_file():
        return {
            "name": "preflight",
            "passed": False,
            "reason": f"suite binary missing: {SUITE} (build the research suite first)",
        }
    command = [
        str(SUITE),
        "reliability",
        "--protocol",
        str(protocol),
        "--out",
        str(artifact),
    ]
    result = run(command, repo, timeout=1800)
    if result["exit_code"] != 0 or not artifact.is_file():
        return {"name": "preflight", "passed": False, "reason": "preflight regeneration failed"}
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    sections = {
        key: isinstance(payload.get(key), dict) and payload[key].get("passed") is True
        for key in PREFLIGHT_SECTIONS
    }
    return {
        "name": "preflight",
        "passed": all(sections.values()),
        "sections": sections,
        "path": str(artifact.relative_to(repo)),
        "sha256": sha(artifact),
        "reproduce": PREFLIGHT_COMMAND,
        "verifiable_without_private_inputs": True,
        "inputs": {
            "protocol": str(protocol.relative_to(repo)),
            "protocol_sha256": sha(protocol),
        },
    }


def scan_for_experimental_weights(root: Path) -> list[str]:
    """Content scan: a renamed or re-extensioned export is still caught."""
    hits: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        data = path.read_bytes()
        for marker in EXPERIMENTAL_MARKERS:
            if marker in data:
                hits.append(str(path.relative_to(root)))
                break
    return hits


def stage_package(repo: Path, destination: Path) -> list[dict]:
    files: list[dict] = []
    for relative in STAGED_FILES:
        source = repo / relative
        if not source.is_file():
            raise AcceptanceError(f"staged package input missing: {relative}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        files.append(
            {"path": relative, "sha256": sha(target), "bytes": target.stat().st_size}
        )
    return files


def package_isolation(repo: Path, out_dir: Path) -> dict:
    manifest_path = out_dir / "stable-package.json"
    with tempfile.TemporaryDirectory() as directory:
        staged = Path(directory) / "package"
        staged.mkdir()
        try:
            files = stage_package(repo, staged)
        except AcceptanceError as error:
            return {"name": "no_experimental_model_shipped", "passed": False, "reason": str(error)}
        # The staged tree must also carry the default model metadata, and it must
        # be free of any experimental export before the negative cases run.
        default_model = (staged / "models" / "example-default" / "model.json").is_file()
        clean_hits = scan_for_experimental_weights(staged)
        positive_passed = not clean_hits and default_model

        renamed_hits: list[str] = []
        swapped_hits: list[str] = []
        for name, suffix in (("residual-weights.dat", ".dat"), ("residual-weights.bin", ".bin")):
            probe_root = Path(directory) / f"negative{suffix}"
            shutil.copytree(staged, probe_root)
            (probe_root / name).write_bytes(
                json.dumps(
                    {
                        "schema": "rillml-intelligence-run-v1",
                        "candidate": "tiny_mlp_residual",
                        "note": "negative fixture: no real weights",
                    }
                ).encode("utf-8")
            )
            hits = scan_for_experimental_weights(probe_root)
            if not any(hit.endswith(name) for hit in hits):
                return {
                    "name": "no_experimental_model_shipped",
                    "passed": False,
                    "reason": f"content scanner missed a renamed export ({suffix})",
                }
            if suffix == ".dat":
                renamed_hits = hits
            else:
                swapped_hits = hits
        manifest = {
            "schema": "rillml-stable-package-v1",
            "source_sha": git_sha(repo),
            "build_profile": "debug",
            "files": files,
            "files_scanned": len(files),
            "runtime_binary": {
                "path": str(RUNTIME),
                # A build output is not a package file: claim presence only when
                # the binary is really shipped, otherwise record build identity.
                "present": False,
                "sha256": None,
                # `rill-intelligence-runtime` is the experimental opt-in binary.
                # release-scope.json ships only the `rill-runtime` assets, so this
                # binary is deliberately not a release asset; the manifest says so
                # instead of leaving the flag unexplained.
                "release_asset": False,
                "build_sha256": (
                    runtime_digest(repo / RUNTIME) if (repo / RUNTIME).is_file() else None
                ),
                "note": "identity only: the experimental opt-in binary is not a "
                "release asset (release-scope.json packages rill-runtime only); the "
                "build digest is the generation host's artifact",
            },
            "experimental_weights": clean_hits,
            "default_model_present": default_model,
            "negative_renamed_hits": renamed_hits,
            "negative_extension_hits": swapped_hits,
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return {
        "name": "no_experimental_model_shipped",
        "passed": positive_passed,
        "package": str(manifest_path.relative_to(repo)),
        "package_sha256": sha(manifest_path),
        "files_scanned": len(files),
        "experimental_weights": clean_hits,
        "default_model_present": default_model,
        "renamed_copy_rejected": bool(renamed_hits),
        "extension_swap_rejected": bool(swapped_hits),
    }


def reviewed_command(repo: Path, name: str) -> dict:
    result = shell(REVIEWED_COMMANDS[name], repo, timeout=900)
    digest = sha_bytes(result["output"].encode("utf-8"))
    passed = result["exit_code"] == 0
    payload = {
        "name": name,
        "passed": passed,
        "command": REVIEWED_COMMANDS[name],
        "exit_code": result["exit_code"],
        "output_digest": digest,
    }
    if not passed:
        payload["reason"] = "\n".join(result["output"].strip().splitlines()[-3:])
    return payload


def git_sha(repo: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True
    )
    value = result.stdout.strip()
    if result.returncode != 0 or len(value) not in (40, 64):
        raise AcceptanceError("cannot resolve the source revision")
    return value


def platform() -> str:
    result = subprocess.run(
        ["rustc", "-vV"], capture_output=True, text=True, check=False
    )
    for line in result.stdout.splitlines():
        if line.startswith("host: "):
            return line.split(": ", 1)[1].strip()
    raise AcceptanceError("cannot resolve the host platform")


def toolchain() -> str:
    result = subprocess.run(["rustc", "-V"], capture_output=True, text=True, check=False)
    return result.stdout.strip() or "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    out = args.out if args.out.is_absolute() else (repo / args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    checks = [default_off(repo)]
    for name, tests in CARGO_TESTS.items():
        checks.append(cargo_tests(repo, name, tests))
    checks.append(preflight(repo, out.parent))
    checks.append(package_isolation(repo, out.parent))
    for name in REVIEWED_COMMANDS:
        checks.append(reviewed_command(repo, name))

    status = "PASS" if all(item["passed"] for item in checks) else "FAIL"
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    source_sha = git_sha(repo)
    manifest_path = out.parent / "stable-package.json"
    record = {
        "schema": SCHEMA,
        "gate": "base",
        "status": status,
        "generated_at": generated,
        "provenance": {
            "source_sha": source_sha,
            "build_id": f"base-{source_sha[:12]}-{generated.replace(':', '').replace('-', '')}",
            "toolchain": toolchain(),
            "platform": platform(),
            "generated_at": generated,
            "package": str(manifest_path.relative_to(repo)),
            "package_sha256": sha(manifest_path),
            "code_tree_sha256": check_evidence.code_tree_digest(repo),
        },
        "checks": checks,
    }
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = [
        {
            "id": "base",
            "status": record["status"],
            "path": out.name,
            "sha256": sha(out),
            "evidence": record,
        }
    ]
    (out.parent / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"base acceptance: {record['status']} ({out})")
    return 0 if record["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
