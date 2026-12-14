#!/usr/bin/env python3
"""Create R2-corrected copies of the v8.3 signed Preview model packs.

The original packs are immutable holdout artifacts.  This tool copies each
candidate/profile into a new root, updates only trainingManifestSha256 in the
external pack manifest, re-signs with the supplied development key, and checks
the resulting ZIP and initial evidence.  Corrected packs have new SHA-256
identities and were not used by the original holdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile


FINALISTS = (
    "strong_simple", "shared", "context_ewma", "linear_scalar",
    "mlp_scalar", "history_pooling", "temporal_t1", "temporal_t2",
)
PROFILES = ("fast", "agent", "long")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_new(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Original assets root, e.g. .rillml-v83/assets/round1")
    parser.add_argument("--output", type=Path, required=True,
                        help="New corrected root; must not already contain assets")
    parser.add_argument("--binary", type=Path, required=True,
                        help="Release rill-adaptive with --training-manifest support")
    parser.add_argument("--signing-key", type=Path, required=True,
                        help="Development-only Ed25519 seed hex; never archived")
    parser.add_argument("--candidate", action="append", choices=FINALISTS)
    parser.add_argument("--skip-initial-evidence", action="store_true")
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    binary = args.binary.resolve()
    candidates = args.candidate or list(FINALISTS)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing to write into nonempty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, RILL_PREVIEW_SIGNING_KEY_HEX=args.signing_key.read_text().strip())
    public = subprocess.run(
        [str(binary), "public-key"], env=env, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    trust = f"dev-preview-test={public}"
    records = []

    for candidate in candidates:
        for profile in PROFILES:
            # Round2 temporal assets are the genuine rebound T0 artifacts.
            candidate_source = source / candidate / profile
            if not candidate_source.is_dir():
                alternate = source.parent.parent / "round2" / candidate / profile
                if candidate in ("history_pooling", "temporal_t1", "temporal_t2") and alternate.is_dir():
                    candidate_source = alternate
                else:
                    raise SystemExit(f"missing asset directory: {candidate_source}")
            target = output / candidate / profile
            target.mkdir(parents=True, exist_ok=False)
            for name in (
                "configuration.json", "student-state.json", "training-manifest.json",
                "initial-state.json", "initial-wire.json", "neural-initial.json",
                "public-key.txt",
            ):
                path = candidate_source / name
                if path.exists():
                    shutil.copy2(path, target / name)

            training_sha = sha256(target / "training-manifest.json")
            manifest = read_json(candidate_source / "manifest.json")
            original_embedded = manifest["trainingManifestSha256"]
            manifest["trainingManifestSha256"] = training_sha
            (target / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            original_pack = candidate_source / "model.previewpack"
            original_pack_sha = sha256(original_pack)
            pack = target / "model.previewpack"
            signed = subprocess.run([
                str(binary), "sign-model",
                "--manifest", str(target / "manifest.json"),
                "--state", str(target / "student-state.json"),
                "--training-manifest", str(target / "training-manifest.json"),
                "--output", str(pack),
            ], env=env, capture_output=True, text=True, check=False)
            if signed.returncode:
                raise SystemExit(f"{candidate}/{profile}: signing failed: {signed.stderr}")

            with zipfile.ZipFile(pack) as archive:
                packed_manifest = json.loads(archive.read("manifest.json"))
                packed_state = archive.read("learner-state.json")
            assert packed_manifest["trainingManifestSha256"] == training_sha
            assert packed_manifest["configurationSha256"] == sha256(target / "configuration.json")
            assert packed_manifest["modelStateSha256"] == sha256(target / "student-state.json")
            assert hashlib.sha256(packed_state).hexdigest() == manifest["modelStateSha256"]

            initial_ok = None
            if not args.skip_initial_evidence:
                initial = subprocess.run([
                    str(binary), "initial-evidence", "--model", str(pack),
                    "--model-trust-key", trust,
                    "--configuration", str(target / "configuration.json"),
                    "--client-name", "evaluator", "--partition", "default",
                ], capture_output=True, text=True, check=False)
                if initial.returncode:
                    raise SystemExit(
                        f"{candidate}/{profile}: initial evidence failed: {initial.stderr}")
                wire = json.loads(initial.stdout)
                previous = read_json(target / "initial-state.json")
                initial_ok = (
                    wire["modelIdentity"] == previous["model_identity"] and
                    wire["decisionEpoch"] == previous["decision_epoch"] and
                    wire["stateRevision"] == previous["state_revision"] and
                    wire["learningUpdates"] == previous["learning_updates"]
                )
                if not initial_ok:
                    raise SystemExit(
                        f"{candidate}/{profile}: learning/epoch/revision state changed")
                # The semantic asset identity includes the signed manifest, so
                # correcting its training provenance necessarily changes the
                # durable partition digest.  Publish the corrected initial
                # evidence rather than claiming the old initial SHA still binds.
                (target / "initial-wire.json").write_text(
                    json.dumps(wire, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                initial_state = {
                    key: wire[camel]
                    for key, camel in (
                        ("model_identity", "modelIdentity"),
                        ("decision_epoch", "decisionEpoch"),
                        ("state_revision", "stateRevision"),
                        ("learning_updates", "learningUpdates"),
                        ("durable_sha256", "durableSha256"),
                    )
                }
                (target / "initial-state.json").write_text(
                    json.dumps(initial_state, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
                if (candidate_source / "neural-initial.json").exists():
                    neural = subprocess.run([
                        str(binary), "neural-initial-evidence", "--model", str(pack),
                        "--model-trust-key", trust,
                        "--configuration", str(target / "configuration.json"),
                        "--client-name", "evaluator", "--partition", "default",
                    ], capture_output=True, text=True, check=False)
                    if neural.returncode:
                        raise SystemExit(
                            f"{candidate}/{profile}: neural initial evidence failed: {neural.stderr}")
                    neural_wire = json.loads(neural.stdout)
                    if neural_wire["durableSha256"] != wire["durableSha256"]:
                        raise SystemExit(
                            f"{candidate}/{profile}: neural/normal initial durable mismatch")
                    (target / "neural-initial.json").write_text(
                        json.dumps(neural_wire, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")

            records.append({
                "candidate": candidate,
                "profile": profile,
                "sourceDir": str(candidate_source),
                "originalPackSha256": original_pack_sha,
                "correctedPackSha256": sha256(pack),
                "originalEmbeddedTrainingManifestSha256": original_embedded,
                "trainingManifestSha256": training_sha,
                "configurationSha256": sha256(target / "configuration.json"),
                "modelStateSha256": sha256(target / "student-state.json"),
                "initialLearningEpochRevisionUnchanged": initial_ok,
                "correctedInitialStateSha256": sha256(target / "initial-state.json"),
                "correctedDurableSha256": read_json(target / "initial-state.json")["durable_sha256"],
                "usedByOriginalHoldout": False,
            })
            print(candidate, profile, "OK", sha256(pack)[:12], flush=True)

    receipt = {
        "schema": "rillml-v83-r2-corrected-pack-receipt-v1",
        "scope": "new signed asset copies; original packs/freeze/reports unchanged",
        "originalHoldoutIdentityChanged": False,
        "correctedPacksUsedByOriginalHoldout": False,
        "binarySha256": sha256(binary),
        "signingKey": "development-only; not included",
        "packs": records,
    }
    write_json_new(output / "r2-correction-receipt.json", receipt)
    print(json.dumps({"output": str(output), "packs": len(records)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
