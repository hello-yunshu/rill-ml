"""Positive and negative checks for the stable-base acceptance gate.

The pack's own ``test_pack.py`` proves that a forged ledger or a lowered score
is rejected; these cases exercise the in-repo checker that the base edition's
independent path uses, so the same strictness applies without a private pack.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import check_evidence as checker  # noqa: E402

BASE = {
    "schema": "rillml-base-acceptance-v1",
    "gate": "base",
    "status": "PASS",
    "checks": [
        {"name": "default_off", "passed": True},
        {"name": "bad_model_digest_fails_closed", "passed": True},
    ],
}


class BaseModeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.record = self.root / "BASE.json"

    def write(self, payload):
        self.record.write_text(json.dumps(payload), encoding="utf-8")
        return [{"id": "base", "path": self.record.name, "sha256": "", "evidence": payload}]

    def test_valid_record_passes(self):
        records = self.write(BASE)
        self.assertEqual(checker.check(self.root, records, mode="base"), [])

    def test_failed_check_is_rejected(self):
        payload = json.loads(json.dumps(BASE))
        payload["checks"][1]["passed"] = False
        records = self.write(payload)
        errors = checker.check(self.root, records, mode="base")
        self.assertTrue(any("check failed" in error for error in errors))

    def test_non_pass_status_is_rejected(self):
        payload = json.loads(json.dumps(BASE))
        payload["status"] = "FAIL"
        records = self.write(payload)
        self.assertTrue(checker.check(self.root, records, mode="base"))

    def test_artifact_digest_must_match(self):
        artifact = self.root / "preflight.json"
        artifact.write_text("{}", encoding="utf-8")
        payload = json.loads(json.dumps(BASE))
        payload["checks"].append(
            {"name": "preflight", "passed": True, "path": str(artifact), "sha256": "0" * 64}
        )
        records = self.write(payload)
        errors = checker.check(self.root, records, mode="base")
        self.assertTrue(any("digest mismatch" in error for error in errors))

    def test_pack_style_reward_forgery_still_fails(self):
        # A PASS record whose measured numbers were replaced by forged values
        # is not accepted: every check must carry a real boolean.
        payload = json.loads(json.dumps(BASE))
        payload["checks"].append({"name": "forged_reward", "passed": "yes"})
        records = self.write(payload)
        self.assertTrue(checker.check(self.root, records, mode="base"))


if __name__ == "__main__":
    unittest.main()
