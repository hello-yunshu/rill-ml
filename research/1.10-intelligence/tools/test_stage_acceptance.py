"""Stage-acceptance regressions migrated from the v1.4 pack.

The pre stage must tolerate release gates that are explicitly deferred (absent,
BLOCKED or NOT_RUN with a reason) while the post stage still requires them to
PASS. A deferred gate never becomes a failure, and a failure is never a
deferral.
"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import test_check_evidence as fixture

FUTURE = {"S6", "PREPARE", "PUBLISH", "PUBLIC", "CLOSURE"}


def block(root: Path, records: list[dict], gates: set[str]) -> None:
    for gate in gates:
        record = next(item for item in records if item["id"] == gate)
        path = root / record["path"]
        evidence = {"blocker": "pending " + gate}
        path.write_text(json.dumps(evidence), encoding="utf-8")
        record.update(
            status="BLOCKED",
            evidence=evidence,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )


class StageAcceptanceTest(unittest.TestCase):
    def test_stage_matrix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = fixture.build(root)
            self.assertEqual(fixture.checker.check(root, records, "post"), [])
            self.assertEqual(
                fixture.checker.check(
                    root, [item for item in records if item["id"] not in FUTURE], "pre"
                ),
                [],
            )
            block(root, records, FUTURE)
            self.assertEqual(fixture.checker.check(root, records, "pre"), [])
            errors = fixture.checker.check(root, records, "post")
            self.assertTrue(
                all(any(gate + ":" in error for error in errors) for gate in FUTURE),
                errors,
            )
            block(root, records, {"REAL_CONFIRM"})
            errors = fixture.checker.check(root, records, "pre")
            self.assertTrue(any("REAL_CONFIRM:" in error for error in errors), errors)


if __name__ == "__main__":
    unittest.main()
