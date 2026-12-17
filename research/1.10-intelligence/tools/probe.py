"""Run from the rill-ml checkout. Only disposable fixtures are modified."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

folder = Path.cwd() / "research/1.10-intelligence/tools"
if not (folder / "test_check_evidence.py").is_file():
    sys.exit("Run from repository root with the original checker interface.")
sys.path.insert(0, str(folder))
import test_check_evidence as fixture

gates = "INDEPENDENT REAL_CONFIRM S5 S6 PREPARE PUBLISH PUBLIC CLOSURE".split()
failures = []
for group in [[], *[[g] for g in gates], gates]:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        records = fixture.build(root)
        for gate in group:
            record, = [r for r in records if r["id"] == gate]
            evidence = {"blocker": "unavailable " + gate}
            path = root / "evidence" / (gate + ".json")
            path.write_text(json.dumps(evidence), encoding="utf-8")
            record.update(status="BLOCKED", evidence=evidence,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        errors = fixture.checker.check(root, records, True)
        label = ",".join(group) or "positive"
        print(label, errors)
        if bool(errors) != bool(group):
            failures.append(label)
if failures:
    sys.exit("Unexpected outcomes: " + " / ".join(failures))
print("All 10 post-mode fixture checks passed. No release authorization.")
