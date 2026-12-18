"""Auxiliary-training regressions on synthetic fixtures only.

The real 2,000,000-step corpus stays outside the repository; these tests build
their own records so the ledger rules can be checked anywhere: a missing reward
never updates, a valid zero reward updates exactly once, the held-out shard is
never trained on, and the report binds the selection digest.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import aux_train  # noqa: E402

RECORDS = [
    # x, y, z, h, a, delay, u, lag
    (40, 10, -5, 0, 1, 0, 1, 0),
    (30, 5, 0, 0, 0, 0, -1, 0),
    (20, -5, 5, 0, 1, 0, 0, 0),
    (10, 2, -2, 0, 0, 0, 1, 0),
]

FAKE_MODULE = """
RECORDS = {records!r}

def stream(path):
    yield from RECORDS
"""


class FakeData:
    def stream(self, path):
        yield from RECORDS


class DecodeTest(unittest.TestCase):
    def test_missing_and_zero_are_counted_separately(self):
        corpus = aux_train.decode(FakeData(), Path("selection.json"), 2, shard_steps=4)
        self.assertEqual(corpus["read"], 4)
        self.assertEqual(corpus["effective"], 3)
        self.assertEqual(corpus["missing"], 1)
        self.assertEqual(corpus["zeros"], 1)
        self.assertEqual(len(corpus["train_rows"]), 3)
        self.assertEqual(len(corpus["holdout_rows"]), 0)

    def test_last_shard_is_held_out(self):
        rows = RECORDS * 2
        data = type("Data", (), {"stream": lambda self, path: iter(rows)})()
        corpus = aux_train.decode(data, Path("selection.json"), 2, shard_steps=4)
        self.assertEqual(len(corpus["train_rows"]), 3)
        self.assertEqual(len(corpus["holdout_rows"]), 3)
        self.assertEqual(corpus["shards_completed"], 2)

    def test_features_react_to_the_action(self):
        left = aux_train.features(32, 0, 0, 0, 0, 0)
        right = aux_train.features(32, 0, 0, 0, 1, 0)
        self.assertNotEqual(left, right)
        self.assertEqual(left[1], 0.5)
        self.assertEqual(left[6], 0.0)
        self.assertEqual(right[6], 1.0)

    def test_zero_reward_is_a_real_failure_update(self):
        weights = [0.0] * aux_train.FEATURES
        row = aux_train.features(40, 10, -5, 0, 1, 0)
        before = list(weights)
        loss = aux_train.update(weights, row, 0)
        self.assertGreater(loss, 0.0)
        self.assertNotEqual(before, weights)


class EntryPointTest(unittest.TestCase):
    def test_report_binds_selection_and_counts_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            samples = root / "samples" / "train"
            samples.mkdir(parents=True)
            (samples / "index.json").write_text(
                json.dumps({"generator": "g" * 64, "version": "1.7.1"}), encoding="utf-8")
            module = root / "fake_data.py"
            module.write_text(FAKE_MODULE.format(records=RECORDS), encoding="utf-8")
            selection = root / "selection-abc.json"
            selection.write_text(json.dumps({"split": "train", "files": {"fake.bin": ["x"]}}), encoding="utf-8")
            out = root / "report.json"
            checkpoints = root / "checkpoints"
            result = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS / "aux_train.py"),
                    "--data-module",
                    str(module),
                    "--samples",
                    str(root / "samples"),
                    "--selection",
                    str(selection),
                    "--out",
                    str(out),
                    "--checkpoints",
                    str(checkpoints),
                    "--seeds",
                    "1,2",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["consumption"]["read"], 4)
            self.assertEqual(payload["consumption"]["missing"], 1)
            self.assertEqual(payload["consumption"]["zero_reward"], 1)
            self.assertEqual(payload["consumption"]["missing_reward_updates"], 0)
            self.assertTrue(payload["consumption"]["missing_reward_zero_updates"])
            self.assertEqual(len(payload["runs"]), 2)
            for run in payload["runs"]:
                self.assertEqual(run["gradient_updates"], 3)
                self.assertEqual(run["skipped"], 1)
                self.assertEqual(run["zero_reward_updates"], 1)
                self.assertEqual(run["repeated_epochs"], 0)
                self.assertEqual(len(run["checkpoint_sha256"]), 64)
            self.assertEqual(payload["compatibility"]["transfer_experiment"], "not_run")


if __name__ == "__main__":
    unittest.main()
