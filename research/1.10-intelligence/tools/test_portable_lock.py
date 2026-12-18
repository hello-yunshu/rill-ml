"""Cross-process lock regressions shared by the evidence tooling.

These tests run real child processes on every CI platform (Linux, macOS and
Windows). They prove the properties the ledger and the Holdout access log rely
on: two writers never interleave, a waiting writer retries and then times out,
a killed writer releases the lock, and a concurrent duplicate success is
refused instead of overwriting history.
"""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
SCRIPTS = TOOLS.parent / "scripts"

sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(SCRIPTS))

import portable_lock  # noqa: E402

WRITER = """
import os
import sys
import time

import portable_lock

path, delay = sys.argv[1], float(sys.argv[2])
descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
portable_lock.lock(descriptor, 20.0)
try:
    os.write(descriptor, b"start\\n")
    time.sleep(delay)
    os.write(descriptor, b"end\\n")
finally:
    portable_lock.unlock(descriptor)
    os.close(descriptor)
"""

ATTEMPT = """
import os
import sys

import portable_lock

path, timeout = sys.argv[1], float(sys.argv[2])
descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
try:
    portable_lock.lock(descriptor, timeout)
except portable_lock.LockTimeout:
    print("timeout")
else:
    print("acquired")
    portable_lock.unlock(descriptor)
finally:
    os.close(descriptor)
"""

HOLDER = """
import os
import sys
import time

import portable_lock

path, signal = sys.argv[1], sys.argv[2]
descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
portable_lock.lock(descriptor, 20.0)
open(signal, "w").write("locked")
time.sleep(60)
"""

LEDGER_APPEND = """
import json
import sys
from pathlib import Path

import build_evidence

path, entry = Path(sys.argv[1]), json.loads(sys.argv[2])
try:
    build_evidence.append_ledger(path, entry)
except build_evidence.LedgerError:
    print("refused")
else:
    print("ok")
"""


def run_worker(source: str, *args: str, wait: bool = True) -> subprocess.Popen | str:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join([str(TOOLS), str(SCRIPTS)])
    process = subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(source), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=environment,
    )
    if not wait:
        return process
    stdout, stderr = process.communicate(timeout=120)
    if process.returncode != 0:
        raise AssertionError(f"worker failed ({process.returncode}): {stderr}")
    return stdout.strip()


class PortableLockTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.root = Path(self._temporary.name)

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_backend_matches_the_platform(self) -> None:
        """The Windows job must exercise msvcrt, not a POSIX fallback."""
        if os.name == "nt":
            self.assertEqual(portable_lock.BACKEND, "msvcrt")
            self.assertIn("msvcrt", sys.modules)
        else:
            self.assertEqual(portable_lock.BACKEND, "fcntl")
            self.assertIn("fcntl", sys.modules)

    def test_exclusive_lock_serialises_two_processes(self) -> None:
        target = self.root / "writers.log"
        processes = [run_worker(WRITER, str(target), "0.4", wait=False) for _ in range(2)]
        # Both children are already competing for the same byte range.
        for process in processes:
            process.communicate(timeout=120)
            self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(target.read_text(encoding="utf-8").splitlines(), ["start", "end", "start", "end"])

    def test_retry_until_release_and_timeout_while_held(self) -> None:
        target = self.root / "held.log"
        descriptor = os.open(target, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            portable_lock.lock(descriptor)
            self.assertEqual(run_worker(ATTEMPT, str(target), "0.3"), "timeout")
            portable_lock.unlock(descriptor)
            self.assertEqual(run_worker(ATTEMPT, str(target), "5"), "acquired")
        finally:
            os.close(descriptor)

    def test_killed_holder_releases_the_lock(self) -> None:
        target = self.root / "killed.log"
        signal = self.root / "locked.signal"
        process = run_worker(HOLDER, str(target), str(signal), wait=False)
        try:
            deadline = time.monotonic() + 30
            while not signal.is_file():
                if time.monotonic() > deadline:
                    self.fail("holder never acquired the lock")
                if process.poll() is not None:
                    self.fail(f"holder exited early: {process.communicate()[1]}")
                time.sleep(0.02)
        finally:
            process.kill()
            process.communicate(timeout=60)
        descriptor = os.open(target, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            portable_lock.lock(descriptor, 10)
            portable_lock.unlock(descriptor)
        finally:
            os.close(descriptor)

    def test_concurrent_duplicate_ledger_success_is_refused(self) -> None:
        ledger = self.root / "ledger" / "run-ledger.jsonl"
        entry = {
            "experiment_id": "dev3-strong-simple-1101",
            "round": 1,
            "candidate": "strong_simple",
            "data_version": "dev3",
            "generator_sha256": "a" * 64,
            "protocol_sha256": "b" * 64,
            "model_seed": 1101,
            "purpose": "screening",
            "budget": 1_584_000,
            "started_at": "2026-01-01T00:00:00Z",
            "finished_at": "2026-01-01T01:00:00Z",
            "saw_results": False,
            "retry_of": None,
            "artifact_sha256": "c" * 64,
            "outcome": "SUCCESS",
        }
        blob = json.dumps(entry)
        processes = [
            run_worker(LEDGER_APPEND, str(ledger), blob, wait=False) for _ in range(2)
        ]
        results = []
        for process in processes:
            stdout, stderr = process.communicate(timeout=120)
            self.assertEqual(process.returncode, 0, stderr)
            results.append(stdout.strip())
        self.assertEqual(sorted(results), ["ok", "refused"])
        records = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["experiment_id"], entry["experiment_id"])


if __name__ == "__main__":
    unittest.main()
