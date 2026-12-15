"""Use independent spawned processes, including on POSIX, to exercise Windows-style startup."""
import multiprocessing
from pathlib import Path
import tempfile
import unittest

from seg import ledger


def _writer(runs, arm, start):
    if not start.wait(20):
        raise TimeoutError("writer start")
    for n in range(6):
        ledger.append(runs, {"arm": arm, "n": n, "evidence": (arm + "µ") * 16000})
        # Other writers may still be flushing large records. Every visible record must be complete.
        records = ledger.read(runs)
        if sum(r["arm"] == arm for r in records) != n + 1:
            raise AssertionError("Missing or repeated arm record")


def _waiting_reader(runs, ready, done):
    ready.set()
    ledger.read(runs)
    done.set()


class LedgerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = Path(tmp.name) / "runs"
        self.ctx = multiprocessing.get_context("spawn")

    def launch(self, target, *args):
        p = self.ctx.Process(target=target, args=(self.runs, *args))
        p.start()
        self.addCleanup(self.stop, p)
        return p

    @staticmethod
    def stop(p):
        if p.is_alive():
            p.terminate()
        p.join(5)
        p.close()

    def test_large_records_do_not_interleave(self):
        start = self.ctx.Event()
        arms = ("B1", "B2", "B3")
        processes = [self.launch(_writer, arm, start) for arm in arms]
        start.set()
        for p in processes:
            p.join(30)
            self.assertEqual(p.exitcode, 0)
        records = ledger.read(self.runs)
        self.assertEqual(len(records), 18)
        for arm in arms:
            batch = [r for r in records if r["arm"] == arm]
            self.assertEqual([r["n"] for r in batch], list(range(6)))
            self.assertTrue(all(r["evidence"] == (arm + "µ") * 16000 for r in batch))

    def test_protocol_lock_blocks_other_processes_until_release(self):
        ready, done = self.ctx.Event(), self.ctx.Event()
        with ledger.locked(self.runs):
            p = self.launch(_waiting_reader, ready, done)
            self.assertTrue(ready.wait(15))
            self.assertFalse(done.wait(.2))
        self.assertTrue(done.wait(15))
        p.join(10)
        self.assertEqual(p.exitcode, 0)

    def test_read_only_snapshot_without_sidecar_files(self):
        self.assertEqual(ledger.read(self.runs), [])
        self.assertFalse(self.runs.exists())
        self.runs.mkdir()
        path = self.runs / "ledger.jsonl"
        path.write_bytes(b'{"kind":"trial"}\r\n')
        path.chmod(0o444)
        try:
            self.assertEqual(ledger.read(self.runs), [{"kind": "trial"}])
            self.assertEqual(list(self.runs.iterdir()), [path])
        finally:
            path.chmod(0o600)

    def test_failed_record_does_not_leave_lock_or_partial_data(self):
        with self.assertRaises((ValueError, TypeError)):
            ledger.append(self.runs, {"invalid": object()})
        ledger.append(self.runs, {"kind": "trial"})
        self.assertEqual([r["kind"] for r in ledger.read(self.runs)], ["trial"])


if __name__ == "__main__":
    unittest.main()
