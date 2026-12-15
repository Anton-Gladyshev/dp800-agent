"""Regression tests for checkpoint selection, test access and reporting."""
import json
import tempfile
import unittest
from pathlib import Path

from scripts.report import architecture_trials, collect, markdown
from scripts.selection import BASELINE, latest_test, selected
from seg import ledger


class ReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.runs = Path(temp.name)
        self.add("B0", "baseline", .800)

    def add(self, arm, tag, score):
        ledger.append(self.runs, {"kind": "trial", "status": "ok", "arm": arm, "tag": tag,
                                   "val_miou_mean": score, "val_miou_std": 0., "val_frac_mae_mean": 1.,
                                   "fingerprint": tag, "data_signature": "split-A"})

    def test_baseline_fallback_and_rejected_gain(self):
        self.add("B1", "worse", .790)
        self.add("B2", "it01", .802)
        (self.runs / "B2").mkdir()
        (self.runs / "B2/state.json").write_text(json.dumps({"best_tag": "it00"}))
        ledger.append(self.runs, {"kind": "iteration", "arm": "B2", "iter": 1, "delta": .002, "accepted": False,
                                  "evidence": [{"id": "p1", "title": "Test paper", "doi_or_url": "10.1/example"}]})
        for arm in ("B1", "B2"):
            self.assertEqual(selected(self.runs, arm), BASELINE)
        records = ledger.read(self.runs)
        rows = collect(self.runs, records)
        self.assertEqual([r["best_tag"] for r in rows], ["baseline"] * 3)
        self.assertEqual(rows[2]["val_miou"], rows[0]["val_miou"])
        self.assertIn("Test paper 10.1/example", markdown(rows, records))
        self.add("B1", "below_margin", .802)
        self.assertEqual(selected(self.runs, "B1"), BASELINE)
        self.add("B1", "improved", .85)
        self.assertEqual(selected(self.runs, "B1"), ("B1", "improved"))

    def test_interrupted_and_stale_tests_are_not_reported(self):
        ledger.append(self.runs, {"kind": "test_start", "arm": "B0"})
        with self.assertRaises(RuntimeError):
            latest_test(ledger.read(self.runs), "B0", BASELINE)
        ledger.append(self.runs, {"kind": "test_eval", "arm": "B0", "source_arm": "B0", "tag": "baseline",
                                  "fingerprint": "baseline", "data_signature": "different-data"})
        with self.assertRaises(ValueError):
            latest_test(ledger.read(self.runs), "B0", BASELINE)

    def test_architecture_table_includes_rejected_mixed_and_failed_trials(self):
        self.add("B1", "unetpp", .802)
        self.add("B1", "attention_unet", .79)
        records = ledger.read(self.runs)
        records[1].update(meta={"architecture": "UnetPlusPlus", "changes": {"model.arch": "UnetPlusPlus"}},
                          val_iou_per_class={"1": .725}, parameters=1234567, peak_gpu_mib=1500.)
        records[2].update(meta={"changes": {"model.arch": "AttentionUnet", "optim.lr": .001}})
        records.append({"arm": "B1", "tag": "failed", "kind": "trial", "status": "failed", "error": "OOM"})
        trials = architecture_trials(records)
        self.assertEqual(len(trials), 4)
        self.assertAlmostEqual(trials[1]["delta_vs_b0"], .002)
        self.assertEqual(trials[1]["val_iou_martensite"], .725)
        self.assertEqual(trials[1]["other_changes_vs_b0"], "None")
        self.assertEqual(trials[2]["other_changes_vs_b0"], "optim.lr=0.001")
        self.assertEqual(trials[3]["val_miou_mean"], "")
        rows = collect(self.runs, records)
        self.assertEqual(rows[1]["best_tag"], "baseline")
        report = markdown(rows, records)
        for token in ("U-Net++", "Attention U-Net", "1,234,567", "B1/failed"):
            self.assertIn(token, report)


if __name__ == "__main__":
    unittest.main()
