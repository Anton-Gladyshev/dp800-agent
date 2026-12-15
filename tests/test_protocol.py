"""Offline experiments with staged requests and invented measurements. Never start a worker."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from agent import loop, protocol
from agent.llm import MockLLM
from scripts import attribution, report, selection
from seg import config, ledger, weights
from seg.decision import assess, diagnostic_means, selection_rules
from seg.execution import request_identity, require_dispatch, write_json


def metrics(miou, mae, recall=.5, boundary=.3):
    return dict(status="ok", val_miou_mean=miou, val_miou_std=.001, val_frac_mae_mean=mae,
                val_small_island_recall=recall, val_boundary_error=boundary,
                val_iou_per_class={"0": .9, "1": .7}, diagnostics={"n_small_islands": 12})


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runs = self.root / "runs"
        self.configs = Path(__file__).resolve().parents[1] / "configs"
        self.cfg = config.load(self.configs / "b0.yaml")
        self.rules = selection_rules(self.cfg)
        self.micro = {"model.encoder_weights": "micronet"}
        self.key = "resnet34:micronet"
        self.hash = "f" * 64
        self.fetch = [{"id": "R7", "fetched": True, "weight_sha256": {
            weights.weight_filename("resnet34", "micronet"): self.hash}}]

    def test_equal_approved_weight_access_for_all_arms(self):
        self.cfg["weight_inventory"] = {self.key: self.hash}
        for name in ("b2", "b3", "b2_nolit"):
            a = config.load(self.configs / f"agent_{name}.yaml")
            options = protocol.weight_options(self.cfg, a, None if name == "b2_nolit" else self.fetch)
            self.assertEqual(options, {self.key: None})
            candidate = protocol.candidate(self.cfg, self.micro, [], a, options)
            self.assertEqual(candidate["model"]["encoder_weights"], "micronet")
            with self.assertRaisesRegex(ValueError, "Unsupported encoder"):
                protocol.candidate(candidate, {"model.encoder": "efficientnet-b4"}, [], a, options)
            with self.assertRaisesRegex(ValueError, "missing from weight_inventory"):
                protocol.candidate(candidate, {"model.encoder": "resnet50"}, [], a, options)

    def test_exploratory_download_needs_exact_pair_and_citation(self):
        a = dict(weight_policy="fixed", allow_pretrained_changes=True)
        self.assertEqual(protocol.weight_options(self.cfg, a, self.fetch), {})
        a.update(weight_policy="discovery")
        options = protocol.weight_options(self.cfg, a, self.fetch)
        with self.assertRaisesRegex(ValueError, "R7"):
            protocol.candidate(self.cfg, self.micro, ["E1", "R3"], a, options)
        with self.assertRaisesRegex(ValueError, "missing from weight_inventory"):
            protocol.candidate(self.cfg, {**self.micro, "model.encoder": "resnet50"}, ["E1", "R7"], a, options)
        candidate = protocol.candidate(self.cfg, self.micro, ["E1", "R7"], a, options)
        self.assertEqual(candidate["weight_inventory"], {self.key: self.hash})
        self.assertEqual(self.cfg["weight_inventory"], {})

    def test_remote_mode_and_shared_protocol(self):
        a = config.load(self.configs / "agent_b2.yaml")
        a.update(runs=self.runs)
        args = SimpleNamespace(runner="remote", stage=False, fetch_runner=None)
        base = dict(fingerprint="abc", data_signature="split")
        protocol.prepare(a, args, base)
        self.assertFalse(a["fetch_resources"])
        self.assertTrue(a["resources"])
        with self.assertRaisesRegex(SystemExit, "same budget"):
            protocol.prepare(dict(a, iterations=10), args, base)
        args.fetch_runner = "fetch"
        with self.assertRaisesRegex(SystemExit, "same budget"):
            protocol.prepare(dict(a, weight_policy="discovery", fetch_resources=True), args, base)
        require_dispatch(self.runs, args)
        with self.assertRaisesRegex(SystemExit, "External worker required"):
            require_dispatch(self.runs, SimpleNamespace(stage=False, runner=None))

    def test_final_guard_rejects_empty_or_incomplete_histories(self):
        for arm in ("B1", "B2"):
            with self.assertRaises(ValueError):
                selection.require_complete(self.runs, [], ["B0", arm])
        one = dict(kind="iteration", arm="B2", iter=1, accepted=False)
        state = self.runs / "B2/state.json"
        write_json(state, dict(best_tag="it00", iterations=1, protocol=dict(iterations=2)))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            selection.require_complete(self.runs, [one], ["B2"])
        write_json(state, dict(best_tag="it00", iterations=2, protocol=dict(iterations=2)))
        selection.require_complete(self.runs, [one, dict(one, iter=2)], ["B2"])

    def test_unknown_resource_bill_stops_before_proposal(self):
        current = config.load(self.configs / "smoke_agent.yaml")
        current.update(resources=True, runs=str(self.runs))
        self.runs.mkdir()
        with patch.object(loop.resource_step, "step", side_effect=loop.CallFailed("unknown cost")):
            with self.assertRaisesRegex(loop.CallFailed, "unknown cost"):
                loop.propose(MockLLM(), current, 1, self.cfg, metrics(.8, 1.), [], set(), self.root)
        self.assertEqual([r["step"] for r in ledger.read(self.runs)], ["diagnose", "literature"])

    def test_mae_guard_on_both_parent_and_baseline(self):
        b = metrics(.8, 1)
        for incumbent, mae in [(metrics(.82, 1.2), 1.3), (metrics(.82, .5), 1.0)]:
            result = assess(metrics(.84, mae, .6), incumbent, b, self.rules, "small_island_recall")
            self.assertFalse(result["accepted"])
            self.assertEqual(result["hypothesis_outcome"], "improved")
            self.assertIn("MAE", result["decision_reason"])
        self.assertTrue(assess(metrics(.81, 1.25), b, b, self.rules)["accepted"])
        self.assertFalse(assess(metrics(.803, .8), b, b, self.rules)["accepted"])
        self.assertEqual(assess(metrics(.81, .9, None), b, b, self.rules, "small_island_recall")
                         ["hypothesis_outcome"], "unmeasurable")
        self.assertEqual(assess({"status": "failed"}, b, b, self.rules)["hypothesis_outcome"], "untested")

    def test_means_and_absences(self):
        rows = [dict(diagnostics=dict(small_island_recall=v, error_rate_boundary_band=.25)) for v in (.6, .8)]
        self.assertAlmostEqual(diagnostic_means(rows)["val_small_island_recall"], .7)
        rows[1]["diagnostics"]["small_island_recall"] = None
        self.assertIsNone(diagnostic_means(rows)["val_small_island_recall"])
        self.assertEqual(diagnostic_means(rows)["val_boundary_error"], .25)

    def test_attribution_uses_successful_whole_configs_and_handles_absent_control(self):
        trial = dict(iter=1, arm="B2", kind="iteration", changes={"a": 1, "b": 2}, fingerprint="combo",
                     status="ok", evidence=[dict(title="Paper", doi_or_url="10.1234/metal")],
                     resources=["R1"], accepted=True, delta=.01)
        ledger.append(self.runs, trial)
        self.assertEqual(attribution.history(self.runs, "B2")[0]["fingerprint"], "combo")
        for control in ([], [dict(trial, status="failed")]):
            text = attribution.describe("B2", "B2-noLit", [trial], control)
            self.assertIn("comparison unavailable", text)
            self.assertNotIn("unique to", text)
        first = dict(trial, changes={"a": 1}, fingerprint="first")
        second = dict(trial, iter=2, changes={"b": 2}, fingerprint="second")
        text = attribution.describe("B2", "B2-noLit", [trial], [first, second])
        self.assertIn("unique to the observed B2 search was +0.0100", text)
        text = attribution.describe("B2", "B2-noLit", [trial], [dict(trial, resources=[])])
        self.assertIn("yes, iteration 1", text)
        self.assertIn("also evaluated by the control was +0.0100", text)

    def test_staged_rejection_reaches_history_and_report(self):
        cfg = config.load(self.configs / "smoke.yaml")
        cfg["selection"] = self.cfg["selection"]
        split = self.root / "split.json"
        write_json(split, dict(train=["tr"], val=["val"], test=["held-out"]))
        cfg["data"].update(split_file=str(split), split_sizes=dict(train=1, val=1, test=1))
        a = config.load(self.configs / "smoke_agent.yaml")
        a.update(iterations=2, base_config=str(self.root / "cfg.yaml"), runs=str(self.runs), resources=True)
        config.save(cfg, a["base_config"])
        settings = self.root / "a.yaml"
        config.save(a, settings)
        b0 = self.runs / "B0/baseline"
        config.save(cfg, b0 / "config.yaml")
        base = dict(**request_identity(cfg, "B0", "baseline"), **metrics(.8, 1.), meta=self.rules)
        write_json(b0 / "summary.json", base)
        ledger.append(self.runs, dict(kind="trial", **base))
        ledger.append(self.runs, dict(kind="trial", **{**base, "arm": "B1", "tag": "bad",
                      "val_miou_mean": .86, "val_frac_mae_mean": 1.5}))
        self.assertEqual(selection.selected(self.runs, "B1"), selection.BASELINE)
        for arm, phase, mins in [("B1", "research", 20), ("B2", "research", 7), ("B2", "setup", 9)]:
            ledger.append(self.runs, dict(kind="effort", arm=arm, minutes=mins, phase=phase))
        def stage(resume):
            cmd = ["agent.loop", "--agent-config", str(settings), "--stage"] + (["--resume"] if resume else [])
            with patch("sys.argv", cmd), redirect_stdout(StringIO()), patch("scripts.find_data.follow", return_value=[]), \
                    patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network")), \
                    patch("scripts.worker.execute", side_effect=AssertionError("unexpected worker")):
                loop.main()
        stage(False)
        captured = []
        original = MockLLM.run
        def remember(llm, prompt, *args, **kwargs):
            captured.append(prompt)
            return original(llm, prompt, *args, **kwargs)
        for index, result in [(1, metrics(.85, 1.5)), (2, metrics(.82, .9, .61, .21))]:
            folder = self.runs / "B2" / f"it{index:02d}"
            identity = json.loads((folder / "request.json").read_text())
            identity.pop("config")
            write_json(folder / "summary.json", dict(**identity, **result, device="cuda", wall_seconds=360))
            if index == 1:
                marker = self.runs / "B2/STOP"
                marker.touch()
                with patch.object(MockLLM, "run", side_effect=AssertionError("unexpected call after STOP")):
                    stage(True)
                self.assertEqual(json.loads((marker.parent / "state.json").read_text())["stop_reason"], "operator_stop")
                selection.require_complete(self.runs, ledger.read(self.runs), ["B2"])
                self.assertFalse((marker.parent / "it02/request.json").exists())
                marker.unlink()
            with patch.object(MockLLM, "run", remember):
                stage(True)
        records = ledger.read(self.runs)
        self.assertEqual([r["step"] for r in records if r["kind"] == "llm"],
                         ["diagnose", "literature", "resources", "propose"] * 2)
        self.assertIn("fraction MAE exceeded", captured[0])
        self.assertIn("mock:E1", captured[0])
        self.assertIn("metric_deltas", captured[0])
        self.assertEqual(selection.selected(self.runs, "B2"), ("B2", "it02"))
        selection.require_complete(self.runs, records, ["B0", "B1", "B2"])
        examples = list(report.experiment_rows(records))
        self.assertEqual([e["decision"] for e in examples], ["rejected", "rejected", "accepted"])
        self.assertEqual(examples[1]["observed"], "improved")
        stats = report.collect(self.runs, records)[-1]
        self.assertEqual((stats["minutes_saved_vs_b1"], stats["setup_minutes"], stats["gpu_hours"]),
                         ("+13.0", "9.0", "0.20000"))
        out = self.root / "report"
        with patch("sys.argv", ["report", "--runs", str(self.runs), "--out", str(out)]), redirect_stdout(StringIO()):
            report.main()
        self.assertIn("fraction MAE exceeded", (out / "report.md").read_text(encoding="utf-8"))
        self.assertIn("boundary_error", (out / "experiments.csv").read_text(encoding="utf-8"))
        self.assertIn("comparison unavailable", (out / "attribution_B2.md").read_text(encoding="utf-8"))
        self.assertTrue((out / "progress.png").read_bytes().startswith(b"\x89PNG"))
        self.assertFalse((out / "panels").exists())

    def test_panels_require_saved_test_results(self):
        rows = [{"arm": "B0", "test_miou": "0.8", "source_arm": "B0"},
                {"arm": "B2", "test_miou": "0.8", "source_arm": "B0"},
                {"arm": "B3", "test_miou": "0.9", "source_arm": "B3"}]
        out = self.root / "report"
        self.assertEqual(report.copy_panels(self.runs, out, rows), [])
        for arm in ("B0", "B3"):
            p = self.runs / arm / "final_test/seed_0/a_comparison.png"
            p.parent.mkdir(parents=True)
            p.write_bytes(b"fixture")
        self.assertEqual(len(report.copy_panels(self.runs, out, rows)), 2)
        self.assertEqual(sorted(p.name for p in (out / "panels").iterdir()), ["B0.png", "B3.png"])
