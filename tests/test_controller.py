"""Offline controller tests. Simulate worker replies without reading images or starting training."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from agent import loop
from agent.llm import MockLLM
from seg import config, ledger
from seg.execution import request_identity, write_json


def reply(identity, score):
    return dict(identity, status="ok", val_miou_mean=score, val_miou_std=.001,
                val_iou_per_class={"0": .9, "1": .7}, val_frac_mae_mean=1., diagnostics={})


class ControllerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = Path(tmp.name) / "runs"
        self.split = Path(tmp.name) / "split.json"
        write_json(self.split, dict(train=["train"], val=["val"], test=["test"]))
        configs = Path(__file__).resolve().parents[1] / "configs"
        cfg = config.load(configs / "smoke.yaml")
        cfg["data"].update(split_file=str(self.split), split_sizes=dict(train=1, val=1, test=1))
        base = Path(tmp.name) / "base.yaml"
        config.save(cfg, base)
        self.settings = config.load(configs / "smoke_agent.yaml")
        self.settings.update(base_config=str(base), runs=str(self.runs), iterations=1)
        self.agent_cfg = Path(tmp.name) / "agent.yaml"
        self.arm = self.runs / "B2"
        self.request = self.arm / "it01/request.json"
        initial = reply(request_identity(cfg, "B0", "baseline"), .800)
        write_json(self.runs / "B0/baseline/summary.json", initial)
        config.save(cfg, self.runs / "B0/baseline/config.yaml")
        ledger.append(self.runs, dict(kind="trial", **initial))

    def stage(self, resume=False):
        config.save(self.settings, self.agent_cfg)
        argv = ["agent.loop", "--agent-config", str(self.agent_cfg), "--stage"]
        if resume:
            argv.append("--resume")
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
            loop.main()

    def events(self, kind):
        return [r for r in ledger.read(self.runs) if r["kind"] == kind and r["arm"] != "B0"]

    def test_unverified_retrieval_cannot_launch_training(self):
        # Even with well-formed card text, a successful retrieval AND verified IDs are necessary.
        run = MockLLM.run
        for missing in ("retrievals", "verified_cards"):
            def incomplete(*args, **kwargs):
                r = run(*args, **kwargs)
                setattr(r, missing, [])
                return r
            with self.subTest(missing=missing), patch.object(MockLLM, "run", incomplete), \
                    patch.object(loop, "submit") as submit:
                with self.assertRaisesRegex(SystemExit, "Missing Valency evidence"):
                    self.stage(resume=missing == "verified_cards")
                submit.assert_not_called()
                self.assertFalse(self.request.exists())
                self.assertFalse((self.arm / "pending.json").exists())
                self.assertFalse(self.events("iteration"))

    def test_no_literature_keeps_diagnosis(self):
        self.settings.update(arm="B2-noLit", literature=False)
        self.stage()
        self.assertEqual([r["step"] for r in self.events("llm")], ["diagnose", "propose"])
        d = self.runs / "B2-noLit"
        pending = json.loads((d / "pending.json").read_text())
        self.assertTrue(pending["hypotheses"])
        self.assertEqual(pending["evidence_ids"], [])
        self.assertFalse((d / "evidence.jsonl").exists())
        self.assertTrue((d / "it01/request.json").exists())

    def test_invented_citation_rejected_after_retry(self):
        invented = dict(MockLLM.PROPOSALS[0], evidence_ids=["E1", "unknown"])
        with patch.object(MockLLM, "PROPOSALS", [invented]), patch.object(loop, "submit") as submit:
            self.stage()
            submit.assert_not_called()
        self.assertEqual(self.events("llm")[-1]["step"], "propose_fix")
        decision, = self.events("iteration")
        self.assertEqual(decision["status"], "invalid_proposal")
        self.assertFalse(decision["accepted"])
        self.assertFalse(self.request.exists())

    def test_changed_split_rejected_on_resume(self):
        self.stage()
        write_json(self.split, dict(train=["val"], val=["train"], test=["test"]))
        with self.assertRaisesRegex((ValueError, SystemExit), "data_signature|data changed"):
            self.stage(resume=True)
        self.assertEqual(len(self.events("llm")), 3)
        self.assertFalse(self.events("trial"))

    def test_staged_worker_resume_is_idempotent(self):
        self.stage()
        request = json.loads(self.request.read_text())
        self.assertEqual(request.pop("config")["loss"]["name"], "ce_dice")
        self.assertEqual([r["step"] for r in self.events("llm")], ["diagnose", "literature", "propose"])
        with patch.object(MockLLM, "run", side_effect=AssertionError("unexpected repeated call")):
            self.stage(resume=True)  # worker still pending
            self.assertFalse(self.events("trial"))
            write_json(self.request.with_name("summary.json"), reply(request, .810))
            self.stage(resume=True)  # collect result
            self.stage(resume=True)  # no-op after completion
        self.assertFalse((self.arm / "pending.json").exists())
        self.assertEqual(len(self.events("trial")), 1)
        decision, = self.events("iteration")
        self.assertTrue(decision["accepted"])
        self.assertEqual(decision["evidence_ids"], ["E1"])
        self.assertEqual([c["id"] for c in decision["evidence"]], ["E1"])
        self.assertEqual(json.loads((self.arm / "state.json").read_text())["best_tag"], "it01")

    def test_wrong_worker_result_not_recorded(self):
        self.stage()
        request = json.loads(self.request.read_text())
        request.pop("config")
        request["fingerprint"] = "different-config"
        write_json(self.request.with_name("summary.json"), reply(request, .990))
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.stage(resume=True)
        self.assertFalse(self.events("trial"))
        self.assertFalse(self.events("iteration"))
        self.assertTrue((self.arm / "pending.json").exists())


if __name__ == "__main__":
    unittest.main()
