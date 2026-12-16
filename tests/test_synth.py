"""Synthetic DP micrographs: exact masks, requested martensite fraction, deterministic, training only."""
import unittest

import numpy as np

from agent import protocol, schema
from seg import data, synth


def _real(n=3, size=200):
    rng = np.random.default_rng(1)
    out = []
    for i in range(n):
        m = (rng.random((size, size)) > 0.7).astype(np.uint8)
        img = np.where(m == 1, 200, 70).astype(np.uint8)
        out.append(data.Sample(f"r{i}", img, m))
    return out


class SynthTests(unittest.TestCase):
    def test_generate(self):
        p = {"fraction": 0.2, "n_images": 3, "size": 256, "martensite_fraction": [0.2, 0.2],
             "grain_size_px": 40, "island_size_px": 8}
        for placement in synth.PLACEMENTS:
            for texture in synth.TEXTURES:
                s = synth.generate(dict(p, placement=placement, texture=texture), _real(), data.Sample, 0.5)
                self.assertEqual(len(s), 3)
                self.assertEqual(s[0].image.shape, (128, 128))
                self.assertEqual(sorted(np.unique(s[0].mask)), [0, 1])
                self.assertAlmostEqual(float(s[0].mask.mean()), 0.2, delta=0.03)
        a = synth.generate(p, _real(), data.Sample, 0.5)
        b = synth.generate(p, _real(), data.Sample, 0.5)
        self.assertTrue(np.array_equal(a[1].image, b[1].image))

    def test_schema_and_candidate(self):
        ok = {"fraction": 0.2, "placement": "boundary", "martensite_fraction": [0.15, 0.3]}
        self.assertEqual(schema.validate({"synthetic": ok}, synthetic=True), [])
        self.assertTrue(schema.validate({"synthetic": ok}))
        self.assertTrue(schema.validate({"synthetic": dict(ok, fraction=0.8)}, synthetic=True))
        self.assertTrue(schema.validate({"synthetic": dict(ok, gan=True)}, synthetic=True))
        cfg = {"model": {"arch": "Unet", "encoder": "resnet34", "encoder_weights": "none"}}
        a = {"allow_synthetic": True, "allow_pretrained_changes": True}
        t = protocol.candidate(cfg, {"synthetic": ok}, ["E1"], a, {})
        self.assertEqual(t["synthetic"], ok)
        self.assertNotIn("synthetic", protocol.candidate(t, {"synthetic": None}, ["E1"], a, {}))
        with self.assertRaises(ValueError):
            protocol.candidate(cfg, {"synthetic": ok}, ["E1"], {"allow_pretrained_changes": True}, {})


if __name__ == "__main__":
    unittest.main()


class RouteTests(unittest.TestCase):
    def test_route_cards_recorded_and_reused(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest import mock
        from agent import loop
        cards = [{"id": "E9", "title": "t", "doi_or_url": "10.1/x", "finding": "f", "suggested_change": "s",
                  "basis": "abstract", "method": "m", "limitation": "l"}]
        with tempfile.TemporaryDirectory() as t:
            a = {"arm": "B2", "runs": t, "synthetic_reference": {}, "synth_route_every": 5}
            arm = Path(t) / "B2"
            arm.mkdir()
            fake = mock.Mock(return_value=mock.Mock(verified_cards=cards))
            with mock.patch.object(loop, "call", fake):
                got = loop.synth_route(None, a, 3, arm)
                self.assertEqual([c["id"] for c in got], ["S1"])
                self.assertTrue(got[0]["route"])
                loop.synth_route(None, a, 6, arm)   # reused within the refresh interval
                self.assertEqual(fake.call_count, 1)
                loop.synth_route(None, a, 8, arm)   # refreshed
                self.assertEqual(fake.call_count, 2)
            rows = [json.loads(x) for x in (Path(t) / "ledger.jsonl").read_text().splitlines()]
            self.assertEqual([r["kind"] for r in rows], ["synth_route", "synth_route"])


class DataOnlyTests(unittest.TestCase):
    def test_only_data_keys(self):
        ok = {"synthetic": {"fraction": 0.2}}
        self.assertEqual(schema.validate(ok, synthetic=True, data_only=True), [])
        errs = schema.validate({"optim.lr": 1e-3}, synthetic=True, data_only=True)
        self.assertTrue(any("fixed" in e for e in errs))
        self.assertNotIn("optim.lr", schema.describe(synthetic=True, data_only=True))
        self.assertIn("synthetic", schema.describe(synthetic=True, data_only=True))

    def test_synth_config_loads(self):
        from seg import config as C
        a = C.load("configs/agent_synth.yaml")
        self.assertTrue(a["data_only"] and a["allow_synthetic"] and not a["allow_pretrained_changes"])
