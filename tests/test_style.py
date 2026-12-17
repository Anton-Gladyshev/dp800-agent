"""CycleGAN style transfer for synthetic data (CPU, tiny): unchanged style none, translate, guard, schema, smoke."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch

from agent import schema
from seg import data, style, synth
from tests.test_synth import _real

P = {"n_images": 3, "size": 128, "martensite_fraction": [0.2, 0.3], "grain_size_px": 30, "island_size_px": 6}


def _old_seed(p: dict, scale: float) -> int:
    """The seed formula of the generator before the style stage existed (no style keys in DEFAULTS)."""
    old = {k: v for k, v in synth.params_with_defaults(p).items() if k not in synth.STYLE_KEYS}
    return int(hashlib.sha1(json.dumps({**old, "scale": scale}, sort_keys=True).encode()).hexdigest()[:8], 16)


class StyleNoneTests(unittest.TestCase):
    def test_none_is_default_and_unchanged(self):
        self.assertEqual(synth.DEFAULTS["style"], "none")
        p = synth.params_with_defaults(P)
        self.assertEqual(synth._seed({**p, "scale": 0.5}), _old_seed(P, 0.5))
        a = synth.generate(P, _real(), data.Sample, 0.5)
        b = synth.generate(dict(P, style="none"), _real(), data.Sample, 0.5)
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertTrue(np.array_equal(x.image, y.image) and np.array_equal(x.mask, y.mask))
        with self.assertRaises(ValueError):
            synth.generate(dict(P, style="diffusion"), _real(), data.Sample, 0.5)

    def test_missing_weights_is_a_clear_error(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.dict("os.environ", {"DP800_RESOURCE_DIR": t}, clear=False):
            import os
            os.environ.pop("DP800_STYLE_WEIGHTS", None)
            with self.assertRaises(FileNotFoundError):
                synth.generate(dict(P, style="cyclegan"), _real(), data.Sample, 0.5)


class TranslateTests(unittest.TestCase):
    def test_shape_dtype_and_roundtrip(self):
        torch.manual_seed(0)
        gen = style.Generator(ngf=4, n_blocks=1).eval()
        for shape in ((50, 70), (64, 64), (33, 17)):
            img = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
            out = style.translate(gen, img)
            self.assertEqual(out.shape, shape)
            self.assertEqual(out.dtype, np.uint8)
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "g.pt"
            torch.save(gen.state_dict(), path)
            sha = style._sha256(path)
            style.sidecar(path).write_text(json.dumps({"params": {"ngf": 4, "n_blocks": 1}, "sha256": sha}))
            g2 = style.load(path, "cpu")
            img = np.full((40, 40), 120, np.uint8)
            self.assertTrue(np.array_equal(style.translate(gen, img), style.translate(g2, img)))
            style.sidecar(path).write_text(json.dumps({"params": {"ngf": 4, "n_blocks": 1}, "sha256": "0" * 64}))
            with self.assertRaises(ValueError):
                style.load(path, "cpu")


class GuardTests(unittest.TestCase):
    def test_fraction_guard(self):
        mask = np.zeros((100, 100), np.uint8)
        mask[:, :25] = 1
        img = np.where(mask == 1, 210, 60).astype(np.uint8)
        self.assertTrue(synth.label_consistent(img, mask, 0.08)[0])
        self.assertAlmostEqual(synth.bright_fraction(img), 0.25, delta=0.03)
        self.assertFalse(synth.label_consistent(255 - img, mask, 0.08)[0])  # 75 % bright vs 25 % martensite

    def test_generate_drops_mismatched_samples(self):
        procedural = dict(P, texture="procedural")
        with mock.patch.object(synth, "_style_translator", return_value=lambda im: im):
            kept = synth.generate(dict(procedural, style="cyclegan"), _real(), data.Sample, 0.5)
        plain = synth.generate(procedural, _real(), data.Sample, 0.5)
        self.assertEqual(len(kept), 3)  # identity "translation" keeps labels consistent
        self.assertTrue(np.array_equal(kept[0].image, plain[0].image))   # same renders, same masks
        with mock.patch.object(synth, "_style_translator", return_value=lambda im: 255 - im):
            dropped = synth.generate(dict(procedural, style="cyclegan"), _real(), data.Sample, 0.5)
        self.assertEqual(dropped, [])  # inverted contrast: bright fraction no longer matches the mask


class SchemaTests(unittest.TestCase):
    def test_style_values(self):
        for v in ("none", "cyclegan"):
            self.assertEqual(schema.validate({"synthetic": {"fraction": 0.2, "style": v}}, synthetic=True), [])
        for v in ("gan", True, None, ["cyclegan"]):
            self.assertTrue(schema.validate({"synthetic": {"fraction": 0.2, "style": v}}, synthetic=True))
        self.assertIn("cyclegan", schema.describe(synthetic=True))


class SmokeTrainTests(unittest.TestCase):
    def test_cpu_smoke_train(self):
        from scripts import train_style
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "im").mkdir()
            (root / "gt").mkdir()
            rng = np.random.default_rng(0)
            split = {"train": ["f1", "f2"], "val": ["f3"], "test": ["f4"]}
            for k in split["train"]:
                m = (cv2.GaussianBlur(rng.random((96, 96)).astype(np.float32), (0, 0), 4) > 0.5).astype(np.uint8)
                cv2.imwrite(str(root / "im" / f"{k}.png"), np.where(m == 1, 190, 80).astype(np.uint8))
                cv2.imwrite(str(root / "gt" / f"{k}.png"), m)
            for k in split["val"] + split["test"]:  # unreadable: any attempt to load them fails the test
                (root / "im" / f"{k}.png").write_bytes(b"not an image")
                (root / "gt" / f"{k}.png").write_bytes(b"not an image")
            (root / "split.json").write_text(json.dumps(split))
            cfg = {"data": {"root": str(root), "split_file": str(root / "split.json"),
                            "split_sizes": {"train": 2, "val": 1, "test": 1}, "classes": ["ferrite", "martensite"],
                            "label_map": {0: 0, 1: 1, 255: 255}, "train_pool": {"images": "im", "masks": "gt"}},
                   "input": {"scale": 1.0, "clahe": False}}
            (root / "cfg.json").write_text(json.dumps(cfg))  # JSON is valid YAML
            out = root / "style" / "cyclegan_smoke.pt"
            meta = train_style.main(["--config", str(root / "cfg.json"), "--out", str(out), "--cpu-smoke",
                                     "--steps", "5", "--scale", "0.5", "--crop", "32", "--synth-size", "128",
                                     "--log-every", "2", "--sample-every", "2"])
            self.assertTrue(out.exists())
            side = json.loads(style.sidecar(out).read_text())
            self.assertEqual(side["sha256"], style._sha256(out))
            self.assertEqual(side["params"]["steps"], 5)
            self.assertEqual(meta["params"]["n_domain_b"], 2)
            pngs = sorted(p.name for p in out.parent.glob("*.png"))
            self.assertTrue(any("step000002" in n for n in pngs) and any("step000005" in n for n in pngs))
            trip = cv2.imread(str(out.parent / pngs[-1]), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(trip.shape, (64, 3 * 64 + 8))
            gen = style.load(out, "cpu")
            self.assertEqual(style.translate(gen, np.zeros((30, 30), np.uint8)).shape, (30, 30))
            # The trained weights plug into the generator through DP800_STYLE_WEIGHTS.
            with mock.patch.dict("os.environ", {"DP800_STYLE_WEIGHTS": str(out)}):
                s = synth.generate(dict(P, style="cyclegan", style_max_fraction_gap=1.0), _real(), data.Sample, 0.5)
            self.assertEqual(len(s), 3)
            self.assertEqual(s[0].image.dtype, np.uint8)
            self.assertEqual(s[0].image.shape, (64, 64))


if __name__ == "__main__":
    unittest.main()
