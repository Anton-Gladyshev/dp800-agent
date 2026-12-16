"""External open datasets enter training only, through checked folders and label maps."""
import os
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

from agent import protocol, schema
from scripts import find_data
from seg import data


def _pair(folder: Path, name: str, values=(0, 1)):
    (folder / "img").mkdir(parents=True, exist_ok=True)
    (folder / "lab").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / "img" / f"{name}.png"), np.full((64, 64), 120, np.uint8))
    m = np.full((64, 64), values[0], np.uint8)
    m[:, 32:] = values[1]
    cv2.imwrite(str(folder / "lab" / f"{name}.png"), m)


CFG = {"input": {"scale": 1.0, "crop": 32, "clahe": False, "normalize": "per_image"},
       "aug": {"flip": False}, "data": {"label_map": {0: 0, 1: 1}}}


class ExternalDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = os.getcwd()
        os.chdir(self.tmp.name)
        _pair(Path("data/external/zenodo_1/x/a.zip/set"), "s1", values=(3, 7))

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def entry(self, **kw):
        e = {"root": "data/external/zenodo_1", "images": "x/a.zip/set/img", "masks": "x/a.zip/set/lab",
             "label_map": {"3": 0, "7": 1}, "fraction": 0.3}
        e.update(kw)
        return e

    def test_load_extra_maps_labels(self):
        pools = data.load_extra({**CFG, "extra_data": [self.entry()]})
        (samples, frac), = pools
        self.assertEqual(frac, 0.3)
        self.assertEqual(sorted(np.unique(samples[0].mask)), [0, 1])

    def test_unmapped_label_fails(self):
        with self.assertRaises(ValueError):
            data.load_extra({**CFG, "extra_data": [self.entry(label_map={"3": 0})]})

    def test_paths_must_stay_inside_external(self):
        for bad in (self.entry(root="data/dp800"), self.entry(images="../img"), self.entry(root="/etc")):
            with self.assertRaises(ValueError):
                data.load_extra({**CFG, "extra_data": [bad]})

    def test_sampler_mixes_and_is_unchanged_without_extra(self):
        own = [data.Sample("o", np.zeros((64, 64), np.uint8), np.zeros((64, 64), np.uint8))]
        ext = [data.Sample("e", np.full((64, 64), 255, np.uint8), np.ones((64, 64), np.uint8))]
        a = data.CropSampler(own, CFG, None, np.random.default_rng(0))
        b = data.CropSampler(own, CFG, None, np.random.default_rng(0), extra=[])
        self.assertTrue(np.array_equal(a.batch(4)[0], b.batch(4)[0]))
        s = data.CropSampler(own, CFG, None, np.random.default_rng(0), extra=[(ext, 0.3)])
        share = np.mean([s._pick().name == "e" for _ in range(4000)])
        self.assertAlmostEqual(share, 0.3, delta=0.04)


class AgentSideTests(unittest.TestCase):
    DS = {"R5": {"path": "data/external/zenodo_1", "url": "u", "license": "cc-by-4.0",
                 "inventory": [{"dir": "img"}, {"dir": "lab"}]}}

    def test_schema(self):
        ok = [{"resource": "R5", "images": "img", "masks": "lab", "label_map": {"1": 0, "2": 1}, "fraction": 0.2}]
        self.assertEqual(schema.validate({"extra_data": ok}, extra=True), [])
        self.assertTrue(schema.validate({"extra_data": ok}))  # not editable unless the run allows it
        self.assertTrue(schema.validate({"extra_data": [dict(ok[0], fraction=0.9)]}, extra=True))
        self.assertTrue(schema.validate({"extra_data": [dict(ok[0], label_map={"1": 4})]}, extra=True))

    def test_resolve(self):
        e = [{"resource": "R5", "images": "img", "masks": "lab", "label_map": {"1": 0}, "fraction": 0.2}]
        out = protocol.resolve_extra(e, ["E1", "R5"], self.DS)
        self.assertEqual(out[0]["root"], "data/external/zenodo_1")
        for ids, ds, ent in ((["E1"], self.DS, e), (["R5"], {}, e),
                             (["R5"], self.DS, [dict(e[0], images="other")])):
            with self.assertRaises(ValueError):
                protocol.resolve_extra(ent, ids, ds)

    def test_extract_and_inventory(self):
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t)
            with zipfile.ZipFile(folder / "d.zip", "w") as z:
                z.writestr("set/img/a.png", b"x")
                z.writestr("set/lab/a.png", b"x")
                z.writestr("../evil.png", b"x")
            find_data._extract(folder, 10 ** 6)
            self.assertFalse((folder.parent / "evil.png").exists())
            dirs = {r["dir"] for r in find_data.inventory(folder)}
            self.assertEqual(dirs, {"x/d.zip/set/img", "x/d.zip/set/lab"})


if __name__ == "__main__":
    unittest.main()
