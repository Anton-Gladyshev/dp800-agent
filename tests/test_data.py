"""Small regressions using temporary grayscale masks and CPU-only, deterministic predictions."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from seg.data import find_pairs, load_split, read_mask
from seg.infer import predict_sample
from seg.metrics import evaluate
from seg.signature import data_signature, validate_split


class DataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.split = {"train": ["field_0001"], "val": ["field_0002"], "test": ["field_0003"]}
        self.sizes = {"train": 1, "val": 1, "test": 1}
        self.manifest = self.root / "split.json"
        self.manifest.write_text(json.dumps(self.split))
        self.cfg = {
            "data": {"root": str(self.root), "split_file": str(self.manifest), "split_sizes": self.sizes,
                     "classes": ["ferrite", "martensite"], "label_map": {0: 0, 1: 1, 255: 255},
                     "train_pool": {"images": "im", "masks": "gt"}},
            "input": {"scale": .5}, "infer": {},
        }
        (self.root / "im").mkdir()
        (self.root / "gt").mkdir()
        self.gt = np.array([[0, 0, 1, 1], [1, 0, 0, 255]], np.uint8)
        for k in ("field_0001", "field_0002"):
            cv2.imwrite(str(self.root / "im" / f"{k}_0000.png"), self.gt)
            cv2.imwrite(str(self.root / "gt" / f"{k}.png"), self.gt)

    def test_native_validation_with_no_test_files(self):
        split = load_split(self.cfg)
        self.assertEqual(split["train"][0].mask.shape, (1, 2))
        sample = split["val"][0]
        self.assertEqual(sample.image.shape, (1, 2))
        np.testing.assert_array_equal(sample.mask, self.gt)
        # Interpolating probabilities before argmax gives [0,1,1,1] instead of [0,0,1,1].
        p = np.array([[[.51, 0.]], [[.49, 1.]]], np.float32)
        with patch("seg.infer.predict_probs", return_value=p):
            pred = predict_sample(None, sample, self.cfg, None, "cpu", 2)
        np.testing.assert_array_equal(pred, [[0, 1, 1, 1], [0, 1, 1, 1]])
        m = evaluate([self.gt], [pred], ["val"])
        self.assertEqual(m["confusion"], [[1, 3], [1, 2]])
        self.assertAlmostEqual(m["precision"]["1"], 2 / 5)
        self.assertAlmostEqual(m["recall"]["1"], 2 / 3)
        self.assertAlmostEqual(m["frac_mae_pp"], 200 / 7)

    def test_separate_validation_folder(self):
        for folder in ("im", "gt"):
            val_dir = self.root / ("val_" + folder)
            val_dir.mkdir()
            for src in (self.root / folder).glob("field_0002*"):
                src.rename(val_dir / src.name)
        self.cfg["data"]["val_pool"] = {"images": "val_im", "masks": "val_gt"}
        split = load_split(self.cfg)
        self.assertEqual(split["val"][0].name, "field_0002")
        np.testing.assert_array_equal(split["val"][0].mask, self.gt)

    def test_missing_label_and_geometry(self):
        p = self.root / "gt" / "field_0001.png"
        with self.assertRaisesRegex(ValueError, "unmapped"):
            read_mask(p, {0: 0, 1: 1})
        cv2.imwrite(str(p), self.gt[:, :2])
        with self.assertRaisesRegex(ValueError, "mismatched"):
            load_split(self.cfg)

    def test_duplicate_pair(self):
        (self.root / "im" / "field_0001.png").touch()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            find_pairs(self.root, "im", "gt")

    def test_split_integrity(self):
        with self.assertRaisesRegex(ValueError, "143"):
            validate_split(self.split)
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_split(dict(self.split, test=["field_0002"]), self.sizes)
        groups = {"field_0001": "A", "field_0002": "A", "field_0003": "B"}
        with self.assertRaisesRegex(ValueError, "multiple partitions"):
            validate_split(dict(self.split, groups=groups), self.sizes)

    def test_signature(self):
        original = data_signature(self.cfg)
        self.manifest.write_text(json.dumps(self.split, sort_keys=True, indent=2))
        self.assertEqual(original, data_signature(self.cfg))
        self.manifest.write_text(json.dumps(dict(self.split, test=["changed"])))
        self.assertNotEqual(original, data_signature(self.cfg))
        self.manifest.write_text(json.dumps(self.split))
        self.cfg["data"]["label_map"][1] = 255
        self.assertNotEqual(original, data_signature(self.cfg))


if __name__ == "__main__":
    unittest.main()
