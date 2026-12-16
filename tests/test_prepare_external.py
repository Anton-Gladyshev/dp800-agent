"""Polygon tables and colour masks become trainable pairs with described label values."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts import find_data, prepare_external as prep
from seg import data


class PrepareExternalTests(unittest.TestCase):
    def test_polygon_csv_becomes_pairs(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t)
            (f / "x/PNG").mkdir(parents=True)
            for n in ("IMG_1", "IMG_2", "IMG_3"):
                cv2.imwrite(str(f / "x/PNG" / f"{n}.png"), np.full((50, 60), 90, np.uint8))
            (f / "ann_polygon.csv").write_text(
                "image_url;point;polygon\nIMG_1.png;(1, 1);[(10, 10), (30, 10), (30, 30)]\n"
                "IMG_2.png;(2, 2);[(5, 5), (20, 5), (20, 25), (5, 25)]\n")
            rows = prep.describe(f)
            dirs = [r["dir"] for r in rows]
            self.assertEqual(dirs[:2], ["derived/ann_polygon/images", "derived/ann_polygon/masks"])
            masks = next(r for r in rows if r["dir"] == "derived/ann_polygon/masks")
            self.assertEqual(masks["values"], [0, 1])
            self.assertEqual(masks["derived"]["pairs"], 2)
            pairs = data.find_pairs(f, "derived/ann_polygon/images", "derived/ann_polygon/masks")
            self.assertEqual([p[0] for p in pairs], ["IMG_1", "IMG_2"])

    def test_colour_masks_become_ids(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t)
            (f / "Labels_rgb").mkdir()
            m = np.zeros((20, 20, 3), np.uint8)
            m[:, 10:] = (0, 0, 255)
            cv2.imwrite(str(f / "Labels_rgb/a.png"), m)
            rows = prep.describe(f)
            ids = next(r for r in rows if r["dir"] == "derived/Labels_rgb_ids")
            self.assertEqual(ids["kind"], "integer label mask")
            self.assertEqual(ids["derived"]["palette"], {"#000000": 0, "#ff0000": 1})

    def test_release_links(self):
        body = "[labels.zip](https://github.com/user-attachments/files/17261163/labels.zip) junk https://evil.com/x.zip"
        found = [m.group(1) for m in find_data.RELEASE_FILE.finditer(body)]
        self.assertEqual(found, ["labels.zip"])
        self.assertTrue(find_data.OPEN.match("mit-license"))


if __name__ == "__main__":
    unittest.main()
