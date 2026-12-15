import unittest

from scripts import find_data


class FindDataTest(unittest.TestCase):
    def test_arxiv_id_from_card(self):
        self.assertEqual(find_data.arxiv_id({"source_id": "arxiv:2308.13917v1"}), "2308.13917")
        self.assertEqual(find_data.arxiv_id({"doi_or_url": "https://arxiv.org/abs/2401.01147"}), "2401.01147")
        self.assertIsNone(find_data.arxiv_id({"doi_or_url": "10.1016/j.matdes.2024.113031"}))

    def test_only_open_licenses_are_downloaded(self):
        for lic in ("MIT", "cc-by-4.0", "CC BY 4.0", "CC0-1.0", "Apache-2.0", "BSD-3-Clause"):
            self.assertTrue(find_data.OPEN.match(lic), lic)
        for lic in ("NOASSERTION", "other", "proprietary", "CC-BY-NC-4.0", "CC BY-ND", "mit-like", ""):
            self.assertFalse(find_data.OPEN.match(lic), lic)

    def test_tool_repositories_are_not_data(self):
        self.assertTrue(find_data.SKIP.search("https://github.com/brucemiller/LaTeXML"))
        self.assertTrue(find_data.SKIP.search("https://github.com/qubvel/segmentation_models.pytorch"))
        self.assertFalse(find_data.SKIP.search("https://github.com/nasa/pretrained-microscopy-models"))

    def test_download_skips_unlicensed_and_login_sources(self):
        rows = [{"title": "t", "sources": [
            {"url": "https://github.com/a/b", "kind": "github", "license": None, "size_bytes": 1},
            {"url": "https://www.kaggle.com/datasets/a/b", "kind": "kaggle", "license": None, "size_bytes": None}]}]
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            log = find_data.download(rows, Path(d), 10**9)
        self.assertTrue(all(e["status"].startswith("skipped") for e in log))


if __name__ == "__main__":
    unittest.main()
