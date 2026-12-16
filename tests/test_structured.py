import importlib.util
import json
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from agent import figures, structured
from agent.llm import ClaudeCLI
from agent.prompts import PROPOSE_SCHEMA


GOOD = {"changes": {"optim.lr": 0.001}, "hypothesis": "h", "evidence_ids": ["E1"],
        "target_metric": "miou", "expected_effect": "+0.01", "provenance": {"optim.lr": {"source": "E1", "detail": "d"}}}


def _cli_out(result_text, cost=0.0):
    return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(
        {"type": "result", "subtype": "success", "result": result_text, "total_cost_usd": cost, "usage": {}}))


class ExtractTests(unittest.TestCase):
    def test_prose_and_trailing_comma(self):
        text = 'Sure! Here it is:\n{"changes": {"optim.lr": 0.001,}, "evidence_ids": ["E1"],}\nThanks'
        self.assertEqual(structured.extract(text)["changes"], {"optim.lr": 0.001})

    def test_python_literal(self):
        self.assertEqual(structured.extract("{'a': True, 'b': None}"), {"a": True, "b": None})

    def test_prefers_conforming_candidate(self):
        text = 'Example: {"x": 1}. Answer: ' + json.dumps(GOOD)
        self.assertEqual(structured.extract(text, PROPOSE_SCHEMA), GOOD)

    def test_braces_inside_strings(self):
        d = dict(GOOD, hypothesis="a } tricky { string \\\" with quote")
        self.assertEqual(structured.extract("x " + json.dumps(d) + " y", PROPOSE_SCHEMA), d)


class ConformTests(unittest.TestCase):
    def test_evidence_ids_coercions(self):
        for raw, want in ((None, []), ("", []), ("E1", ["E1"]), ("E1, E2", ["E1", "E2"])):
            d, errors = structured.conform(dict(GOOD, evidence_ids=raw), PROPOSE_SCHEMA)
            self.assertEqual((d["evidence_ids"], errors), (want, []), raw)

    def test_errors_are_reported(self):
        d, errors = structured.conform({"changes": "nope", "target_metric": "speed"}, PROPOSE_SCHEMA)
        self.assertTrue(any("$.changes" in e for e in errors))
        self.assertTrue(any("$.hypothesis is required" in e for e in errors))
        self.assertTrue(any("target_metric" in e for e in errors))

    def test_changes_json_string(self):
        d, errors = structured.conform(dict(GOOD, changes='{"optim.lr": 0.001}'), PROPOSE_SCHEMA)
        self.assertEqual((d["changes"], errors), ({"optim.lr": 0.001}, []))

    def test_coerce_values(self):
        self.assertEqual(structured.coerce_values({"input.scale": "0.75", "infer.tta": "flip", "aug.rot90": "false",
                                                   "x": "1e-3"}),
                         {"input.scale": 0.75, "infer.tta": "flip", "aug.rot90": False, "x": 0.001})


class RepairTests(unittest.TestCase):
    def test_free_endpoint_repairs_bad_reply(self):
        replies = [_cli_out("I think we should lower the learning rate."), _cli_out(json.dumps(GOOD))]
        cli = ClaudeCLI(endpoint={"base_url": "http://x", "free": True})
        with mock.patch.object(subprocess, "run", side_effect=replies) as run:
            r = cli.run("prompt", "m", schema=PROPOSE_SCHEMA)
        self.assertEqual((r.data, r.error, r.repairs), (GOOD, None, 1))
        self.assertIn("could not be used", run.call_args_list[1].kwargs["input"])

    def test_repair_fixes_schema_error_and_sums_cost(self):
        bad = dict(GOOD)
        del bad["hypothesis"]
        replies = [_cli_out(json.dumps(bad), 0.1), _cli_out(json.dumps(GOOD), 0.2)]
        with mock.patch.object(subprocess, "run", side_effect=replies):
            r = ClaudeCLI().run("prompt", "m", schema=PROPOSE_SCHEMA, max_budget_usd=1.0)
        self.assertEqual(r.data, GOOD)
        self.assertAlmostEqual(r.cost_usd, 0.3)

    def test_gives_up_after_limit_and_keeps_data(self):
        bad = dict(GOOD, target_metric="speed")
        with mock.patch.object(subprocess, "run", side_effect=[_cli_out(json.dumps(bad))] * 2):
            r = ClaudeCLI().run("prompt", "m", schema=PROPOSE_SCHEMA)
        self.assertEqual((r.data["target_metric"], r.error, r.repairs), ("speed", None, 1))

    def test_no_retry_after_cli_failure(self):
        fail = SimpleNamespace(returncode=1, stderr="", stdout=json.dumps({"is_error": True, "subtype": "error"}))
        with mock.patch.object(subprocess, "run", side_effect=[fail]) as run:
            r = ClaudeCLI().run("prompt", "m", schema=PROPOSE_SCHEMA)
        self.assertEqual(run.call_count, 1)
        self.assertIsNotNone(r.error)

    def test_images_enable_read_only(self):
        tmp = Path(self.id().replace(".", "_") + ".png")
        tmp.write_bytes(b"\x89PNG fake")
        self.addCleanup(tmp.unlink)
        seen = {}

        def fake(cmd, **kw):
            seen["cmd"] = cmd
            seen["files"] = sorted(p.name for p in Path(kw["cwd"]).iterdir())
            return _cli_out(json.dumps({"figures": []}))
        with mock.patch.object(subprocess, "run", side_effect=fake):
            ClaudeCLI().run("p", "m", schema=figures.SCHEMA, images=[str(tmp)])
        cmd = seen["cmd"]
        self.assertEqual(cmd[cmd.index("--tools") + 1], "Read")
        self.assertIn("Read(./*.png)", cmd)
        self.assertEqual(seen["files"], ["figure1.png"])


class FigureTests(unittest.TestCase):
    def test_stated_value_needs_quote_in_text(self):
        entries = [{"martensite_fraction": {"value": 0.3, "source": "stated", "quote": "a martensite fraction of 30 percent was obtained"},
                    "grain_size_um": {"value": 5, "source": "stated", "quote": "this sentence is not in the paper at all"}}]
        out = figures._verify(entries, {1: "After annealing, a martensite fraction of 30 percent was obtained."})
        self.assertEqual(out[0]["martensite_fraction"]["source"], "stated")
        self.assertEqual(out[0]["grain_size_um"]["source"], "estimated")

    @unittest.skipUnless(importlib.util.find_spec("pymupdf"), "PyMuPDF is a controller dependency")
    def test_crop_finds_captioned_micrograph(self):
        import pymupdf
        doc = pymupdf.open()
        page = doc.new_page()
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 150), 0)
        pix.clear_with(200)
        page.insert_image(pymupdf.Rect(72, 72, 372, 297), pixmap=pix)
        page.insert_text((72, 320), "Fig. 2. SEM micrograph of DP800 steel showing martensite islands.")
        page.insert_text((72, 500), "Fig. 3. Stress-strain curves.")
        out = Path(self.id().replace(".", "_"))
        out.mkdir(exist_ok=True)
        self.addCleanup(lambda: [p.unlink() for p in out.iterdir()] and None or out.rmdir())
        figs = figures._crop_figures(doc.tobytes(), out)
        self.assertEqual(len(figs), 1)
        self.assertTrue(figs[0]["caption"].startswith("Fig. 2."))
        self.assertTrue(Path(figs[0]["path"]).is_file())

    def test_summary_keeps_values_and_sources(self):
        s = figures.summary([{"figure": "Fig. 2", "page": 3, "shows": "real_micrograph",
                              "island_to_grain_ratio": {"value": 0.3, "source": "estimated", "quote": ""},
                              "grain_size_um": {"value": None, "source": "unknown", "quote": ""}}])
        row = s["figures"][0]
        self.assertEqual(row["island_to_grain_ratio"], {"value": 0.3, "source": "estimated"})
        self.assertNotIn("grain_size_um", row)


if __name__ == "__main__":
    unittest.main()
