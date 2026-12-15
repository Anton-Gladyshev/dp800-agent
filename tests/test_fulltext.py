import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent import fulltext

PAGES = {1: "Introduction to steel.", 3: "We train with Adam at a learning rate of 1e-4 and a batch\nsize of 8 for 200 epochs."}


class FullTextTest(unittest.TestCase):
    def test_quotes_must_occur_in_the_text(self):
        values = [
            {"name": "learning rate", "value": "1e-4", "page": 3, "quote": "Adam at a learning rate of 1e-4"},
            {"name": "batch size", "value": "8", "page": 1, "quote": "a batch size of 8 for 200 epochs"},  # wrong page
            {"name": "loss", "value": "dice", "page": 3, "quote": "we use a Dice loss for all experiments"},  # invented
        ]
        kept = fulltext.verify(values, PAGES)
        self.assertEqual([v["name"] for v in kept], ["learning rate", "batch size"])
        self.assertEqual(kept[1]["page"], 3)  # corrected to the page that holds the quote

    def test_select_prefers_method_pages_within_budget(self):
        pages = {1: "abstract", 2: "learning rate batch epoch loss augment " * 10, 3: "x" * (fulltext.MAX_CHARS + 1)}
        self.assertEqual([n for n, _ in fulltext.select(pages)], [1, 2])

    def test_enrich_caches_and_skips_failures(self):
        cards = [{"id": "E1", "title": "A", "source_id": "arxiv:2401.01147"},
                 {"id": "E2", "title": "B", "source_id": "doi:10.1/x"}]
        calls = []

        def fake_call(llm, a, it, step, prompt, shape):
            calls.append(step)
            return type("R", (), {"data": {"values": [{"name": "learning rate", "value": "1e-4", "page": 3,
                                                       "quote": "Adam at a learning rate of 1e-4"}],
                                           "data_links": ["https://zenodo.org/records/1"]}})()

        def pdf(card):
            return ("https://arxiv.org/pdf/2401.01147", "arXiv PDF") if card["id"] == "E1" else (None, None)

        with tempfile.TemporaryDirectory() as d, patch.object(fulltext, "locate_pdf", side_effect=pdf), \
                patch.object(fulltext, "_get", return_value=b"%PDF-1.4"), \
                patch.object(fulltext, "read_pages", return_value=PAGES):
            a = {"fulltext_cache": d, "fulltext_max_papers": 2}
            out = fulltext.enrich(fake_call, None, a, 1, [dict(c) for c in cards])
            again = fulltext.enrich(fake_call, None, a, 2, [dict(c) for c in cards])
            self.assertEqual(len(list(Path(d).glob("*.json"))), 2)
        self.assertEqual(calls, ["fulltext"])  # second iteration reads from the cache
        self.assertEqual(out[0]["full_text"]["values"][0]["value"], "1e-4")
        self.assertEqual(again[0]["full_text_data_links"], ["https://zenodo.org/records/1"])
        self.assertNotIn("full_text", out[1])


if __name__ == "__main__":
    unittest.main()


class EndpointTest(unittest.TestCase):
    def test_self_hosted_endpoint_sets_env_and_records_no_spend(self):
        import json
        import subprocess
        from agent.llm import ClaudeCLI
        seen = {}

        def fake_run(cmd, **kw):
            seen["env"], seen["cmd"] = kw.get("env"), cmd
            out = {"type": "result", "subtype": "success", "result": "{}", "structured_output": {"ok": True},
                   "total_cost_usd": 0.8, "usage": {"input_tokens": 10}}
            return subprocess.CompletedProcess(cmd, 0, json.dumps(out), "")

        llm = ClaudeCLI(max_budget_usd_per_call=1.0,
                        endpoint={"base_url": "https://llm.example.org", "token": "none", "free": True})
        with patch("agent.llm.subprocess.run", side_effect=fake_run):
            r = llm.run("x", "llm3", schema={"type": "object"})
        self.assertEqual(seen["env"]["ANTHROPIC_BASE_URL"], "https://llm.example.org")
        self.assertNotIn("--max-budget-usd", seen["cmd"])
        self.assertEqual(r.cost_usd, 0.0)
