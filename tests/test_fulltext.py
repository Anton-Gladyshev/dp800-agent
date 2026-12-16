import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from agent import fulltext
from agent.llm import ClaudeCLI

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


class EndpointTest(unittest.TestCase):
    def invoke(self, llm):
        out = {"type": "result", "subtype": "success", "result": "{}", "structured_output": {"ok": True},
               "total_cost_usd": 0.8, "usage": {"input_tokens": 10}}
        with patch("agent.llm.subprocess.run", return_value=subprocess.CompletedProcess([], 0, json.dumps(out))) as run:
            result = llm.run("x", "llm3", schema={"type": "object"})
        run.assert_called_once()
        self.assertIsNone(result.error)
        self.assertEqual(result.cost_usd, 0.0)
        self.assertNotIn("--max-budget-usd", run.call_args.args[0])
        return run.call_args.kwargs["env"]

    def test_literal_url_and_token_env(self):
        url = "https://model.example.org/api"
        with patch.dict(os.environ, {"MODEL_TOKEN": "mock", "ANTHROPIC_API_KEY": "unused"}, clear=True):
            env = self.invoke(ClaudeCLI(max_budget_usd_per_call=1.0,
                                        endpoint={"base_url": url, "token_env": "MODEL_TOKEN", "free": True}))
        self.assertEqual(env["ANTHROPIC_BASE_URL"], url)
        self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "mock")
        self.assertNotIn("ANTHROPIC_API_KEY", env)

    def test_self_hosted_presets_resolve_url_from_environment(self):
        url = "http://127.0.0.1:8080/model"
        for name in ("agent_b2_llm3.yaml", "agent_all_llm3.yaml"):
            config = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / name).read_text())
            endpoint = config["model_endpoint"]
            with self.subTest(name=name), patch.dict(os.environ, {"DP800_MODEL_URL": url}, clear=True):
                self.assertEqual(endpoint["base_url_env"], "DP800_MODEL_URL")
                self.assertNotIn("base_url", endpoint)
                llm = ClaudeCLI(config["cli"], config["literature_tools"], config["max_budget_usd_per_call"],
                                timeout_s=config["cli_timeout_s"], endpoint=endpoint)
                env = self.invoke(llm)
                self.assertEqual(env["ANTHROPIC_BASE_URL"], url)
                self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "none")
                self.assertNotIn("base_url", endpoint)

    def test_profile_used_only_for_matching_endpoint_and_environment_wins(self):
        endpoint = {"base_url_env": "DP800_MODEL_URL", "free": True}
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {}, clear=True):
            profile = Path(d) / ".env.controller"
            profile.write_text("DP800_TRANSPORT=shared\nDP800_MODEL_URL=https://model.example.org\n")
            with patch("agent.llm.CONTROLLER", profile):
                self.assertEqual(ClaudeCLI().endpoint, {})
                self.assertEqual(self.invoke(ClaudeCLI(endpoint=endpoint))["ANTHROPIC_BASE_URL"],
                                 "https://model.example.org")
                os.environ["DP800_MODEL_URL"] = "https://alternative.example.org"
                self.assertEqual(self.invoke(ClaudeCLI(endpoint=endpoint))["ANTHROPIC_BASE_URL"],
                                 os.environ["DP800_MODEL_URL"])

    @patch("agent.llm.read_profile", side_effect=FileNotFoundError)
    def test_missing_or_invalid_url_never_starts_cli_or_discloses_value(self, _read):
        endpoint = {"base_url_env": "DP800_MODEL_URL", "base_url": "https://fallback.example.org", "free": True}
        for value in (None, "", "  ", "bad-host", "https://", "ftp://invalid.example.org",
                      "https://user:pass@invalid.example.org", "https://bad host", "https://[invalid",
                      "https://invalid.example.org:private", "https://invalid.example.org/?key=private",
                      "https://invalid.example.org/#secret", "https://invalid.example.org\n"):
            env = {} if value is None else {"DP800_MODEL_URL": value}
            with self.subTest(value=value), patch.dict(os.environ, env, clear=True), patch("agent.llm.subprocess.run") as run:
                with self.assertRaisesRegex(ValueError, "DP800_MODEL_URL") as error:
                    ClaudeCLI(endpoint=endpoint)
                run.assert_not_called()
                if value and value.strip():
                    self.assertNotIn(value, str(error.exception))
                self.assertNotIn("private", str(error.exception))

    def test_invalid_endpoint_config_is_not_treated_as_default_backend(self):
        for endpoint in ({"free": True}, {"base_url": ""}, {"base_url_env": ""}, {"base_url_env": None},
                         {"base_url_env": "https://invalid.example.org"}):
            with self.subTest(endpoint=endpoint), patch("agent.llm.subprocess.run") as run:
                with self.assertRaisesRegex(ValueError, "model_endpoint.base_url") as error:
                    ClaudeCLI(endpoint=endpoint)
                self.assertNotIn("invalid.example.org", str(error.exception))
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
