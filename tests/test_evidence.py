"""Offline transcript fixtures. No account, external process or network needed."""
import contextlib
import io
import json
import subprocess
import unittest
from unittest.mock import patch

from agent.evidence import citation_errors, tool_names
from agent.llm import ClaudeCLI, MockLLM
from agent.prompts import LIT_SCHEMA, PROPOSE_SCHEMA
from scripts import check_valency

TOOL = "mcp__plugin_valency_valency__semantic_search_papers"
CARD = {"id": "E1", "title": "SEM ferrite segmentation", "year": 2024,
        "doi_or_url": "https://doi.org/10.1234/ExAmPle", "finding": "Abstract reports Dice loss.",
        "suggested_change": "loss.name=ce_dice"}
PAPER = {"title": "SEM ferrite segmentation", "doi": "10.1234/example"}


def transcript(papers=None, cards=None, tool=TOOL):
    papers = [PAPER] if papers is None else papers
    raw = papers if isinstance(papers, str) else json.dumps({"papers": papers})
    return [
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": tool,
                                                        "input": {"private": "do-not-log"}, "id": "call01"}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "call01",
                                                   "content": [{"type": "text", "text": raw}]}]}},
        {"type": "result", "subtype": "success", "num_turns": 4, "total_cost_usd": 0.012,
         "permission_denials": [{"tool_name": "other", "tool_input": {"private": "do-not-log"}}],
         "structured_output": {"cards": cards if cards is not None else [CARD]}}]


def invoke(events, **kwargs):
    output = "\n".join(map(json.dumps, events))
    with patch("agent.llm.subprocess.run", return_value=subprocess.CompletedProcess([], 0, output, "")) as run:
        result = ClaudeCLI(max_budget_usd_per_call=2).run(
            "test", "haiku", schema=LIT_SCHEMA, use_literature_tools=True, **kwargs)
        return result, run.call_args.args[0]


class EvidenceTests(unittest.TestCase):
    def test_match_filtered_and_logged(self):
        r, cmd = invoke(transcript(cards=[CARD, dict(CARD, id="E2", doi_or_url="10.1234/fake")]),
                        max_budget_usd=0.1)
        self.assertIsNone(r.error)
        self.assertEqual(len(r.verified_cards), 1)
        card, = r.verified_cards
        self.assertEqual(card["source_id"], "doi:10.1234/example")
        self.assertEqual(card["tool_use_id"], "call01")
        self.assertFalse(card["mock"])
        self.assertEqual(r.data["cards"], r.verified_cards)
        self.assertEqual(r.tools_used, [TOOL])
        self.assertEqual(r.denied_tools, ["other"])
        self.assertEqual(len(r.retrievals[0]["result_sha256"]), 64)
        self.assertNotIn("do-not-log", repr(r))
        self.assertIn("stream-json", cmd)
        self.assertIn("--verbose", cmd)
        self.assertIn(TOOL, cmd)
        self.assertNotIn("mcp__plugin_valency_valency", cmd)
        self.assertEqual(cmd[cmd.index("--max-budget-usd") + 1], "0.1")
        self.assertEqual(r.cost_usd, 0.012)

    def test_reject_ungrounded(self):
        missing = transcript()
        missing[1]["message"]["content"][0]["tool_use_id"] = "different"
        failed = transcript()
        failed[1]["message"]["content"][0]["is_error"] = True
        failed_cli = transcript()
        failed_cli[-1]["is_error"] = True
        for events in [transcript()[-1:], transcript()[1:], failed, failed_cli, missing, transcript(cards=[]),
                       transcript(tool=TOOL.replace("valency", "other")), transcript(tool=TOOL+"X"),
                       transcript(cards=[CARD, CARD]), transcript(cards=[dict(CARD, title="SEM")]),
                       transcript(cards=[dict(CARD, doi_or_url=CARD["doi_or_url"] + "?signed=abc")]),
                       transcript(cards=[dict(CARD, finding="See https://example.com/a?key=abc")]),
                       transcript(papers=[dict(PAPER, doi="10.1234/example2")]),
                       transcript(papers=[dict(PAPER, title="Wrong paper"), dict(PAPER, doi="10.7777/wrong")]),
                       transcript(papers=[dict(PAPER, doi=None, abstract="mentions 10.1234/example")])]:
            with self.subTest(events=events):
                r, _ = invoke(events)
                self.assertIsNotNone(r.error)
                self.assertIsNone(r.data)
                self.assertEqual(r.verified_cards, [])

    def test_structured_content(self):
        events = transcript("Structured result attached.")
        events[1]["tool_use_result"] = {"structuredContent": {"papers": [PAPER]}}
        r, _ = invoke(events)
        self.assertIsNone(r.error)
        self.assertEqual(r.verified_cards[0]["source_id"], "doi:10.1234/example")
        events[1]["tool_use_result"]["isError"] = True
        self.assertIsNone(invoke(events)[0].data)

    def test_cli_no_auth_details_or_raw_tool_logs(self):
        with patch("agent.llm.subprocess.run", return_value=subprocess.CompletedProcess(
                [], 1, "do-not-log", "do-not-log")):
            result = ClaudeCLI().run("test", "haiku", use_literature_tools=True)
            self.assertIsNotNone(result.error)
            self.assertNotIn("do-not-log", repr(result))

    def test_proposal_dynamic_keys_and_mcp_disabled(self):
        output = {"type": "result", "subtype": "success",
                  "result": json.dumps({"changes": {"aug.gamma": .2}, "evidence_ids": []})}
        with patch("agent.llm.subprocess.run", return_value=subprocess.CompletedProcess(
                [], 0, json.dumps(output), "")) as run:
            r = ClaudeCLI().run("test", "haiku", schema=PROPOSE_SCHEMA)
            self.assertEqual(r.data["changes"], {"aug.gamma": .2})
            cmd = run.call_args.args[0]
            self.assertIn("--strict-mcp-config", cmd)
            self.assertIn('{"mcpServers":{}}', cmd)
            self.assertNotIn("--allowedTools", cmd)

    def test_other_ids_and_markdown(self):
        for result, identifier, expected in [
            ("**SEM ferrite segmentation** [article](https://doi.org/10.1234/example)", "10.1234/example",
             "doi:10.1234/example"),
            ([dict(PAPER, arxiv_id="2301.12345")], "https://arxiv.org/abs/2301.12345", "arxiv:2301.12345"),
            ([dict(PAPER, arxiv_id="2301.12345v2")], "2301.12345", "arxiv:2301.12345"),
            ([dict(PAPER, id="2301.12345")], "2301.12345v1", "arxiv:2301.12345"),
            ([dict(PAPER, id="W_123abc")], "https://hub.valency.io/works/W_123abc", "valency:W_123abc"),
            ([dict(PAPER, url="https://journals.example/paper")], "https://journals.example/paper",
             "https://journals.example/paper"),
        ]:
            with self.subTest(identifier=identifier):
                r, _ = invoke(transcript(result, [dict(CARD, doi_or_url=identifier)]))
                self.assertIsNone(r.error)
                self.assertEqual(r.verified_cards[0]["source_id"], expected)

    def test_upstream_comment_search_records_its_own_link(self):
        tool = TOOL.replace("semantic_search_papers", "search_by_comments")
        url = "https://zenodo.org/records/12345"
        r, _ = invoke(transcript([dict(PAPER, comments="Associated dataset " + url)], tool=tool))
        self.assertEqual(r.tools_used, [tool])
        self.assertEqual(r.verified_cards[0]["verified_urls"], [url])

    def test_proposal_and_mock_separation(self):
        self.assertTrue(citation_errors([], [CARD], True))
        self.assertTrue(citation_errors(["E1", "E2"], [CARD], True))
        self.assertTrue(citation_errors(["E1"], [CARD], False))
        self.assertFalse(citation_errors(["E1"], [CARD], True))
        self.assertFalse(citation_errors([], [], False))
        runner = MockLLM()
        result = runner.run("test", "fake", schema=LIT_SCHEMA, use_literature_tools=True)
        self.assertTrue(all(c["mock"] for c in result.verified_cards))
        self.assertTrue(result.retrievals[0]["mock"])
        for _ in range(3):
            p = runner.run("test", "fake", schema=PROPOSE_SCHEMA)
            self.assertFalse(citation_errors(p.data["evidence_ids"], result.verified_cards, True))
        p = runner.run("no literature access", "fake", schema=PROPOSE_SCHEMA)
        self.assertFalse(citation_errors(p.data["evidence_ids"], [], False))

    def test_reject_other_tools_and_no_budget(self):
        with self.assertRaises(ValueError):
            tool_names(["mcp__plugin_valency_valency__submit_feedback"])
        with patch("agent.llm.subprocess.run") as run:
            self.assertIsNotNone(ClaudeCLI().run("test", "haiku", max_budget_usd=0).error)
            run.assert_not_called()

    def test_check_valency_requires_a_real_match(self):
        fake = MockLLM().run("test", "haiku", use_literature_tools=True)
        bad, _ = invoke(transcript()[-1:])
        good, _ = invoke(transcript())
        with patch("sys.argv", ["check_valency"]), contextlib.redirect_stdout(io.StringIO()):
            for result in (bad, fake):
                with patch.object(ClaudeCLI, "run", return_value=result), self.assertRaises(SystemExit):
                    check_valency.main()
            with patch.object(ClaudeCLI, "run", return_value=good):
                check_valency.main()


if __name__ == "__main__":
    unittest.main()
