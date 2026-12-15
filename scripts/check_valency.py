"""One paid literature call. Require a completed Valency retrieval and a matching card.

python -m scripts.check_valency --model haiku
"""
import argparse
import json

from agent import prompts
from agent.llm import ClaudeCLI


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--tools", default="mcp__plugin_valency_valency",
                    help="Valency server prefix, or comma-separated fully qualified paper tool names")
    a = ap.parse_args()
    llm = ClaudeCLI(literature_tools=a.tools.split(","), max_budget_usd_per_call=1.0)
    r = llm.run(prompts.literature(["dual-phase steel SEM martensite ferrite segmentation deep learning"], []),
                a.model, system=prompts.SYSTEM, schema=prompts.LIT_SCHEMA, use_literature_tools=True, max_turns=10)
    cards = [c for c in r.verified_cards if not c.get("mock")]
    print(json.dumps({"error": r.error, "cost_usd": r.cost_usd, "turns": r.num_turns,
                      "denied": r.denied_tools, "retrievals": r.retrievals, "matched_cards": cards}, indent=1))
    if r.error or not cards or not r.retrievals:
        raise SystemExit("Valency verification failed. Check Claude Code sign-in, plugin authorization, "
                         "the MCP server prefix and tool names. A paper must have a matching title and "
                         "DOI, arXiv identifier, Valency work ID or URL. Do not start a literature run yet.")


if __name__ == "__main__":
    main()
