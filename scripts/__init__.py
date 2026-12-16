"""Shared project identity for standalone Markdown reports."""

PROJECT_NAME = "Agent: Become HUMAN"
PROJECT_SUBTITLE = "Hypothesis-driven Understanding of Microstructures via Agentic literature Navigation."


def report_heading(subject: str) -> str:
    return f"# {PROJECT_NAME}\n\n*{PROJECT_SUBTITLE}*\n\n## {subject}"
