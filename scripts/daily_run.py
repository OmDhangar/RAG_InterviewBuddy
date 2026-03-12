"""Daily runner script: generate plan + questions and print results."""
from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

logger = logging.getLogger(__name__)


async def run_daily(mode: str = "project_explain", limit: int = 10) -> dict[str, Any]:
    """Run the daily pipeline and return the result dict."""
    if mode == "project_explain":
        from src.modes.project_explain import run_project_explain  # type: ignore[import]
        return await run_project_explain(limit=limit)
    elif mode == "dsa_practice":
        from src.modes.dsa_practice import run_dsa_practice  # type: ignore[import]
        return await run_dsa_practice(limit=limit)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def print_result(result: dict[str, Any]) -> None:
    """Print the daily result in a human-readable format."""
    print("\n" + "=" * 60)
    print(f"📋  PLAN: {result.get('planSummary', '(no summary)')}")
    print("=" * 60)

    for step in result.get("planSteps", []):
        print(f"  → {step}")

    if result.get("patternStats"):
        print(f"\n📊 Pattern Stats: {result['patternStats']}")

    print(f"\n🎯 Questions ({len(result.get('questions', []))} total):\n")
    for i, q in enumerate(result.get("questions", []), 1):
        decision_emoji = {
            "auto_publish": "✅",
            "publish_with_review_flag": "🔶",
            "queue_for_manual_review": "🔴",
        }.get(q.get("decision", ""), "❓")

        print(f"{i:2}. [{q.get('type', '?')}] {q.get('question', '')}")
        print(f"    💡 Hint: {q.get('hint', '')}")
        conf = q.get("confidence", 0)
        decision = q.get("decision", "")
        print(f"    {decision_emoji} Confidence: {conf:.2f} | Decision: {decision}\n")


if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Daily RAG runner")
    parser.add_argument(
        "--mode",
        choices=["project_explain", "dsa_practice"],
        default="project_explain",
        help="Mode to run",
    )
    parser.add_argument("--limit", type=int, default=10, help="Max questions")
    parser.add_argument(
        "--config", default="config.local.json", help="Config file path"
    )
    parser.add_argument(
        "--json", action="store_true", help="Print output as raw JSON"
    )
    args = parser.parse_args()
    os.environ["RAG_CONFIG"] = args.config

    logging.basicConfig(level=logging.WARNING)  # Suppress debug noise in CLI

    result = asyncio.run(run_daily(args.mode, args.limit))

    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print_result(result)