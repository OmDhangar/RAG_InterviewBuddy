"""One-time setup script: ingest files and build the RAG index."""
from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

logger = logging.getLogger(__name__)


async def run_setup(mode: str = "both") -> None:
    """Run the ingest pipeline for the given mode(s)."""
    from src.ingest.scan import scan_and_ingest  # type: ignore[import]

    if mode in ("project_explain", "both"):
        logger.info("Ingesting project code for project_explain mode...")
        count = await scan_and_ingest(mode="project_explain")
        print(f"✓ project_explain: {count} chunks indexed")

    if mode in ("dsa_practice", "both"):
        logger.info("Ingesting DSA problems for dsa_practice mode...")
        count = await scan_and_ingest(mode="dsa_practice")
        print(f"✓ dsa_practice: {count} problems indexed")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG setup script")
    parser.add_argument(
        "--mode",
        choices=["project_explain", "dsa_practice", "both"],
        default="both",
        help="Which mode to set up",
    )
    parser.add_argument(
        "--config",
        default="config.local.json",
        help="Path to config file",
    )
    args = parser.parse_args()

    import os
    os.environ["RAG_CONFIG"] = args.config

    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_setup(args.mode))