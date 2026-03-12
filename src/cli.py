"""CLI entrypoint for the local RAG agent."""
from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

# ── Force UTF-8 output on Windows (avoids UnicodeEncodeError in CP1252 terminals) ──
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

import click
from rich.console import Console
from rich.panel import Panel

console = Console()
logger = logging.getLogger(__name__)

# Ensure src/ is importable when run directly
sys.path.insert(0, str(Path(__file__).parent.parent))


@click.group()
@click.option("--config", default="config.local.json", help="Path to config file")
def cli(config: str) -> None:
    """Local Multi-Agent RAG System CLI."""
    import os
    os.environ["RAG_CONFIG"] = config


@cli.command()
@click.option(
    "--mode",
    type=click.Choice(["project_explain", "dsa_practice", "both"]),
    default="both",
    help="Mode to set up",
)
def setup(mode: str) -> None:
    """Run one-time indexing / setup for the given mode."""
    from scripts.rag_setup import run_setup  # type: ignore[import]

    console.print(Panel(f"[bold cyan]Setting up RAG index for mode: {mode}[/]"))
    asyncio.run(run_setup(mode))
    console.print("[green]✓ Setup complete[/]")


@cli.command()
@click.option(
    "--mode",
    type=click.Choice(["project_explain", "dsa_practice"]),
    required=True,
    help="Mode to run",
)
@click.option("--limit", default=10, help="Max questions to generate")
def daily(mode: str, limit: int) -> None:
    """Generate daily plan and questions."""
    from scripts.daily_run import run_daily  # type: ignore[import]

    console.print(Panel(f"[bold cyan]Running daily for mode: {mode}[/]"))
    result = asyncio.run(run_daily(mode, limit))
    _print_result(result)


@cli.command()
@click.option(
    "--mode",
    type=click.Choice(["project_explain", "dsa_practice"]),
    required=True,
    help="Mode to ingest",
)
@click.option("--path", default=None, help="Optional specific path to ingest")
def ingest(mode: str, path: str | None) -> None:
    """Ingest files into the RAG index."""
    from src.ingest.scan import scan_and_ingest  # type: ignore[import]

    console.print(Panel(f"[bold cyan]Ingesting for mode: {mode}[/]"))
    asyncio.run(scan_and_ingest(mode=mode, override_path=path))
    console.print("[green]✓ Ingest complete[/]")


@cli.command()
def configure() -> None:
    """Open the interactive GUI wizard to browse and set project/DSA paths."""
    import subprocess

    script = Path(__file__).parent.parent / "scripts" / "configure.py"
    console.print(Panel("[bold cyan]Opening path configuration wizard…[/]"))
    subprocess.run([sys.executable, str(script)], check=False)


@cli.command()
@click.option("--host", default=None, help="Override API host")
@click.option("--port", default=None, type=int, help="Override API port")
def serve(host: str | None, port: int | None) -> None:
    """Start the FastAPI server."""
    import uvicorn
    from src import config  # type: ignore[import]

    cfg = config.load_config()
    api_cfg = cfg.get("api", {})
    h = host or api_cfg.get("host", "0.0.0.0")
    p = port or api_cfg.get("port", 8000)

    console.print(Panel(f"[bold cyan]Starting API server at http://{h}:{p}[/]"))
    uvicorn.run("src.api:app", host=h, port=p, reload=False)


def _print_result(result: dict) -> None:  # type: ignore[type-arg]
    """Pretty-print a daily run result."""
    if not result:
        console.print("[yellow]No result returned[/]")
        return
    console.print(Panel(f"[bold green]{result.get('planSummary', 'Plan')}[/]"))
    for step in result.get("planSteps", []):
        console.print(f"  • {step}")
    console.print()
    for i, q in enumerate(result.get("questions", []), 1):
        console.print(
            f"[bold]{i}. [{q.get('type', '?')}][/] {q.get('question', '')}"
        )
        console.print(f"   [dim]Hint: {q.get('hint', '')}[/]")
        console.print(
            f"   [dim]Confidence: {q.get('confidence', 0):.2f} → {q.get('decision', '')}[/]\n"
        )


if __name__ == "__main__":
    cli()