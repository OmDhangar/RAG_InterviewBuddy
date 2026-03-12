"""Scan project directories and ingest files into ChromaDB."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

from src import config  # type: ignore[import]

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: set[str] = {
    ".py", ".js", ".ts", ".go", ".java", ".rs", ".cpp", ".c",
    ".jsx", ".tsx", ".cs", ".rb", ".php",
}


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def iter_code_files(root: str | Path) -> Iterator[Path]:
    """Yield all supported code files under `root`, skipping common noisy dirs."""
    root = Path(root)
    skip_dirs = {
        "node_modules", ".git", "__pycache__", ".venv", "venv",
        "dist", "build", ".next", ".cache", "coverage",
    }
    for p in root.rglob("*"):
        if any(part in skip_dirs for part in p.parts):
            continue
        if p.is_file() and p.suffix in SUPPORTED_EXTENSIONS:
            yield p


def read_code_file(path: Path) -> str:
    """Read a code file, returning its text (best-effort UTF-8 with fallback)."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------

def extract_pdf_text(pdf_path: str | Path) -> str:
    """Extract all text from a PDF using pdfminer.six."""
    try:
        from pdfminer.high_level import extract_text  # type: ignore[import]
        return extract_text(str(pdf_path))
    except ImportError:
        logger.error("pdfminer.six not installed — cannot parse PDF")
        return ""
    except Exception as e:
        logger.error("PDF extraction failed for %s: %s", pdf_path, e)
        return ""


def split_pdf_problems(raw_text: str) -> list[dict[str, str]]:
    """
    Heuristic: split extracted PDF text into individual problems.

    Looks for common boundary markers:
      - Lines starting with "Problem N" / "Q. N" / numbered headings
      - Lines that look like LeetCode problem titles (ALL CAPS or Title Case + number)
    """
    import re

    problems: list[dict[str, str]] = []
    # Boundary pattern: "Problem 1", "1.", "Q1.", "## 1.", etc.
    boundary = re.compile(
        r"^\s*(?:Problem\s+\d+|Q\.?\s*\d+|\d+\.\s+[A-Z]|#{1,3}\s+\d+\.)", re.MULTILINE
    )

    splits = boundary.split(raw_text)
    titles = boundary.findall(raw_text)

    for i, body in enumerate(splits[1:], 0):
        title = titles[i].strip() if i < len(titles) else f"Problem {i + 1}"
        problems.append({"title": title, "body": body.strip()})

    if not problems:
        # Fallback: split by double newline blocks > 80 chars
        blocks = [b.strip() for b in raw_text.split("\n\n") if len(b.strip()) > 80]
        problems = [{"title": f"Problem {i + 1}", "body": b} for i, b in enumerate(blocks)]

    return problems


# ---------------------------------------------------------------------------
# Markdown DSA extraction
# ---------------------------------------------------------------------------

def extract_md_problems(md_path: str | Path) -> list[dict[str, str]]:
    """Extract DSA problems from a markdown file grouped by ## headings."""
    import re

    text = Path(md_path).read_text(encoding="utf-8")
    sections = re.split(r"\n(?=#{1,3}\s)", text)
    problems: list[dict[str, str]] = []
    for sec in sections:
        lines = sec.strip().splitlines()
        if not lines:
            continue
        heading = lines[0].lstrip("#").strip()
        body = "\n".join(lines[1:]).strip()
        if body:
            problems.append({"title": heading, "body": body})
    return problems


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

async def scan_and_ingest(mode: str, override_path: str | None = None) -> int:
    """
    Scan directories, chunk, embed, and store in ChromaDB.
    Returns the total number of chunks ingested.
    """
    from src.ingest.chunker import make_chunks, ChunkOptions  # type: ignore[import]
    from src.embeddings.ollama_client import OllamaClient  # type: ignore[import]
    from src.db.chroma_client import ChromaClient  # type: ignore[import]

    cfg = config.load_config()
    ollama = OllamaClient()
    collection_name = (
        cfg["chroma"]["collection_project"]
        if mode == "project_explain"
        else cfg["chroma"]["collection_dsa"]
    )
    chroma = ChromaClient(collection_name=collection_name)

    chunk_opts = ChunkOptions(
        min_tokens=cfg["ingest"]["chunk_min_tokens"],
        max_tokens=cfg["ingest"]["chunk_max_tokens"],
        overlap_tokens=cfg["ingest"]["chunk_overlap_tokens"],
    )

    total_chunks = 0

    if mode == "project_explain":
        dirs: list[str] = (
            [override_path] if override_path else cfg["ingest"]["project_dirs"]
        )
        for d in dirs:
            for fp in iter_code_files(d):
                text = read_code_file(fp)
                chunks = make_chunks(text, chunk_opts, lang=fp.suffix.lstrip("."))
                if not chunks:
                    continue
                # Batch embed
                texts = [c["text"] for c in chunks]
                vectors = await ollama.embed_batch(texts)
                docs = []
                for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
                    docs.append(
                        {
                            "id": f"{fp}::chunk_{i}",
                            "text": chunk["text"],
                            "embedding": vec,
                            "metadata": {
                                "file": str(fp),
                                "idx": i,
                                "lang": fp.suffix.lstrip("."),
                                "mode": mode,
                                "lastReviewed": "",
                                "weakScore": 0.0,
                                "correctAttempts": 0,
                            },
                        }
                    )
                chroma.upsert_batch(docs)
                total_chunks += len(docs)
                logger.info("Ingested %d chunks from %s", len(docs), fp)

    elif mode == "dsa_practice":
        # Combine directories and individual files
        dirs = [override_path] if override_path else cfg["ingest"].get("dsa_dirs", [])
        files = cfg["ingest"].get("dsa_files", [])
        
        # Build list of file paths to process
        paths_to_process: list[Path] = []
        if override_path:
            paths_to_process.extend(Path(override_path).rglob("*"))
        else:
            for d in dirs:
                paths_to_process.extend(Path(d).rglob("*"))
            for f in files:
                paths_to_process.append(Path(f))

        for fp in paths_to_process:
            if not fp.is_file():
                continue
                
            problems: list[dict[str, str]] = []
            if fp.suffix == ".pdf":
                raw = extract_pdf_text(fp)
                problems = split_pdf_problems(raw)
            elif fp.suffix == ".md":
                problems = extract_md_problems(fp)
            elif fp.suffix == ".json":
                try:
                    import json
                    data = json.loads(fp.read_text(encoding="utf-8"))
                    # Support both single object and list of objects
                    if isinstance(data, list):
                        problems = data
                    elif isinstance(data, dict):
                        problems = [data]
                except Exception as e:
                    logger.error("Failed to parse JSON DSA file %s: %s", fp, e)
                    continue
            else:
                continue

            if not problems:
                continue

            texts = [f"{p.get('title', 'Unknown')}\n\n{p.get('body', '')}" for p in problems]
            vectors = await ollama.embed_batch(texts)
            docs = []
            for i, (prob, text, vec) in enumerate(zip(problems, texts, vectors)):
                docs.append(
                    {
                        "id": f"{fp}::problem_{i}",
                        "text": text,
                        "embedding": vec,
                        "metadata": {
                            "file": str(fp),
                            "idx": i,
                            "title": prob.get("title", f"Problem {i}"),
                            "mode": mode,
                            "lastReviewed": "",
                            "weakScore": 0.0,
                            "correctAttempts": 0,
                            "pattern": "",  # TODO: auto-detect pattern
                            "difficulty": "",  # TODO: detect Easy/Medium/Hard
                        },
                    }
                )
            chroma.upsert_batch(docs)
            total_chunks += len(docs)
            logger.info("Ingested %d DSA problems from %s", len(docs), fp)

    # Export backup after ingest
    chroma.export_backup()
    logger.info("Ingest complete. Total chunks: %d", total_chunks)
    return total_chunks