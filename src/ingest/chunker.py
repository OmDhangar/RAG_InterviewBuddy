"""Language-aware chunker that splits code by function/class boundaries."""
from __future__ import annotations

import ast
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Conservative token count: ceil(chars / 4)."""
    return math.ceil(len(text) / 4)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class ChunkOptions:
    min_tokens: int = 800
    max_tokens: int = 1200
    overlap_tokens: int = 100


# ---------------------------------------------------------------------------
# Language-aware boundary detection
# ---------------------------------------------------------------------------

# Regex patterns for top-level function/class declarations per language
_LANG_BOUNDARIES: dict[str, re.Pattern[str]] = {
    "py": re.compile(r"^(?:async\s+)?def\s+\w+|^class\s+\w+", re.MULTILINE),
    "js": re.compile(
        r"^(?:export\s+)?(?:async\s+)?function\s+\w+|^class\s+\w+|"
        r"^(?:const|let|var)\s+\w+\s*=\s*(?:async\s+)?\(",
        re.MULTILINE,
    ),
    "ts": re.compile(
        r"^(?:export\s+)?(?:async\s+)?function\s+\w+|^(?:export\s+)?class\s+\w+|"
        r"^(?:export\s+)?(?:const|let|var)\s+\w+\s*=\s*(?:async\s+)?\(",
        re.MULTILINE,
    ),
    "go": re.compile(r"^func\s+(?:\(\w+\s+\*?\w+\)\s+)?\w+", re.MULTILINE),
    "java": re.compile(
        r"^\s*(?:public|private|protected|static|\s)+(?:[\w<>\[\]]+\s+)+\w+\s*\(",
        re.MULTILINE,
    ),
    "rs": re.compile(r"^(?:pub\s+)?(?:async\s+)?fn\s+\w+|^(?:pub\s+)?(?:struct|impl|enum)\s+\w+", re.MULTILINE),
    "cpp": re.compile(r"^(?:[\w:*&<>]+\s+)+\w+\s*\(", re.MULTILINE),
    "c": re.compile(r"^(?:[\w*]+\s+)+\w+\s*\(", re.MULTILINE),
}

# Fallback: split by double newline
_FALLBACK_BOUNDARY = re.compile(r"\n{2,}")


def _split_into_units(text: str, lang: str) -> list[str]:
    """Split source into logical units (functions, classes, paragraphs)."""
    pattern = _LANG_BOUNDARIES.get(lang, _FALLBACK_BOUNDARY)

    if lang == "py":
        # Prefer AST-based splitting for Python
        try:
            return _ast_split_python(text)
        except SyntaxError:
            pass  # Fall through to regex

    matches = list(pattern.finditer(text))
    if not matches:
        # No boundary found — return whole file as one unit
        return [text]

    units: list[str] = []
    # Include any leading content before first match
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            units.append(preamble)

    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        unit = text[m.start() : end].strip()
        if unit:
            units.append(unit)

    return units or [text]


def _ast_split_python(source: str) -> list[str]:
    """Use Python's AST to extract top-level functions and classes."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)

    units: list[str] = []
    top_level = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    if not top_level:
        return [source]

    # Include module-level code before first definition
    first_line = top_level[0].lineno - 1
    if first_line > 0:
        preamble = "".join(lines[:first_line]).strip()
        if preamble:
            units.append(preamble)

    for node in top_level:
        start = node.lineno - 1
        end = node.end_lineno  # type: ignore[attr-defined]
        unit = "".join(lines[start:end]).strip()
        if unit:
            units.append(unit)

    return units


# ---------------------------------------------------------------------------
# Core chunker
# ---------------------------------------------------------------------------

def make_chunks(
    text: str,
    opts: ChunkOptions,
    lang: str = "",
    source_id: str = "",
) -> list[dict[str, Any]]:
    """
    Split `text` into chunks respecting token bounds.

    Strategy:
    1. Split into logical units by function/class boundaries.
    2. Accumulate units into chunks within [min_tokens, max_tokens] window.
    3. When a single unit exceeds max_tokens, hard-split on line boundaries.
    4. Add ~overlap_tokens of overlap from previous chunk.

    Returns a list of dicts: {text, start_unit, end_unit, token_count, lang}
    """
    if not text.strip():
        return []

    units = _split_into_units(text, lang)
    chunks: list[dict[str, Any]] = []
    current_units: list[str] = []
    current_tokens = 0
    overlap_tail = ""  # carry-over text for overlap

    def flush(units_buf: list[str], tail: str) -> None:
        body = "\n\n".join(units_buf)
        if tail:
            body = tail + "\n\n" + body
        body = body.strip()
        if body:
            chunks.append(
                {
                    "text": body,
                    "token_count": estimate_tokens(body),
                    "lang": lang,
                    "source_id": source_id,
                }
            )

    for unit in units:
        unit_tokens = estimate_tokens(unit)

        # If a single unit is larger than max_tokens, hard-split it
        if unit_tokens > opts.max_tokens:
            # Flush existing buffer first
            if current_units:
                flush(current_units, overlap_tail)
                overlap_tail = _extract_overlap(current_units, opts.overlap_tokens)
                current_units = []
                current_tokens = 0
            # Hard-split by lines
            for subchunk in _hard_split(unit, opts, lang):
                subchunk["lang"] = lang
                subchunk["source_id"] = source_id
                chunks.append(subchunk)
            overlap_tail = _extract_overlap_text(unit, opts.overlap_tokens)
            continue

        # Would adding this unit exceed max_tokens?
        if current_tokens + unit_tokens > opts.max_tokens and current_units:
            flush(current_units, overlap_tail)
            overlap_tail = _extract_overlap(current_units, opts.overlap_tokens)
            current_units = []
            current_tokens = 0

        current_units.append(unit)
        current_tokens += unit_tokens

    # Flush remainder
    if current_units:
        flush(current_units, overlap_tail)

    return chunks


def _hard_split(text: str, opts: ChunkOptions, lang: str) -> list[dict[str, Any]]:
    """Split a single oversized unit into line-boundary chunks."""
    lines = text.splitlines(keepends=True)
    chunks: list[dict[str, Any]] = []
    buf: list[str] = []
    buf_tokens = 0

    for line in lines:
        lt = estimate_tokens(line)
        if buf_tokens + lt > opts.max_tokens and buf:
            body = "".join(buf).strip()
            chunks.append({"text": body, "token_count": estimate_tokens(body)})
            # overlap: keep last N chars worth ~overlap_tokens
            buf = buf[max(0, len(buf) - 3) :]  # keep last 3 lines as overlap
            buf_tokens = estimate_tokens("".join(buf))
        buf.append(line)
        buf_tokens += lt

    if buf:
        body = "".join(buf).strip()
        if body:
            chunks.append({"text": body, "token_count": estimate_tokens(body)})

    return chunks


def _extract_overlap(units: list[str], overlap_tokens: int) -> str:
    """Return the last ~overlap_tokens chars of the unit buffer as overlap text."""
    if not units:
        return ""
    combined = "\n\n".join(units)
    return _extract_overlap_text(combined, overlap_tokens)


def _extract_overlap_text(text: str, overlap_tokens: int) -> str:
    target_chars = overlap_tokens * 4  # inverse of estimate_tokens
    if len(text) <= target_chars:
        return text
    return text[-target_chars:]