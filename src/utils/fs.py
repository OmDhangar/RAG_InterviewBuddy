"""Filesystem utilities: safe read/write, atomic write, ensure_dir."""
from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if it doesn't exist. Returns the Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_read_text(path: str | Path, default: str = "") -> str:
    """Read a text file safely, returning `default` on any error."""
    try:
        return Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return default
    except Exception as e:
        logger.error("safe_read_text failed for %s: %s", path, e)
        return default


def safe_read_json(path: str | Path, default: Any = None) -> Any:
    """Read and parse a JSON file safely, returning `default` on error."""
    text = safe_read_text(path)
    if not text:
        return default
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        logger.error("safe_read_json parse error for %s: %s", path, e)
        return default


def atomic_write(path: str | Path, content: str) -> None:
    """
    Write `content` to `path` atomically using a temp file + rename.
    This prevents partial writes from corrupting existing files.
    """
    path = Path(path)
    ensure_dir(path.parent)

    dir_ = path.parent
    fd, tmp_path = tempfile.mkstemp(dir=dir_, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def atomic_write_json(path: str | Path, data: Any, indent: int = 2) -> None:
    """Serialize `data` to JSON and atomically write to `path`."""
    atomic_write(path, json.dumps(data, indent=indent, ensure_ascii=False))


def list_files(directory: str | Path, pattern: str = "*.json") -> list[Path]:
    """Return sorted list of files matching glob pattern in directory."""
    return sorted(Path(directory).glob(pattern))