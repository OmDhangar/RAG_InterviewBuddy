"Configurations loader for RAG agent"
from __future__ import annotations
import json
import logging
import os
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)

_CONFIG: dict[str,Any] | None = None
CONFIG_PATH = Path(os.environ.get("RAG_CONFIG","config.local.json"))


def load_config()-> dict[str,Any]:
    global _CONFIG
    if _CONFIG is not None:
        return _CONFIG
    
    if not CONFIG_PATH.exists():
        example = Path("config.local.json.example")
        if example.exists():
            logger.warning("config.local.json not found — loading example config")
            path = example
        else:
          raise FileNotFoundError(
              "config.local.json not found. Copy config.local.json.example and fill in your values."
          )  
    else:
        path = CONFIG_PATH
    with open(path) as f:
        _CONFIG = json.load(f)
    
    logging.basicConfig(level=_CONFIG.get("log_level","INFO"))
    return _CONFIG


def get(key: str, default: Any = None) -> Any:
    cfg = load_config()
    parts = key.split(".")
    cur: Any = cfg
    for p in parts:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(p, default)
    return cur
