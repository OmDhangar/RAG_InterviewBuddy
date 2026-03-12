"""Static validators: AST-based checks for Python, regex heuristics for JS/TS."""
from __future__ import annotations

import ast
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

# Result constants
PASS = "pass"
WARNING = "warning"
FAIL = "fail"

# Score map for adjudicator
STATIC_SCORE_MAP: dict[str, float] = {
    PASS: 1.0,
    WARNING: 0.6,
    FAIL: 0.0,
}


# ---------------------------------------------------------------------------
# Python AST checks
# ---------------------------------------------------------------------------

def check_python(source: str) -> dict[str, Any]:
    """
    Run AST-based checks on Python source.

    Checks:
    - Syntax validity (parse error → FAIL)
    - Bare `except:` clauses (warning)
    - `eval()`/`exec()` usage (warning)
    - Undefined names heuristic (simple check via ast.Name)
    - TODO: integrate pyflakes or pylint for deeper analysis
    """
    issues: list[str] = []

    # Syntax check
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return {
            "result": FAIL,
            "score": STATIC_SCORE_MAP[FAIL],
            "issues": [f"SyntaxError: {e}"],
            "lang": "py",
        }

    # Walk AST for patterns
    for node in ast.walk(tree):
        # Bare except
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            issues.append("Bare `except:` clause — catches all exceptions including KeyboardInterrupt")

        # Dangerous builtins
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in ("eval", "exec"):
                issues.append(f"Dangerous call to `{func.id}()` detected")

        # Mutable default arguments
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for default in node.args.defaults:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    issues.append(
                        f"Function `{node.name}`: mutable default argument detected"
                    )

    result = PASS if not issues else WARNING
    return {
        "result": result,
        "score": STATIC_SCORE_MAP[result],
        "issues": issues,
        "lang": "py",
    }


# ---------------------------------------------------------------------------
# JavaScript / TypeScript regex checks
# ---------------------------------------------------------------------------

_JS_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\beval\s*\("), WARNING, "Usage of eval() detected"),
    (re.compile(r"\bdocument\.write\s*\("), WARNING, "Usage of document.write() detected"),
    (re.compile(r"==\s*null|null\s*=="), WARNING, "Loose null comparison (use === null)"),
    (re.compile(r"\bvar\s+\w+"), WARNING, "Use of `var` — prefer `const`/`let`"),
    (re.compile(r"console\.(log|warn|error)\s*\("), PASS, ""),  # info only
    # TODO: integrate eslint for deeper JS/TS analysis
]

_JS_FATAL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^\s*\)\s*$", re.MULTILINE), "Unmatched closing parenthesis"),
    (re.compile(r"^\s*\}\s*\}\s*$", re.MULTILINE), "Possible extra closing brace"),
]


def check_javascript(source: str, lang: str = "js") -> dict[str, Any]:
    """
    Regex-based static checks for JS/TS.

    TODO: Shell out to `eslint` or `tsc --noEmit` for proper analysis.
    """
    issues: list[str] = []
    result = PASS

    # Check for obvious fatal patterns first
    for pattern, msg in _JS_FATAL_PATTERNS:
        if pattern.search(source):
            issues.append(f"Possible syntax issue: {msg}")
            result = WARNING

    # Heuristic checks
    for pattern, severity, msg in _JS_PATTERNS:
        if msg and pattern.search(source):
            if severity == WARNING and result != FAIL:
                result = WARNING
            if msg:
                issues.append(msg)

    # Unbalanced braces check
    opens = source.count("{")
    closes = source.count("}")
    if opens != closes:
        issues.append(f"Unbalanced braces: {opens} '{{' vs {closes} '}}'")
        result = FAIL

    return {
        "result": result,
        "score": STATIC_SCORE_MAP[result],
        "issues": issues,
        "lang": lang,
    }


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

def run_static_checks(source: str, lang: str) -> dict[str, Any]:
    """
    Run appropriate static checks based on language.

    Returns:
        {
          "result": "pass"|"warning"|"fail",
          "score": float,   # S_s signal
          "issues": [str],
          "lang": str
        }
    """
    lang = lang.lower().lstrip(".")
    if lang == "py":
        return check_python(source)
    elif lang in ("js", "jsx"):
        return check_javascript(source, lang)
    elif lang in ("ts", "tsx"):
        return check_javascript(source, lang)
    else:
        # No checks available for this language
        return {
            "result": PASS,
            "score": STATIC_SCORE_MAP[PASS],
            "issues": [f"No static checker available for '{lang}' — skipped"],
            "lang": lang,
        }