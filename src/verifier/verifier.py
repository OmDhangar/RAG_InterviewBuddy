"""Verifier agent: binary verdicts + evidence extraction using the 7b model."""
from __future__ import annotations

import logging
from typing import Any

from src.embeddings.ollama_client import OllamaClient  # type: ignore[import]

logger = logging.getLogger(__name__)

VERIFIER_SYSTEM = """You are a strict code review expert.
Given a question, its hint, and supporting context, evaluate if the hint is:
- "yes": fully correct and supported by the context
- "partial": mostly correct but incomplete or slightly misleading
- "no": incorrect, contradicts context, or is harmful/misleading

Return ONLY valid JSON (no markdown):
{
  "verdict": "yes" | "partial" | "no",
  "confidence": 0.0..1.0,
  "evidence": ["<evidence line 1>", "<evidence line 2>", "<evidence line 3 (optional)>"]
}

Rules:
- evidence must be 1–3 short sentences citing the context
- never include full answers or solutions
- be strict: partial means something non-trivial is missing or wrong
"""

# Verdict to numeric score mapping
VERDICT_MAP: dict[str, float] = {
    "yes": 1.0,
    "partial": 0.5,
    "no": 0.0,
}


async def verify_question(
    question: str,
    hint: str,
    context: str,
) -> dict[str, Any]:
    """
    Run the verifier model on a question+hint pair against retrieved context.

    Returns:
        {
          "verdict": "yes"|"partial"|"no",
          "score": float,       # S_v signal: yes→1.0, partial→0.5, no→0.0
          "confidence": float,  # verifier's own confidence
          "evidence": [str]     # 1–3 evidence lines
        }
    """
    client = OllamaClient()
    prompt = f"""Question: {question}

Hint given to student: {hint}

Supporting context:
```
{context[:3000]}
```

Evaluate the hint. Return JSON only."""

    try:
        result = await client.generate_json(
            prompt, system=VERIFIER_SYSTEM, use_verifier=True
        )
        if not isinstance(result, dict):
            raise ValueError(f"Verifier returned non-dict: {result}")

        verdict = str(result.get("verdict", "partial")).lower()
        if verdict not in VERDICT_MAP:
            logger.warning("Unknown verdict '%s' — defaulting to partial", verdict)
            verdict = "partial"

        return {
            "verdict": verdict,
            "score": VERDICT_MAP[verdict],
            "confidence": float(result.get("confidence", 0.5)),
            "evidence": result.get("evidence", []),
        }

    except Exception as e:
        logger.error("Verifier failed: %s", e)
        return {
            "verdict": "partial",
            "score": 0.5,
            "confidence": 0.3,
            "evidence": [f"Verification error: {str(e)[:100]}"],
        }


async def verify_batch(
    questions: list[dict[str, Any]],
    context: str,
) -> list[dict[str, Any]]:
    """
    Verify a list of questions sequentially.

    Each question dict must have: question, hint.
    Returns list of verification results in same order.
    """
    results: list[dict[str, Any]] = []
    for q in questions:
        result = await verify_question(
            question=q.get("question", ""),
            hint=q.get("hint", ""),
            context=context,
        )
        results.append(result)
    return results  