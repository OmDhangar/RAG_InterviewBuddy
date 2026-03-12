"""Primary generator: produces plan + questions from retrieved context."""
from __future__ import annotations

import logging
from typing import Any

from src.embeddings.ollama_client import OllamaClient  # type: ignore[import]

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a senior software engineer and coding interviewer.
Your task is to analyze the provided code snippet and produce:
1. A concise daily revision plan (5–10 minutes).
2. 8–12 interview-style questions about the code.

Rules:
- NEVER provide full answers. Only give brief hints (1–2 sentences max).
- Questions must be diverse in type.
- Return ONLY valid JSON. No markdown, no explanation outside the JSON.

Question types allowed: mcq, short_answer, why_line, debug_snippet, missing_piece

Output schema:
{
  "planSummary": "<1–2 sentence summary>",
  "planSteps": ["<step 1>", "<step 2>", ...],
  "questions": [
    {
      "id": "<uuid or seq>",
      "type": "<mcq|short_answer|why_line|debug_snippet|missing_piece>",
      "question": "<question text>",
      "hint": "<brief hint, NO full answer>",
      "options": ["<A>", "<B>", "<C>", "<D>"],  // only for mcq
      "lineRef": "<optional: line number or function name this question refers to>",
      "tags": ["<tag1>", "<tag2>"]
    }
  ]
}
"""

DSA_SYSTEM_PROMPT = """You are an expert competitive programmer and DSA coach.
Given a set of DSA problems, produce:
1. A daily practice plan targeting pattern coverage.
2. 8–12 practice questions derived from the problems.

Rules:
- NEVER provide full solutions. Only give algorithm hints (1–2 sentences max).
- Include varied difficulty: at least 2 easy, 3 medium, rest hard.
- Prioritize patterns that haven't been recently practiced (indicated by lastReviewed).
- Return ONLY valid JSON.

Output schema:
{
  "planSummary": "<brief summary of today's focus patterns>",
  "planSteps": ["<step 1>", "<step 2>", ...],
  "patternStats": {"<pattern>": <count>, ...},
  "questions": [
    {
      "id": "<seq>",
      "type": "short_answer",
      "question": "<problem statement or derived question>",
      "hint": "<algorithm hint, NO full solution>",
      "difficulty": "<Easy|Medium|Hard>",
      "pattern": "<e.g. sliding_window|dp|graph|two_pointers>",
      "source": "<problem title or origin>",
      "tags": ["<tag1>"]
    }
  ]
}
"""


async def generate_plan_and_questions(
    context_snippet: str,
    mode: str = "project_explain",
    extra_context: str = "",
    questions_min: int = 8,
    questions_max: int = 12,
) -> dict[str, Any]:
    """
    Generate a daily revision plan and interview questions from a code/problem context.

    Args:
        context_snippet: retrieved code or DSA problem text
        mode: project_explain | dsa_practice
        extra_context: optional additional metadata (file paths, patterns seen, etc.)
        questions_min: minimum number of questions
        questions_max: maximum number of questions

    Returns:
        dict with planSummary, planSteps, questions[]
    """
    client = OllamaClient()
    system = SYSTEM_PROMPT if mode == "project_explain" else DSA_SYSTEM_PROMPT

    prompt = f"""Context:
```
{context_snippet[:6000]}
```

{f"Additional context: {extra_context}" if extra_context else ""}

Generate exactly {questions_min}–{questions_max} questions following the schema above.
Respond with ONLY the JSON object."""

    try:
        result = await client.generate_json(prompt, system=system)
        if not isinstance(result, dict):
            raise ValueError("Generator returned a list instead of object")

        # Enforce question count bounds
        questions = result.get("questions", [])
        if len(questions) < questions_min:
            logger.warning(
                "Generator returned only %d questions (min %d)", len(questions), questions_min
            )
        result["questions"] = questions[:questions_max]

        # Add seq IDs if missing
        for i, q in enumerate(result["questions"]):
            if not q.get("id"):
                q["id"] = f"q_{i + 1:03d}"

        return result

    except Exception as e:
        logger.error("Generator failed: %s", e)
        # Return a minimal valid structure so the pipeline doesn't crash
        return {
            "planSummary": "Generation failed — please retry.",
            "planSteps": [],
            "questions": [],
            "error": str(e),
        }