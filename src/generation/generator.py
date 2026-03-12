"""Primary generator: produces plan + questions from retrieved context."""
from __future__ import annotations

import logging
from typing import Any

from src import config  # type: ignore[import]
from src.embeddings.ollama_client import OllamaClient  # type: ignore[import]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Project Explain system prompt (enhanced — deep code explanation first)
# ---------------------------------------------------------------------------
_PE_PROMPT_DEEP_BULLETS = "4–6"
_PE_PROMPT_SHALLOW_BULLETS = "2–3"

_PROJECT_EXPLAIN_SYSTEM_PROMPT_TEMPLATE = """\
You are an expert code reviewer preparing a developer for interviews.
Given the context (retrieved code chunks from a project), produce a single JSON object.

STEP 1 — DEEP EXPLANATION of the project's overall flow and architecture:
- "overview": 2–3 sentences on high-level purpose, entry points, and tech stack.
- "flowDiagram": Bullet-point trace of key data/control flow \
(e.g., "User input → validate() → process() → output via API"). {BULLET_COUNT} bullets.
- "keyComponents": {BULLET_COUNT} bullets on critical functions/classes, their inputs/outputs, \
and design rationale (e.g., "ChromaClient: Upserts embeddings; rationale: Enables semantic search").
- "potentialGaps": 2–3 bullets on edge cases, scalability issues, or improvements \
(e.g., "No caching for frequent queries — could add Redis").

STEP 2 — DAILY REVISION PLAN based on the explanation:
- "planSummary": 2 sentences tying the plan to the flow \
(e.g., "Today, master the ingestion flow for robust understanding.").
- "planSteps": 4–6 actionable steps referencing the explanation \
(e.g., "Step 1: Sketch the flowDiagram on paper and trace a sample execution").

STEP 3 — 3–5 INTERVIEW QUESTIONS derived from the explanation.
Each question MUST:
- Reference a specific explanation section via "referencesExplanationSection": \
"overview" | "flowDiagram" | "keyComponents" | "potentialGaps".
- Use one of: mcq, short_answer, why_line, debug_snippet, missing_piece.
- Provide a hint only — NO full answers. Probe deep \
(e.g., "How would you refactor this component for concurrency?").
- Include "options" array only for mcq type.

Rules:
- Return ONLY valid JSON. No markdown, no text outside JSON.
- Keep total explanation under 300 words for performance.

Output schema (no extra keys, no markdown):
{{
  "codeExplanation": {{
    "overview": "<string>",
    "flowDiagram": ["<bullet>", "..."],
    "keyComponents": ["<bullet>", "..."],
    "potentialGaps": ["<bullet>", "..."]
  }},
  "planSummary": "<1–2 sentences>",
  "planSteps": ["<step 1>", "..."],
  "questions": [
    {{
      "id": "<seq>",
      "type": "<mcq|short_answer|why_line|debug_snippet|missing_piece>",
      "question": "<question text>",
      "hint": "<brief hint — NO full answer>",
      "referencesExplanationSection": "<overview|flowDiagram|keyComponents|potentialGaps>",
      "options": ["<A>", "<B>", "<C>", "<D>"],
      "lineRef": "<optional>",
      "tags": ["<tag1>"]
    }}
  ]
}}
"""


def _build_project_explain_prompt(depth: str) -> str:
    """Build the project_explain system prompt, adjusting bullet verbosity by depth."""
    bullets = _PE_PROMPT_SHALLOW_BULLETS if depth == "shallow" else _PE_PROMPT_DEEP_BULLETS
    return _PROJECT_EXPLAIN_SYSTEM_PROMPT_TEMPLATE.replace("{BULLET_COUNT}", bullets)


# Legacy alias — kept for any direct imports (DSA mode untouched)
SYSTEM_PROMPT = _build_project_explain_prompt("deep")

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
        questions_min: minimum number of questions (default overridden to 3 for project_explain)
        questions_max: maximum number of questions (default overridden to 5 for project_explain)

    Returns:
        dict with codeExplanation (project_explain only), planSummary, planSteps, questions[]
    """
    client = OllamaClient()

    if mode == "project_explain":
        # Read explanation depth from config; default to 'deep' if key is absent
        explanation_depth: str = config.get("generation.explanationDepth", "deep")  # type: ignore[assignment]
        if explanation_depth not in ("deep", "shallow"):
            logger.warning(
                "Unknown explanationDepth '%s' — defaulting to 'deep'", explanation_depth
            )
            explanation_depth = "deep"
        system = _build_project_explain_prompt(explanation_depth)
        # Override question bounds for project_explain: 3–5 focused questions
        if questions_min == 8 and questions_max == 12:  # caller used defaults
            questions_min, questions_max = 3, 5
    else:
        system = DSA_SYSTEM_PROMPT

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
            # Ensure referencesExplanationSection exists (project_explain mode only)
            if mode == "project_explain" and not q.get("referencesExplanationSection"):
                q["referencesExplanationSection"] = "general"

        return result

    except Exception as e:
        logger.error("Generator failed: %s", e)
        # Return a minimal valid structure so the pipeline doesn't crash
        return {
            "codeExplanation": {"error": "Generation failed — using basic plan"},
            "planSummary": "Generation failed — please retry.",
            "planSteps": [],
            "questions": [],
            "error": str(e),
        }