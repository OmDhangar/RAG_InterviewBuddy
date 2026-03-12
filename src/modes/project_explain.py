"""Project explain mode: orchestrate the full RAG pipeline for code Q&A."""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

from src import config  # type: ignore[import]
from src.adjudicator.index import adjudicate_batch  # type: ignore[import]
from src.db.chroma_client import ChromaClient  # type: ignore[import]
from src.embeddings.ollama_client import OllamaClient  # type: ignore[import]
from src.generation.generator import generate_plan_and_questions  # type: ignore[import]
from src.generation.paraphrase import paraphrase_and_score  # type: ignore[import]
from src.sync.pocketbase_sync import PocketBaseSync  # type: ignore[import]
from src.validators.static_checks import run_static_checks  # type: ignore[import]
from src.verifier.verifier import verify_question, verify_batch  # type: ignore[import]

logger = logging.getLogger(__name__)

# Sentinel explanation used when generation fails to produce one
_EXPLANATION_FALLBACK: dict[str, Any] = {
    "error": "Generation failed — using basic plan"
}

# Verdict → numeric score reused from verifier module (avoid re-import)
_VERDICT_SCORE: dict[str, float] = {"yes": 1.0, "partial": 0.5, "no": 0.0}


async def _verify_explanation(
    code_explanation: dict[str, Any],
    context: str,
) -> tuple[dict[str, Any], float]:
    """
    Verify the generated codeExplanation against retrieved context.

    Uses the existing verify_question() reusing 'overview' as the hint.
    Returns (verification_result_dict, numeric_score).
    On any failure, defaults to partial (0.5).
    """
    if "error" in code_explanation:
        # Fallback explanation — treat as partial
        return {"verdict": "partial", "score": 0.5, "confidence": 0.3, "evidence": []}, 0.5

    overview = code_explanation.get("overview", "")
    if not overview:
        return {"verdict": "partial", "score": 0.5, "confidence": 0.3, "evidence": []}, 0.5

    try:
        result = await verify_question(
            question="Summarize the high-level purpose, entry points, and tech stack of this code.",
            hint=overview,
            context=context,
        )
        score = _VERDICT_SCORE.get(result.get("verdict", "partial"), 0.5)
        return result, score
    except Exception as exc:
        logger.warning("Explanation verification failed: %s", exc)
        return {"verdict": "partial", "score": 0.5, "confidence": 0.3, "evidence": []}, 0.5


async def run_project_explain(
    limit: int = 10,
    topic_filter: Optional[str] = None,
) -> dict[str, Any]:
    """
    Full pipeline for project_explain mode:

    1. Query ChromaDB for relevant code chunks (prioritize weak areas)
    2. Build context from top chunks
    3. Generate plan + questions  (now includes codeExplanation)
    4. Extract & verify codeExplanation
    5. Paraphrase hints (sequential)
    6. Verify questions against context + explanation
    7. Run static checks on retrieved code
    8. Adjudicate confidence + decisions  (with S_e signal)
    9. Sync to PocketBase (async outbox)

    Returns the enriched plan dict with questions annotated with decisions,
    plus codeExplanation, overallConfidence, and hasBugFlag.
    """
    cfg = config.load_config()
    ollama = OllamaClient()
    chroma = ChromaClient(collection_name=cfg["chroma"]["collection_project"])
    syncer = PocketBaseSync()

    # ------------------------------------------------------------------
    # 1. Retrieve context
    # ------------------------------------------------------------------
    query_text = topic_filter or "important code logic functions classes"
    query_vec = await ollama.embed(query_text)

    # Prioritize chunks with high weakScore (items the user struggles with)
    results = chroma.query(query_vec, n_results=8)

    if not results:
        logger.warning("No chunks found in ChromaDB — please run ingest first")
        return {
            "codeExplanation": _EXPLANATION_FALLBACK,
            "planSummary": "No code indexed yet. Please run `ingest` first.",
            "planSteps": ["Run: python src/cli.py ingest --mode project_explain"],
            "questions": [],
            "overallConfidence": 0.0,
            "hasBugFlag": False,
        }

    # Sort by weakScore descending to prioritize harder areas
    results.sort(key=lambda r: float(r["metadata"].get("weakScore", 0.0)), reverse=True)

    context = "\n\n---\n\n".join(
        [
            f"// File: {r['metadata'].get('file', 'unknown')}\n{r['text']}"
            for r in results[:5]
        ]
    )
    top_similarity = results[0]["similarity"] if results else 0.0


    # Filter chunks reviewed within the cooldown window
    cooldown_hours: int = config.get("generation.chunkCooldownHours", 24)
    if cooldown_hours > 0:
        from datetime import timezone, timedelta
        cutoff = datetime.now(timezone.utc) - timedelta(hours=cooldown_hours)
        def _recently_reviewed(r: dict) -> bool:
            ts = r["metadata"].get("lastReviewed", "")
            if not ts:
                return False
            try:
                reviewed = datetime.fromisoformat(ts).replace(tzinfo=timezone.utc)
                return reviewed > cutoff
            except ValueError:
                return False
        
        fresh = [r for r in results if not _recently_reviewed(r)]
        if len(fresh) >= 3:          # only apply filter if enough fresh chunks remain
            results = fresh
        else:
            logger.info("Cooldown filter skipped — not enough fresh chunks (%d available)", len(fresh))


    # ------------------------------------------------------------------
    # 2. Generate plan + questions  (single call — includes codeExplanation)
    # ------------------------------------------------------------------
    q_cfg = cfg.get("generation", {})
    gen_result = await generate_plan_and_questions(
        context_snippet=context,
        mode="project_explain",
        extra_context=f"Files: {[r['metadata'].get('file') for r in results[:5]]}",
        questions_min=q_cfg.get("questions_min", 3),
        questions_max=min(limit, q_cfg.get("questions_max", 5)),
    )

    # ------------------------------------------------------------------
    # 3. Extract codeExplanation with graceful fallback
    # ------------------------------------------------------------------
    try:
        code_explanation: dict[str, Any] = gen_result["codeExplanation"]
        if not isinstance(code_explanation, dict):
            raise KeyError("codeExplanation is not a dict")
    except KeyError:
        logger.warning("Explanation gen failed; fallback to questions-only")
        code_explanation = dict(_EXPLANATION_FALLBACK)

    questions: list[dict[str, Any]] = gen_result.get("questions", [])
    if not questions:
        logger.warning("Generator returned no questions")
        return {
            **gen_result,
            "codeExplanation": code_explanation,
            "overallConfidence": 0.0,
            "hasBugFlag": False,
        }

    # ------------------------------------------------------------------
    # 4. Verify codeExplanation against context
    # ------------------------------------------------------------------
    explanation_verdict_result, explanation_verdict_score = await _verify_explanation(
        code_explanation, context
    )

    # ------------------------------------------------------------------
    # 5. Paraphrase hints
    # ------------------------------------------------------------------
    paraphrase_results: list[dict[str, Any]] = []
    for q in questions:
        p = await paraphrase_and_score(q.get("hint", ""))
        paraphrase_results.append(p)

    # ------------------------------------------------------------------
    # 6. Verify questions — augment context with explanation for tighter checks
    # ------------------------------------------------------------------
    # Append a brief explanation summary so the verifier can check alignment
    explanation_summary = (
        f"\n\n[Code Explanation Context]\nOverview: {code_explanation.get('overview', '')}\n"
        f"Flow: {'; '.join(code_explanation.get('flowDiagram', []))}"
    )
    augmented_context = context + explanation_summary
    verifications = await verify_batch(questions, context=augmented_context)

    # ------------------------------------------------------------------
    # 7. Static checks on retrieved source
    # ------------------------------------------------------------------
    top_lang = results[0]["metadata"].get("lang", "py") if results else "py"
    top_source = results[0]["text"] if results else ""
    static_result = run_static_checks(top_source, top_lang)

    # Flag if potentialGaps mentions bugs (case-insensitive)
    gaps_text = " ".join(code_explanation.get("potentialGaps", [])).lower()
    has_bug_flag = "bug" in gaps_text or "defect" in gaps_text or "error" in gaps_text

    static_results = [static_result] * len(questions)

    # ------------------------------------------------------------------
    # 8. Adjudicate (with S_e signal)
    # ------------------------------------------------------------------
    adj_results = adjudicate_batch(
        questions=questions,
        verifications=verifications,
        paraphrase_results=paraphrase_results,
        static_results=static_results,
        retrieval_similarities=[top_similarity] * len(questions),
        explanation_verdicts=[explanation_verdict_score] * len(questions),
    )

    # overallConfidence is shared across all adj results (set by adjudicate_batch)
    overall_confidence: float = adj_results[0].get("overallConfidence", 0.0) if adj_results else 0.0

    # ------------------------------------------------------------------
    # 9. Annotate questions with decisions + sync to PocketBase
    # ------------------------------------------------------------------
    enriched_questions: list[dict[str, Any]] = []
    for q, adj in zip(questions, adj_results):
        enriched = {
            **q,
            "confidence": adj["confidence"],
            "decision": adj["decision"],
            "adjudication": adj,
        }
        enriched_questions.append(enriched)

        # Update lastReviewed in ChromaDB for retrieved chunks
        for r in results[:3]:
            chroma.update_metadata(r["id"], {"lastReviewed": datetime.utcnow().isoformat()})

        # Sync to PocketBase
        await syncer.send_record(
            record_type="code_questions",
            question=q.get("question", ""),
            hint=q.get("hint", ""),
            q_type=q.get("type", "short_answer"),
            source=results[0]["metadata"].get("file", "unknown") if results else "",
            tags=q.get("tags", []),
            confidence=adj["confidence"],
            verification=adj,
        )

    # Flush any pending outbox records
    await syncer.flush_outbox()

    return {
        "codeExplanation": code_explanation,
        "explanationVerdict": explanation_verdict_result,
        "planSummary": gen_result.get("planSummary", ""),
        "planSteps": gen_result.get("planSteps", []),
        "questions": enriched_questions,
        "overallConfidence": overall_confidence,
        "hasBugFlag": has_bug_flag,
        "sourceFiles": [r["metadata"].get("file") for r in results[:5]],
        "totalChunksRetrieved": len(results),
    }