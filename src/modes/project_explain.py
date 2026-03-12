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
from src.verifier.verifier import verify_batch  # type: ignore[import]

logger = logging.getLogger(__name__)


async def run_project_explain(
    limit: int = 10,
    topic_filter: Optional[str] = None,
) -> dict[str, Any]:
    """
    Full pipeline for project_explain mode:

    1. Query ChromaDB for relevant code chunks (prioritize weak areas)
    2. Build context from top chunks
    3. Generate plan + questions
    4. Paraphrase hints (parallel would be ideal — sequential for now)
    5. Verify questions against context
    6. Run static checks on retrieved code
    7. Adjudicate confidence + decisions
    8. Sync to PocketBase (async outbox)

    Returns the enriched plan dict with questions annotated with decisions.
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
            "planSummary": "No code indexed yet. Please run `ingest` first.",
            "planSteps": ["Run: python src/cli.py ingest --mode project_explain"],
            "questions": [],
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

    # ------------------------------------------------------------------
    # 2. Generate plan + questions
    # ------------------------------------------------------------------
    q_cfg = cfg.get("generation", {})
    gen_result = await generate_plan_and_questions(
        context_snippet=context,
        mode="project_explain",
        extra_context=f"Files: {[r['metadata'].get('file') for r in results[:5]]}",
        questions_min=q_cfg.get("questions_min", 8),
        questions_max=min(limit, q_cfg.get("questions_max", 12)),
    )

    questions: list[dict[str, Any]] = gen_result.get("questions", [])
    if not questions:
        logger.warning("Generator returned no questions")
        return gen_result

    # ------------------------------------------------------------------
    # 3. Paraphrase hints
    # ------------------------------------------------------------------
    paraphrase_results: list[dict[str, Any]] = []
    for q in questions:
        p = await paraphrase_and_score(q.get("hint", ""))
        paraphrase_results.append(p)

    # ------------------------------------------------------------------
    # 4. Verify questions
    # ------------------------------------------------------------------
    verifications = await verify_batch(questions, context=context)

    # ------------------------------------------------------------------
    # 5. Static checks on retrieved source
    # ------------------------------------------------------------------
    # Use the top chunk for static checks
    top_lang = results[0]["metadata"].get("lang", "py") if results else "py"
    top_source = results[0]["text"] if results else ""
    static_result = run_static_checks(top_source, top_lang)
    static_results = [static_result] * len(questions)  # Same source for all

    # ------------------------------------------------------------------
    # 6. Adjudicate
    # ------------------------------------------------------------------
    adj_results = adjudicate_batch(
        questions=questions,
        verifications=verifications,
        paraphrase_results=paraphrase_results,
        static_results=static_results,
        retrieval_similarities=[top_similarity] * len(questions),
    )

    # ------------------------------------------------------------------
    # 7. Annotate questions with decisions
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
        "planSummary": gen_result.get("planSummary", ""),
        "planSteps": gen_result.get("planSteps", []),
        "questions": enriched_questions,
        "sourceFiles": [r["metadata"].get("file") for r in results[:5]],
        "totalChunksRetrieved": len(results),
    }