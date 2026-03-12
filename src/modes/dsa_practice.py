"""DSA practice mode: pattern-frequency stats and daily practice sets."""
from __future__ import annotations

import logging
from collections import Counter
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


def compute_pattern_stats(
    chunks: list[dict[str, Any]],
) -> dict[str, int]:
    """
    Compute pattern frequency from chunk metadata.

    Expected metadata field: 'pattern' (e.g., 'sliding_window', 'dp', 'graph').
    """
    patterns = [c["metadata"].get("pattern", "unknown") for c in chunks]
    counter: Counter[str] = Counter(patterns)
    return dict(counter.most_common())


def select_diverse_set(
    chunks: list[dict[str, Any]],
    target_count: int = 5,
) -> list[dict[str, Any]]:
    """
    Select a diverse practice set that maximizes pattern coverage
    and mixes difficulties.

    Strategy:
    1. Group by pattern.
    2. Pick round-robin across patterns to maximize coverage.
    3. Within each pattern, prefer chunks with high weakScore and old lastReviewed.
    """
    if not chunks:
        return []

    # Group by pattern
    by_pattern: dict[str, list[dict[str, Any]]] = {}
    for chunk in chunks:
        pattern = chunk["metadata"].get("pattern", "unknown")
        by_pattern.setdefault(pattern, []).append(chunk)

    # Sort each group by weakScore desc, then by lastReviewed asc (oldest first)
    def sort_key(c: dict[str, Any]) -> tuple[float, str]:
        weak = float(c["metadata"].get("weakScore", 0.0))
        reviewed = c["metadata"].get("lastReviewed", "")
        return (-weak, reviewed)  # negative for desc sort on weakScore

    for pattern in by_pattern:
        by_pattern[pattern].sort(key=sort_key)

    # Round-robin selection
    selected: list[dict[str, Any]] = []
    patterns_list = list(by_pattern.values())
    i = 0
    while len(selected) < target_count and any(patterns_list):
        pool = patterns_list[i % len(patterns_list)]
        if pool:
            selected.append(pool.pop(0))
        # Remove exhausted pools
        patterns_list = [p for p in patterns_list if p]
        i += 1

    return selected


async def run_dsa_practice(
    limit: int = 10,
    topic_filter: Optional[str] = None,
) -> dict[str, Any]:
    """
    Full pipeline for dsa_practice mode:

    1. Retrieve DSA problem chunks from ChromaDB
    2. Compute pattern-frequency stats
    3. Select a diverse daily practice set
    4. Generate practice questions with hints (no full answers)
    5. Paraphrase + verify + static check + adjudicate
    6. Sync to PocketBase

    Returns enriched plan with daily practice set.
    """
    cfg = config.load_config()
    ollama = OllamaClient()
    chroma = ChromaClient(collection_name=cfg["chroma"]["collection_dsa"])
    syncer = PocketBaseSync()

    # ------------------------------------------------------------------
    # 1. Retrieve problem chunks
    # ------------------------------------------------------------------
    query_text = topic_filter or "algorithm data structure problem solution"
    query_vec = await ollama.embed(query_text)
    results = chroma.query(query_vec, n_results=20)

    if not results:
        logger.warning("No DSA problems found — please run ingest first")
        return {
            "planSummary": "No DSA problems indexed. Please run `ingest --mode dsa_practice` first.",
            "planSteps": ["Run: python src/cli.py ingest --mode dsa_practice"],
            "questions": [],
            "patternStats": {},
        }

    # ------------------------------------------------------------------
    # 2. Pattern stats
    # ------------------------------------------------------------------
    pattern_stats = compute_pattern_stats(results)

    # ------------------------------------------------------------------
    # 3. Diverse selection
    # ------------------------------------------------------------------
    q_cfg = cfg.get("generation", {})
    daily_count = min(limit, q_cfg.get("daily_dsa_count", 5))
    selected = select_diverse_set(results, target_count=daily_count)
    top_similarity = results[0]["similarity"] if results else 0.0

    context = "\n\n---\n\n".join(
        [
            f"# {r['metadata'].get('title', 'Problem')}\n\n{r['text']}"
            for r in selected
        ]
    )
    extra = (
        f"Pattern frequency stats: {pattern_stats}\n"
        f"Focus on underrepresented patterns and high-weakness areas."
    )

    # ------------------------------------------------------------------
    # 4. Generate questions
    # ------------------------------------------------------------------
    gen_result = await generate_plan_and_questions(
        context_snippet=context,
        mode="dsa_practice",
        extra_context=extra,
        questions_min=q_cfg.get("questions_min", 8),
        questions_max=min(limit, q_cfg.get("questions_max", 12)),
    )

    questions: list[dict[str, Any]] = gen_result.get("questions", [])
    if not questions:
        return gen_result

    # ------------------------------------------------------------------
    # 5. Paraphrase + verify + static + adjudicate
    # ------------------------------------------------------------------
    paraphrase_results: list[dict[str, Any]] = []
    for q in questions:
        p = await paraphrase_and_score(q.get("hint", ""))
        paraphrase_results.append(p)

    verifications = await verify_batch(questions, context=context)

    # DSA problems are text — no static code checks applicable
    static_result_neutral = {"result": "pass", "score": 1.0, "issues": [], "lang": "text"}
    static_results = [static_result_neutral] * len(questions)

    adj_results = adjudicate_batch(
        questions=questions,
        verifications=verifications,
        paraphrase_results=paraphrase_results,
        static_results=static_results,
        retrieval_similarities=[top_similarity] * len(questions),
    )

    # ------------------------------------------------------------------
    # 6. Annotate + sync
    # ------------------------------------------------------------------
    enriched_questions: list[dict[str, Any]] = []
    overall_confidence = adj_results[0].get("overallConfidence", 0.0) if adj_results else 0.0

    for q, adj in zip(questions, adj_results):
        enriched = {
            **q,
            "confidence": adj["confidence"],
            "decision": adj["decision"],
            "adjudication": adj,
        }
        enriched_questions.append(enriched)

        for r in selected[:3]:
            chroma.update_metadata(r["id"], {"lastReviewed": datetime.utcnow().isoformat()})

        await syncer.send_record(
            record_type="dsa_problems",
            question=q.get("question", ""),
            hint=q.get("hint", ""),
            q_type=q.get("type", "short_answer"),
            source=q.get("source", ""),
            tags=q.get("tags", []),
            confidence=adj["confidence"],
            verification=adj,
            extra={
                "pattern": q.get("pattern", ""),
                "difficulty": q.get("difficulty", ""),
            },
        )

    await syncer.flush_outbox()

    return {
        "planSummary": gen_result.get("planSummary", ""),
        "planSteps": gen_result.get("planSteps", []),
        "patternStats": pattern_stats,
        "questions": enriched_questions,
        "overallConfidence": overall_confidence,
        "problemsSelected": len(selected),
        "totalProblemsIndexed": len(results),
    }