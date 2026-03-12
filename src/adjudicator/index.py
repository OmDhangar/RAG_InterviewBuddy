"""Adjudicator: compute confidence scores and make publish decisions."""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Weight constants  (must sum to 1.0)
# ---------------------------------------------------------------------------
W_G = 0.25  # Generator self-score
W_E = 0.20  # Explanation alignment (NEW — S_e signal)
W_V = 0.25  # Verifier verdict
W_P = 0.15  # Paraphrase similarity
W_S = 0.10  # Static check
W_R = 0.05  # Retrieval support

# ---------------------------------------------------------------------------
# Decision thresholds
# ---------------------------------------------------------------------------
THRESHOLD_AUTO_PUBLISH = 0.75
THRESHOLD_REVIEW_FLAG = 0.45

DECISION_AUTO_PUBLISH = "auto_publish"
DECISION_REVIEW_FLAG = "publish_with_review_flag"
DECISION_MANUAL_REVIEW = "queue_for_manual_review"


def compute_confidence(
    s_g: float,
    s_e: float,
    s_p: float,
    s_v: float,
    s_s: float,
    s_r: float,
) -> float:
    """
    Compute weighted confidence before penalties.

    Signals:
        s_g: generator self-score (0..1) — use 1.0 if logprobs unavailable
        s_e: explanation alignment (0..1) — yes→1.0, partial→0.5, no→0.0
        s_p: paraphrase similarity (cosine normalized 0..1)
        s_v: verifier verdict mapped {yes:1, partial:0.5, no:0}
        s_s: static check {pass:1, warning:0.6, fail:0}
        s_r: retrieval support (top similarity 0..1)
    """
    raw = W_G * s_g + W_E * s_e + W_V * s_v + W_P * s_p + W_S * s_s + W_R * s_r
    return max(0.0, min(1.0, raw))


def apply_penalties(
    confidence: float,
    s_e: float,
    s_v: float,
    s_s: float,
    s_r: float,
) -> float:
    """
    Apply multiplicative penalties.

    Rules:
        if s_e < 0.5  (explanation unreliable) → confidence *= 0.70
        if s_v == 0 (no)                        → confidence *= 0.25
        if s_s == 0 (fail)                      → confidence *= 0.40
        if s_r < 0.35                           → confidence *= 0.60
    """
    penalized = confidence

    if s_e < 0.5:
        penalized *= 0.70
        logger.debug("Applying explanation-unreliable penalty (×0.70)")

    if s_v == 0.0:
        penalized *= 0.25
        logger.debug("Applying verifier 'no' penalty (×0.25)")

    if s_s == 0.0:
        penalized *= 0.40
        logger.debug("Applying static-fail penalty (×0.40)")

    if s_r < 0.35:
        penalized *= 0.60
        logger.debug("Applying low-retrieval penalty (×0.60)")

    return max(0.0, min(1.0, penalized))


def make_decision(confidence: float) -> str:
    """
    Map final confidence to a publish decision.

    Thresholds:
        >= 0.75 → auto_publish
        [0.45, 0.75) → publish_with_review_flag
        < 0.45 → queue_for_manual_review
    """
    if confidence >= THRESHOLD_AUTO_PUBLISH:
        return DECISION_AUTO_PUBLISH
    elif confidence >= THRESHOLD_REVIEW_FLAG:
        return DECISION_REVIEW_FLAG
    else:
        return DECISION_MANUAL_REVIEW


def adjudicate_question(
    question: dict[str, Any],
    verification: dict[str, Any],
    paraphrase_result: dict[str, Any],
    static_result: dict[str, Any],
    top_retrieval_similarity: float,
    explanation_verdict: float = 0.5,
) -> dict[str, Any]:
    """
    Full adjudication pipeline for a single question.

    Args:
        question: generated question dict (may contain a self-score field)
        verification: output from verifier.verify_question()
        paraphrase_result: output from paraphrase.paraphrase_and_score()
        static_result: output from static_checks.run_static_checks()
        top_retrieval_similarity: highest similarity score from ChromaDB query
        explanation_verdict: S_e signal — explanation alignment score (0..1).
            yes→1.0, partial→0.5, no→0.0. Defaults to 0.5 if not available.

    Returns:
        {
          "confidence": float,
          "raw_confidence": float,   # before penalties
          "decision": str,
          "signals": {...},
          "penalties_applied": [str]
        }
    """
    # --- Extract signals ---

    # S_g: generator self-score — use logprob if available, else 1.0
    s_g = float(question.get("self_score", question.get("score", 1.0)))
    s_g = max(0.0, min(1.0, s_g))

    # S_e: explanation alignment (passed from orchestrator)
    s_e = max(0.0, min(1.0, float(explanation_verdict)))

    # S_p: paraphrase similarity
    s_p = float(paraphrase_result.get("similarity", 0.5))

    # S_v: verifier verdict score (from VERDICT_MAP)
    s_v = float(verification.get("score", 0.5))

    # S_s: static check score
    s_s = float(static_result.get("score", 1.0))

    # S_r: retrieval support
    s_r = float(top_retrieval_similarity)
    s_r = max(0.0, min(1.0, s_r))

    # --- Compute raw confidence ---
    raw_conf = compute_confidence(s_g, s_e, s_p, s_v, s_s, s_r)

    # --- Apply penalties ---
    penalties_applied: list[str] = []
    conf = raw_conf

    if s_e < 0.5:
        conf *= 0.70
        penalties_applied.append("explanation_unreliable (×0.70)")

    if s_v == 0.0:
        conf *= 0.25
        penalties_applied.append("verifier_no (×0.25)")

    if s_s == 0.0:
        conf *= 0.40
        penalties_applied.append("static_fail (×0.40)")

    if s_r < 0.35:
        conf *= 0.60
        penalties_applied.append("low_retrieval (×0.60)")

    conf = max(0.0, min(1.0, conf))

    # --- Decision ---
    decision = make_decision(conf)

    return {
        "confidence": round(conf, 4),
        "raw_confidence": round(raw_conf, 4),
        "decision": decision,
        "signals": {
            "s_g": round(s_g, 4),
            "s_e": round(s_e, 4),
            "s_p": round(s_p, 4),
            "s_v": round(s_v, 4),
            "s_s": round(s_s, 4),
            "s_r": round(s_r, 4),
        },
        "explanationScore": round(s_e, 4),
        "penalties_applied": penalties_applied,
        "verifier": verification,
        "paraphrase": paraphrase_result,
        "static": static_result,
    }


def adjudicate_batch(
    questions: list[dict[str, Any]],
    verifications: list[dict[str, Any]],
    paraphrase_results: list[dict[str, Any]],
    static_results: list[dict[str, Any]],
    retrieval_similarities: list[float],
    explanation_verdicts: list[float] | None = None,
) -> list[dict[str, Any]]:
    """
    Adjudicate a batch of questions.

    All input lists must be the same length.
    Returns list of adjudication results in the same order.

    The returned list has an extra attribute-like entry appended:
    The last element is NOT a question result but the batch metadata dict
    when accessed via .pop() — instead, call adjudicate_batch_with_meta()
    for structured access. For backward compat, this function returns
    plain question results only; overallConfidence is stored on each
    result as a shared field.
    """
    _exp_verdicts = explanation_verdicts or []
    results: list[dict[str, Any]] = []
    for i, q in enumerate(questions):
        exp_v = _exp_verdicts[i] if i < len(_exp_verdicts) else 0.5
        adj = adjudicate_question(
            question=q,
            verification=verifications[i] if i < len(verifications) else {},
            paraphrase_result=paraphrase_results[i] if i < len(paraphrase_results) else {},
            static_result=static_results[i] if i < len(static_results) else {},
            top_retrieval_similarity=retrieval_similarities[i] if i < len(retrieval_similarities) else 0.0,
            explanation_verdict=exp_v,
        )
        results.append(adj)

    # Compute overallConfidence: mean question confidence + mean S_e, capped to [0, 1]
    if results:
        avg_conf = sum(r["confidence"] for r in results) / len(results)
        avg_exp = sum(r["explanationScore"] for r in results) / len(results)
        overall = max(0.0, min(1.0, (avg_conf + avg_exp) / 2.0))
    else:
        overall = 0.0

    # Attach overallConfidence to every result for easy access downstream
    for r in results:
        r["overallConfidence"] = round(overall, 4)

    return results