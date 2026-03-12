"""Paraphrase agent: independently rephrase hints to compute similarity score."""
from __future__ import annotations

import logging
from typing import Any

from src.embeddings.ollama_client import OllamaClient  # type: ignore[import]
from src.utils.embeddings_utils import cosine_similarity  # type: ignore[import]

logger = logging.getLogger(__name__)

PARAPHRASE_SYSTEM = """You are a teaching assistant. 
Rephrase the given hint in completely different words but preserving the core meaning.
Output ONLY the rephrased hint text — no preamble, no explanation."""


async def paraphrase_hint(hint: str) -> str:
    """
    Produce an independent paraphrase of `hint` using the generator model.
    Returns the paraphrased text.
    """
    if not hint.strip():
        return hint

    client = OllamaClient()
    prompt = f"Original hint: {hint}\n\nRephrase this hint:"
    try:
        rephrased = await client.generate_text(prompt, system=PARAPHRASE_SYSTEM)
        return rephrased.strip()
    except Exception as e:
        logger.error("Paraphrase failed: %s", e)
        return hint  # Return original on failure


async def compute_paraphrase_similarity(
    original_hint: str, paraphrased_hint: str
) -> float:
    """
    Embed both hints and compute cosine similarity.
    Returns a normalized similarity score S_p in [0, 1].
    """
    if not original_hint.strip() or not paraphrased_hint.strip():
        return 0.5  # Neutral score if content is missing

    client = OllamaClient()
    try:
        vecs = await client.embed_batch([original_hint, paraphrased_hint])
        sim = cosine_similarity(vecs[0], vecs[1])
        # Normalize from [-1,1] to [0,1]
        return float((sim + 1.0) / 2.0)
    except Exception as e:
        logger.error("Paraphrase similarity computation failed: %s", e)
        return 0.5  # Neutral fallback


async def paraphrase_and_score(hint: str) -> dict[str, Any]:
    """
    Full paraphrase pipeline: paraphrase + compute similarity.

    Returns:
        {
          "original": str,
          "paraphrase": str,
          "similarity": float  # S_p signal
        }
    """
    paraphrase = await paraphrase_hint(hint)
    similarity = await compute_paraphrase_similarity(hint, paraphrase)
    return {
        "original": hint,
        "paraphrase": paraphrase,
        "similarity": similarity,
    }   