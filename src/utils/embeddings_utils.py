"""Embedding math utilities: cosine similarity, normalization, top-k."""
from __future__ import annotations

import math
from typing import Any


def dot_product(a: list[float], b: list[float]) -> float:
    """Compute dot product of two equal-length vectors."""
    return sum(x * y for x, y in zip(a, b))


def magnitude(v: list[float]) -> float:
    """Compute L2 norm (magnitude) of a vector."""
    return math.sqrt(sum(x * x for x in v))


def normalize(v: list[float]) -> list[float]:
    """Return L2-normalized vector. Returns zero vector if magnitude is 0."""
    mag = magnitude(v)
    if mag == 0.0:
        return [0.0] * len(v)
    return [x / mag for x in v]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """
    Compute cosine similarity between two vectors.

    Returns a value in [-1, 1].
    Use (result + 1) / 2 to normalize to [0, 1].
    """
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} vs {len(b)}")
    mag_a = magnitude(a)
    mag_b = magnitude(b)
    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0
    return dot_product(a, b) / (mag_a * mag_b)


def cosine_similarity_normalized(a: list[float], b: list[float]) -> float:
    """
    Cosine similarity normalized to [0, 1].
    0.0 = completely opposite, 0.5 = orthogonal, 1.0 = identical direction.
    """
    return (cosine_similarity(a, b) + 1.0) / 2.0


def top_k(
    query_vec: list[float],
    candidates: list[dict[str, Any]],
    k: int = 5,
    vec_key: str = "embedding",
) -> list[dict[str, Any]]:
    """
    Return the top-k candidates by cosine similarity to query_vec.

    Each candidate in `candidates` must have a key `vec_key` containing a list[float].
    Returns candidates sorted by descending similarity, with a "similarity" field added.
    """
    scored: list[tuple[float, dict[str, Any]]] = []
    for candidate in candidates:
        vec = candidate.get(vec_key)
        if not vec:
            continue
        try:
            sim = cosine_similarity(query_vec, vec)
        except ValueError:
            sim = 0.0
        scored.append((sim, candidate))

    scored.sort(key=lambda x: x[0], reverse=True)
    results = []
    for sim, candidate in scored[:k]:
        results.append({**candidate, "similarity": round(sim, 4)})
    return results