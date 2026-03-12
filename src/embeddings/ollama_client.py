"""Ollama HTTP client with retries, JSON extraction, and embedding batching."""
from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src import config  # type: ignore[import]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# JSON extraction helpers
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> dict[str, Any] | list[Any]:
    """
    Extract the first valid JSON object or array from `text`.

    Strategy:
    1. Try direct json.loads (fast path).
    2. Find the first '{' or '[' and use bracket-matching to extract the substring.
    3. Strip markdown code fences and retry.
    """
    text = text.strip()

    # Fast path
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strip markdown fences
    cleaned = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.MULTILINE).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Bracket-matching fallback
    for start_char, end_char in (("{", "}"), ("[", "]")):
        idx = cleaned.find(start_char)
        if idx == -1:
            continue
        depth = 0
        in_string = False
        escape = False
        for i, ch in enumerate(cleaned[idx:], idx):
            if escape:
                escape = False
                continue
            if ch == "\\" and in_string:
                escape = True
                continue
            if ch == '"' and not escape:
                in_string = not in_string
            if not in_string:
                if ch == start_char:
                    depth += 1
                elif ch == end_char:
                    depth -= 1
                    if depth == 0:
                        candidate = cleaned[idx : i + 1]
                        try:
                            return json.loads(candidate)
                        except json.JSONDecodeError:
                            break

    raise ValueError(f"Could not extract JSON from response:\n{text[:500]}")


# ---------------------------------------------------------------------------
# Ollama client
# ---------------------------------------------------------------------------

class OllamaClient:
    def __init__(self) -> None:
        cfg = config.load_config()
        self.host: str = cfg["ollama"]["host"]
        self.gen_model: str = cfg["ollama"]["generator_model"]
        self.gen_fallback: str = cfg["ollama"]["generator_fallback_model"]
        self.verifier_model: str = cfg["ollama"]["verifier_model"]
        self.embed_model: str = cfg["ollama"]["embed_model"]
        self.timeout: int = cfg["ollama"].get("timeout", 120)
        self.max_retries: int = cfg["ollama"].get("max_retries", 3)

    # -----------------------------------------------------------------------
    # Ping
    # -----------------------------------------------------------------------

    async def ping(self) -> bool:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{self.host}/api/tags")
            resp.raise_for_status()
            return True

    # -----------------------------------------------------------------------
    # Embeddings
    # -----------------------------------------------------------------------

    async def embed(self, text: str, model: str | None = None) -> list[float]:
        """Embed a single text string using the configured embed model."""
        return await self._embed_request(text, model or self.embed_model)

    @retry(
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
    )
    async def _embed_request(self, text: str, model: str) -> list[float]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.host}/api/embeddings",
                json={"model": model, "prompt": text},
            )
            resp.raise_for_status()
            data = resp.json()
            embedding = data.get("embedding")
            if not embedding:
                raise ValueError(f"No embedding in response: {data}")
            return embedding  # type: ignore[return-value]

    async def embed_batch(
        self, texts: list[str], batch_size: int = 8
    ) -> list[list[float]]:
        """
        Embed a list of texts in batches to reduce overhead.
        Returns embeddings in the same order as input.
        """
        results: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_results = []
            for text in batch:
                vec = await self.embed(text)
                batch_results.append(vec)
            results.extend(batch_results)
            logger.debug("Embedded batch %d/%d", min(i + batch_size, len(texts)), len(texts))
        return results

    # -----------------------------------------------------------------------
    # Generation
    # -----------------------------------------------------------------------

    @retry(
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=20),
    )
    async def _generate_raw(self, prompt: str, model: str, system: str = "") -> str:
        """Call Ollama /api/generate and return raw text response."""
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 2048},
        }
        if system:
            payload["system"] = system

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.host}/api/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return str(data.get("response", ""))

    async def generate_json(
        self,
        prompt: str,
        system: str = "",
        model: str | None = None,
        use_verifier: bool = False,
    ) -> dict[str, Any] | list[Any]:
        """
        Generate text and extract JSON from the response.
        Falls back to 7b model on failure.
        """
        target_model = (
            self.verifier_model
            if use_verifier
            else (model or self.gen_model)
        )
        fallback = self.gen_fallback

        try:
            raw = await self._generate_raw(prompt, target_model, system)
            return _extract_json(raw)
        except (ValueError, json.JSONDecodeError) as e:
            logger.warning("JSON extraction failed for %s: %s — retrying with fallback", target_model, e)

        if target_model != fallback:
            try:
                raw = await self._generate_raw(prompt, fallback, system)
                return _extract_json(raw)
            except Exception as e2:
                logger.error("Fallback model also failed: %s", e2)
                raise

        raise RuntimeError("All models failed to produce valid JSON")

    async def generate_text(
        self,
        prompt: str,
        system: str = "",
        model: str | None = None,
        use_verifier: bool = False,
    ) -> str:
        """Generate free-form text (no JSON extraction)."""
        target_model = (
            self.verifier_model
            if use_verifier
            else (model or self.gen_model)
        )
        try:
            return await self._generate_raw(prompt, target_model, system)
        except Exception as e:
            logger.warning("Primary generate_text failed (%s): %s", target_model, e)
            return await self._generate_raw(prompt, self.gen_fallback, system)