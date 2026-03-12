"""FastAPI wrapper exposing the RAG system to external backends."""
from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime
from typing import Any, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src import config  # type: ignore[import]

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Local RAG Agent API",
    description="Multi-agent RAG system for code explanation and DSA practice",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

def verify_api_key(x_api_key: str = Header(...)) -> str:
    """Validate the X-API-Key header."""
    expected = config.get("api.api_key", "")
    if not expected or x_api_key != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )
    return x_api_key


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class DailyRequest(BaseModel):
    mode: str = "project_explain"  # project_explain | dsa_practice
    limit: int = 10
    topic_filter: Optional[str] = None  # optional topic hint


class IngestRequest(BaseModel):
    mode: str = "project_explain"
    path: Optional[str] = None


class FeedbackRequest(BaseModel):
    question_id: str
    answer: str
    correct: bool
    notes: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    ollama_reachable: bool
    chroma_ok: bool


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check — verifies Ollama and ChromaDB are reachable."""
    from src.embeddings.ollama_client import OllamaClient  # type: ignore[import]
    from src.db.chroma_client import ChromaClient  # type: ignore[import]

    ollama_ok = False
    chroma_ok = False

    try:
        client = OllamaClient()
        await client.ping()
        ollama_ok = True
    except Exception as e:
        logger.warning("Ollama unreachable: %s", e)

    try:
        chroma = ChromaClient()
        chroma.ping()
        chroma_ok = True
    except Exception as e:
        logger.warning("ChromaDB unreachable: %s", e)

    return HealthResponse(
        status="ok" if (ollama_ok and chroma_ok) else "degraded",
        timestamp=datetime.utcnow().isoformat(),
        ollama_reachable=ollama_ok,
        chroma_ok=chroma_ok,
    )


@app.post("/api/daily")
async def daily_plan(
    req: DailyRequest,
    _: str = Depends(verify_api_key),
) -> dict[str, Any]:
    """
    Generate a daily revision plan + questions for the given mode.

    Returns a JSON object with:
      - planSummary: str
      - planSteps: list[str]
      - questions: list[QuestionRecord]
      - mode: str
      - generatedAt: str
    """
    if req.mode not in ("project_explain", "dsa_practice"):
        raise HTTPException(status_code=400, detail="Invalid mode")

    try:
        if req.mode == "project_explain":
            from src.modes.project_explain import run_project_explain  # type: ignore[import]
            result = await run_project_explain(limit=req.limit, topic_filter=req.topic_filter)
        else:
            from src.modes.dsa_practice import run_dsa_practice  # type: ignore[import]
            result = await run_dsa_practice(limit=req.limit, topic_filter=req.topic_filter)

        result["mode"] = req.mode
        result["generatedAt"] = datetime.utcnow().isoformat()
        return result

    except Exception as e:
        logger.exception("Error generating daily plan")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ingest")
async def ingest(
    req: IngestRequest,
    _: str = Depends(verify_api_key),
) -> dict[str, Any]:
    """
    Trigger ingestion of project or DSA files into ChromaDB.
    This runs in the background — returns immediately with a job_id.
    """
    from src.ingest.scan import scan_and_ingest  # type: ignore[import]

    job_id = str(uuid.uuid4())

    async def _bg() -> None:
        try:
            await scan_and_ingest(mode=req.mode, override_path=req.path)
            logger.info("Ingest job %s complete", job_id)
        except Exception:
            logger.exception("Ingest job %s failed", job_id)

    asyncio.create_task(_bg())
    return {"job_id": job_id, "status": "queued", "mode": req.mode}


@app.get("/api/questions")
async def list_questions(
    mode: str = "project_explain",
    limit: int = 20,
    decision: Optional[str] = None,
    _: str = Depends(verify_api_key),
) -> dict[str, Any]:
    """
    Return recently generated questions from ChromaDB metadata.

    Query params:
      - mode: project_explain | dsa_practice
      - limit: max records to return
      - decision: filter by auto_publish | publish_with_review_flag | queue_for_manual_review
    """
    from src.db.chroma_client import ChromaClient  # type: ignore[import]

    collection = "project_chunks" if mode == "project_explain" else "dsa_chunks"
    chroma = ChromaClient(collection_name=collection)

    try:
        records = chroma.list_recent(limit=limit, decision_filter=decision)
        return {"questions": records, "total": len(records)}
    except Exception as e:
        logger.exception("Error listing questions")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/feedback")
async def feedback(
    req: FeedbackRequest,
    _: str = Depends(verify_api_key),
) -> dict[str, Any]:
    """
    Submit user answer feedback to update weakScore and correctAttempts metadata.
    """
    from src.db.chroma_client import ChromaClient  # type: ignore[import]

    chroma = ChromaClient()
    try:
        chroma.update_weak_score(
            doc_id=req.question_id,
            correct=req.correct,
            notes=req.notes,
        )
        return {"status": "ok", "question_id": req.question_id}
    except Exception as e:
        logger.exception("Error saving feedback")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats")
async def stats(
    mode: str = "project_explain",
    _: str = Depends(verify_api_key),
) -> dict[str, Any]:
    """Return basic stats: chunk count, average confidence, coverage by type."""
    from src.db.chroma_client import ChromaClient  # type: ignore[import]

    collection = "project_chunks" if mode == "project_explain" else "dsa_chunks"
    chroma = ChromaClient(collection_name=collection)

    try:
        return chroma.collection_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))