"""ChromaDB wrapper: upsert, query, export backup."""
from __future__ import annotations

import gzip
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from src import config  # type: ignore[import]
from src.utils.fs import atomic_write_json  # type: ignore[import]

logger = logging.getLogger(__name__)


class ChromaClient:
    def __init__(self, collection_name: str | None = None) -> None:
        import chromadb  # type: ignore[import]
        from chromadb.config import Settings  # type: ignore[import]

        cfg = config.load_config()
        persist_dir = cfg["chroma"]["persist_dir"]
        Path(persist_dir).mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )

        col_name = collection_name or cfg["chroma"]["collection_project"]
        self._col = self._client.get_or_create_collection(
            name=col_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.debug("ChromaDB collection '%s' ready", col_name)

    def ping(self) -> bool:
        self._client.heartbeat()
        return True

    # -----------------------------------------------------------------------
    # Upsert
    # -----------------------------------------------------------------------

    def upsert(
        self,
        doc_id: str,
        text: str,
        embedding: list[float],
        metadata: dict[str, Any],
    ) -> None:
        """Upsert a single document."""
        safe_meta = _sanitize_metadata(metadata)
        self._col.upsert(
            ids=[doc_id],
            documents=[text],
            embeddings=[embedding],
            metadatas=[safe_meta],
        )

    def upsert_batch(self, docs: list[dict[str, Any]]) -> None:
        """
        Upsert a batch of documents.

        Each doc must have: id, text, embedding, metadata.
        """
        if not docs:
            return
        ids = [d["id"] for d in docs]
        texts = [d["text"] for d in docs]
        embeddings = [d["embedding"] for d in docs]
        metadatas = [_sanitize_metadata(d.get("metadata", {})) for d in docs]

        self._col.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        logger.debug("Upserted %d documents", len(docs))

    # -----------------------------------------------------------------------
    # Query
    # -----------------------------------------------------------------------

    def query(
        self,
        query_embedding: list[float],
        n_results: int = 5,
        where: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        """
        Query by embedding vector.

        Returns list of dicts with: id, text, metadata, distance.
        """
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, self._col.count() or 1),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self._col.query(**kwargs)

        output: list[dict[str, Any]] = []
        if not results or not results.get("ids"):
            return output

        ids = results["ids"][0]
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        for doc_id, doc, meta, dist in zip(ids, docs, metas, dists):
            output.append(
                {
                    "id": doc_id,
                    "text": doc,
                    "metadata": meta,
                    "distance": dist,
                    # Convert cosine distance to similarity (0..1)
                    "similarity": max(0.0, 1.0 - dist),
                }
            )
        return output

    def query_by_text(
        self,
        query_text: str,
        n_results: int = 5,
        where: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        """Query using Chroma's built-in embedding (requires embed function set on collection)."""
        kwargs: dict[str, Any] = {
            "query_texts": [query_text],
            "n_results": min(n_results, self._col.count() or 1),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self._col.query(**kwargs)
        output: list[dict[str, Any]] = []
        if not results or not results.get("ids"):
            return output

        for doc_id, doc, meta, dist in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append({
                "id": doc_id,
                "text": doc,
                "metadata": meta,
                "distance": dist,
                "similarity": max(0.0, 1.0 - dist),
            })
        return output

    # -----------------------------------------------------------------------
    # Metadata updates
    # -----------------------------------------------------------------------

    def update_metadata(self, doc_id: str, updates: dict[str, Any]) -> None:
        """Update metadata fields for a document (partial update)."""
        try:
            existing = self._col.get(ids=[doc_id], include=["metadatas"])
            if not existing["metadatas"]:
                logger.warning("Document %s not found", doc_id)
                return
            meta = existing["metadatas"][0]
            meta.update(updates)
            self._col.update(ids=[doc_id], metadatas=[_sanitize_metadata(meta)])
        except Exception as e:
            logger.error("Failed to update metadata for %s: %s", doc_id, e)

    def update_weak_score(
        self, doc_id: str, correct: bool, notes: str | None = None
    ) -> None:
        """Adjust weakScore and correctAttempts based on user feedback."""
        try:
            existing = self._col.get(ids=[doc_id], include=["metadatas"])
            if not existing["metadatas"]:
                return
            meta = existing["metadatas"][0]
            attempts = int(meta.get("correctAttempts", 0))
            weak = float(meta.get("weakScore", 0.0))

            if correct:
                attempts += 1
                weak = max(0.0, weak - 0.1)
            else:
                weak = min(1.0, weak + 0.2)

            meta["correctAttempts"] = attempts
            meta["weakScore"] = weak
            meta["lastReviewed"] = datetime.utcnow().isoformat()
            if notes:
                meta["notes"] = notes

            self._col.update(ids=[doc_id], metadatas=[_sanitize_metadata(meta)])
        except Exception as e:
            logger.error("update_weak_score failed: %s", e)

    # -----------------------------------------------------------------------
    # Listing
    # -----------------------------------------------------------------------

    def list_recent(
        self, limit: int = 20, decision_filter: str | None = None
    ) -> list[dict[str, Any]]:
        """Return recently stored documents."""
        try:
            where = {"decision": decision_filter} if decision_filter else None
            kwargs: dict[str, Any] = {
                "limit": limit,
                "include": ["documents", "metadatas"],
            }
            if where:
                kwargs["where"] = where
            results = self._col.get(**kwargs)
            output = []
            for doc_id, doc, meta in zip(
                results.get("ids", []),
                results.get("documents", []),
                results.get("metadatas", []),
            ):
                output.append({"id": doc_id, "text": doc, "metadata": meta})
            return output
        except Exception as e:
            logger.error("list_recent failed: %s", e)
            return []

    def collection_stats(self) -> dict[str, Any]:
        """Return basic stats about the collection."""
        count = self._col.count()
        return {
            "total_chunks": count,
            "collection": self._col.name,
        }

    # -----------------------------------------------------------------------
    # Backup
    # -----------------------------------------------------------------------

    def export_backup(self) -> Path:
        """Export all documents + metadata to a timestamped gzipped JSON in ./backup/."""
        cfg = config.load_config()
        backup_dir = Path(cfg.get("backup_dir", "./backup"))
        backup_dir.mkdir(parents=True, exist_ok=True)

        all_data = self._col.get(include=["documents", "metadatas"])
        ids = all_data.get("ids", [])
        docs = all_data.get("documents", [])
        metas = all_data.get("metadatas", [])

        backup_records: list[dict[str, Any]] = [
            {
                "id": doc_id,
                "document": docs[i] if i < len(docs) else "",
                "metadata": metas[i] if i < len(metas) else {},
            }
            for i, doc_id in enumerate(ids)
        ]

        payload = {
            "backup_schema_version": 1,
            "collection": self._col.name,
            "created_utc": datetime.utcnow().isoformat(),
            "records": backup_records,
        }

        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        out_path = backup_dir / f"chroma_backup_{self._col.name}_{ts}.json.gz"

        # Write gzip-compressed JSON
        with gzip.open(out_path, "wt", encoding="utf-8") as gz:
            json.dump(payload, gz, ensure_ascii=False, indent=2)

        # Write SHA-256 checksum alongside
        h = hashlib.sha256()
        with open(out_path, "rb") as f:
            for block in iter(lambda: f.read(8192), b""):
                h.update(block)
        out_path.with_suffix(".sha256").write_text(h.hexdigest(), encoding="utf-8")

        logger.info("Backup exported to %s (%d records)", out_path, len(backup_records))
        return out_path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sanitize_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """
    ChromaDB only accepts str, int, float, or bool as metadata values.
    Convert everything else to string.
    """
    clean: dict[str, Any] = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)):
            clean[k] = v
        elif v is None:
            clean[k] = ""
        else:
            clean[k] = json.dumps(v)
    return clean