"""PocketBase sync with local outbox queue and exponential backoff retries."""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src import config  # type: ignore[import]
from src.utils.fs import atomic_write, ensure_dir  # type: ignore[import]

logger = logging.getLogger(__name__)

OUTBOX_DIR = Path("./outbox")
COLLECTIONS = {
    "code_questions": "code_questions",
    "dsa_problems": "dsa_problems",
    "reviews": "reviews",
}

# ---------------------------------------------------------------------------
# Optional payload encryption hook (commented — implement with Fernet or AES)
# ---------------------------------------------------------------------------
# from cryptography.fernet import Fernet
# _FERNET_KEY = config.get("pocketbase.encrypt_key", "")
# def _encrypt_payload(payload: dict) -> dict:
#     if not _FERNET_KEY:
#         return payload
#     f = Fernet(_FERNET_KEY.encode())
#     token = f.encrypt(json.dumps(payload).encode())
#     return {"_encrypted": token.decode()}
# ---------------------------------------------------------------------------


class PocketBaseSync:
    def __init__(self) -> None:
        cfg = config.load_config()
        pb_cfg = cfg.get("pocketbase", {})
        self.enabled: bool = pb_cfg.get("enabled", False)
        self.host: str = pb_cfg.get("host", "")
        self.email: str = pb_cfg.get("email", "")
        self.password: str = pb_cfg.get("password", "")
        self.collections: dict[str, str] = pb_cfg.get("collections", COLLECTIONS)
        self.outbox_dir = Path(cfg.get("outbox_dir", "./outbox"))
        ensure_dir(self.outbox_dir)
        self._token: str = ""

    # -----------------------------------------------------------------------
    # Auth
    # -----------------------------------------------------------------------

    @retry(
        retry=retry_if_exception_type(httpx.HTTPError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
    )
    async def _authenticate(self) -> None:
        """Authenticate with PocketBase and cache auth token."""
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(
                f"{self.host}/api/admins/auth-with-password",
                json={"identity": self.email, "password": self.password},
            )
            resp.raise_for_status()
            self._token = resp.json().get("token", "")
            logger.info("PocketBase auth successful")

    def _headers(self) -> dict[str, str]:
        return {"Authorization": self._token, "Content-Type": "application/json"}

    # -----------------------------------------------------------------------
    # Send a single record
    # -----------------------------------------------------------------------

    @retry(
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2, min=2, max=60),
    )
    async def _send_to_pb(
        self, collection: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """POST a record to PocketBase collection."""
        if not self._token:
            await self._authenticate()

        async with httpx.AsyncClient(timeout=20) as client:
            resp = await client.post(
                f"{self.host}/api/collections/{collection}/records",
                headers=self._headers(),
                json=payload,
            )
            if resp.status_code == 401:
                # Token expired — re-auth and retry once
                await self._authenticate()
                resp = await client.post(
                    f"{self.host}/api/collections/{collection}/records",
                    headers=self._headers(),
                    json=payload,
                )
            resp.raise_for_status()
            return resp.json()  # type: ignore[return-value]

    async def send_record(
        self,
        record_type: str,
        question: str,
        hint: str,
        q_type: str,
        source: str,
        tags: list[str],
        confidence: float,
        verification: dict[str, Any],
        extra: dict[str, Any] | None = None,
    ) -> bool:
        """
        Build and send a record to PocketBase.

        Record payload schema matches src/schemas/question_schema.json.
        Falls back to outbox queue on failure.
        """
        record_id = str(uuid.uuid4())
        payload: dict[str, Any] = {
            "id": record_id,
            "question": question,
            "hint": hint,
            "type": q_type,
            "source": source,
            "tags": json.dumps(tags),
            "confidence": confidence,
            "verification": json.dumps(verification),
            "createdAt": datetime.utcnow().isoformat(),
            "syncedAt": "",
            **(extra or {}),
        }

        # Optional encryption hook:
        # payload = _encrypt_payload(payload)

        collection = self.collections.get(record_type, record_type)

        if not self.enabled:
            logger.debug("PocketBase sync disabled — writing to outbox only")
            self._queue_to_outbox(collection, payload)
            return False

        try:
            result = await self._send_to_pb(collection, payload)
            payload["syncedAt"] = datetime.utcnow().isoformat()
            payload["pb_id"] = result.get("id", "")
            logger.info("Synced record %s to PocketBase collection %s", record_id, collection)
            return True
        except Exception as e:
            logger.warning("PocketBase send failed, queuing to outbox: %s", e)
            self._queue_to_outbox(collection, payload)
            return False

    # -----------------------------------------------------------------------
    # Outbox queue
    # -----------------------------------------------------------------------

    def _queue_to_outbox(self, collection: str, payload: dict[str, Any]) -> Path:
        """Write a record to the local outbox for later retry."""
        ensure_dir(self.outbox_dir)
        file_id = payload.get("id", str(uuid.uuid4()))
        path = self.outbox_dir / f"{collection}_{file_id}.json"
        envelope = {
            "collection": collection,
            "payload": payload,
            "queued_at": datetime.utcnow().isoformat(),
            "attempts": 0,
        }
        atomic_write(path, json.dumps(envelope, indent=2))
        logger.debug("Queued to outbox: %s", path)
        return path

    async def flush_outbox(self) -> dict[str, int]:
        """
        Attempt to send all pending outbox records.

        Returns: {"sent": int, "failed": int, "remaining": int}
        """
        if not self.enabled:
            logger.debug("PocketBase sync disabled — skipping outbox flush")
            return {"sent": 0, "failed": 0, "remaining": len(list(self.outbox_dir.glob("*.json")))}

        sent = failed = 0
        files = list(self.outbox_dir.glob("*.json"))

        for fpath in files:
            try:
                with open(fpath) as f:
                    envelope = json.load(f)

                collection = envelope["collection"]
                payload = envelope["payload"]
                attempts = envelope.get("attempts", 0)

                await self._send_to_pb(collection, payload)
                fpath.unlink()  # Remove from outbox on success
                sent += 1
                logger.info("Flushed outbox record: %s", fpath.name)

            except Exception as e:
                failed += 1
                # Update attempt count
                try:
                    envelope["attempts"] = attempts + 1
                    envelope["last_error"] = str(e)
                    atomic_write(fpath, json.dumps(envelope, indent=2))
                except Exception:
                    pass
                logger.warning("Failed to flush %s: %s", fpath.name, e)

        remaining = len(list(self.outbox_dir.glob("*.json")))
        return {"sent": sent, "failed": failed, "remaining": remaining}

    async def outbox_count(self) -> int:
        """Return number of unsent records in the outbox."""
        return len(list(self.outbox_dir.glob("*.json")))