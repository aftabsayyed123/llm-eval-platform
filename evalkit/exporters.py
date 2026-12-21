"""Optional: also send traces to Langfuse, so teams that already use it see them there.

Uses Langfuse's public ingestion API (POST /api/public/ingestion, basic auth with the public/secret key).
Export failures are logged and never break ingestion into our own store.
"""
import logging
import os
import uuid
from datetime import timezone

import httpx

logger = logging.getLogger("evalkit.export")


def langfuse_batch(trace) -> dict:
    at = trace.created_at.astimezone(timezone.utc).isoformat()
    return {"batch": [
        {"id": str(uuid.uuid4()), "type": "trace-create", "timestamp": at,
         "body": {"id": trace.id, "name": trace.name, "metadata": {"app": trace.app, "prompt_version": trace.prompt_version}}},
        {"id": str(uuid.uuid4()), "type": "generation-create", "timestamp": at,
         "body": {"traceId": trace.id, "name": trace.name, "model": trace.model, "input": trace.input,
                  "output": trace.output, "usage": {"input": trace.input_tokens, "output": trace.output_tokens},
                  "metadata": {"latency_ms": trace.latency_ms, "online_scores": trace.online_scores}}},
    ]}


def export_langfuse(trace, client: httpx.Client | None = None) -> bool:
    host = os.getenv("LANGFUSE_HOST")
    if not host:
        return False
    try:
        client = client or httpx.Client(timeout=5)
        response = client.post(f"{host}/api/public/ingestion", json=langfuse_batch(trace),
                               auth=(os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"]))
        response.raise_for_status()
        return True
    except (httpx.HTTPError, KeyError) as error:
        logger.warning("langfuse_export_failed", extra={"error": type(error).__name__})
        return False
