"""Drop-in client for your apps: wrap an LLM call and it is traced to the platform.

    from evalkit.sdk import traced

    @traced(app="supportpilot", name="rag_answer", model="gpt-4o-mini", prompt_version="v3")
    def answer(question: str) -> dict:          # return {"output": ..., "context": [...], "usage": {...}}
        ...

Sending happens in a background thread with a short timeout: monitoring must never slow down or break the app.
"""
import functools
import os
import threading
import time
import uuid

import httpx


def send_trace(payload: dict) -> None:
    url = os.getenv("EVALKIT_URL")
    if not url:
        return

    def post():
        try:
            httpx.post(f"{url}/traces", json=payload, timeout=2, headers={"X-API-Key": os.getenv("EVALKIT_API_KEY", "")})
        except httpx.HTTPError:
            pass                                  # never let monitoring break the product
    threading.Thread(target=post, daemon=True).start()


def traced(app: str, name: str, model: str, prompt_version: str = ""):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(question: str, *args, **kwargs):
            started = time.perf_counter()
            result = func(question, *args, **kwargs)
            usage = result.get("usage", {})
            send_trace({"id": uuid.uuid4().hex, "app": app, "name": name, "model": model,
                        "prompt_version": prompt_version, "input": question, "output": result.get("output", ""),
                        "context": result.get("context", []), "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                        "input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0),
                        "cost_usd": usage.get("cost_usd", 0.0)})
            return result
        return wrapper
    return decorator
