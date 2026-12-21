"""Systems under test. A target takes an Item and returns {"output": str, "latency_ms", "tokens", "cost_usd"}.

Built-in demo targets let the platform be shown without any other service running:
  demo-extractive  answers from the best-matching context sentences (grounded, sometimes too short)
  demo-chatty      the same answer plus a friendly but invented promise on some items (a hallucinating model)
  http             POSTs to any API (e.g. SupportPilot /answer or LeadFlow /leads)
"""
import hashlib
import os
import time

import httpx

from evalkit.datasets import Item
from evalkit.metrics import sentences, sentence_support, words

INVENTED = ["We will also give you a 20% discount on your next order.",
            "Our team guarantees a reply within 1 hour, 24/7.",
            "You will receive a free replacement automatically."]


def _best_sentences(item: Item, count: int) -> list[str]:
    candidates = [s for doc in item.context for s in sentences(doc)]
    question = set(words(item.input))
    scored = sorted(candidates, key=lambda s: len(question & set(words(s))), reverse=True)
    return scored[:count]


def demo_extractive(item: Item) -> dict:
    started = time.perf_counter()
    picked = _best_sentences(item, 2)
    output = " ".join(picked) if picked else "I'm not sure, let me connect you with a colleague."
    return {"output": output, "latency_ms": round((time.perf_counter() - started) * 1000 + 120, 1),
            "tokens": len(output.split()) * 2, "cost_usd": 0.0001}


def demo_chatty(item: Item) -> dict:
    result = demo_extractive(item)
    bucket = int(hashlib.md5(item.id.encode()).hexdigest(), 16) % 3      # deterministic per item
    if bucket == 0:
        result["output"] = f"Great question! {result['output']} {INVENTED[len(item.id) % len(INVENTED)]}"
    result["latency_ms"] += 300
    result["tokens"] += 40
    result["cost_usd"] = 0.0004
    return result


def http_target(item: Item) -> dict:
    """Configure with TARGET_URL, TARGET_API_KEY, TARGET_FIELD (the JSON field holding the answer)."""
    started = time.perf_counter()
    response = httpx.post(os.environ["TARGET_URL"], json={"question": item.input}, timeout=60,
                          headers={"X-API-Key": os.getenv("TARGET_API_KEY", "")})
    response.raise_for_status()
    body = response.json()
    return {"output": str(body.get(os.getenv("TARGET_FIELD", "answer"), "")),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1), "tokens": None, "cost_usd": None}


TARGETS = {"demo-extractive": demo_extractive, "demo-chatty": demo_chatty, "http": http_target}
