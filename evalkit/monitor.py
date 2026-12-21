"""Production monitoring: Prometheus metrics (scraped by Prometheus, drawn by Grafana) and rolling health checks."""
from datetime import datetime, timedelta, timezone

from prometheus_client import CollectorRegistry, Counter, Histogram
from sqlalchemy import select

from evalkit.store import Feedback, Trace

REGISTRY = CollectorRegistry()
REQUESTS = Counter("llm_requests_total", "LLM calls received", ["app", "model"], registry=REGISTRY)
LATENCY = Histogram("llm_latency_seconds", "LLM call latency", ["app"], registry=REGISTRY,
                    buckets=(0.25, 0.5, 1, 2, 4, 8, 16))
COST = Counter("llm_cost_usd_total", "Spend in USD", ["app", "model"], registry=REGISTRY)
TOKENS = Counter("llm_tokens_total", "Tokens", ["app", "direction"], registry=REGISTRY)
GROUNDED = Histogram("llm_groundedness", "Online groundedness score", ["app"], registry=REGISTRY,
                     buckets=(0.2, 0.4, 0.6, 0.8, 0.9, 1.0))
FEEDBACK = Counter("llm_feedback_total", "User feedback", ["app", "rating"], registry=REGISTRY)

ALERTS = {"groundedness_min": 0.8, "thumbs_down_max": 0.25, "p95_latency_max_ms": 4000}


def observe(trace: Trace) -> None:
    REQUESTS.labels(trace.app, trace.model).inc()
    LATENCY.labels(trace.app).observe(trace.latency_ms / 1000)
    COST.labels(trace.app, trace.model).inc(trace.cost_usd)
    TOKENS.labels(trace.app, "input").inc(trace.input_tokens)
    TOKENS.labels(trace.app, "output").inc(trace.output_tokens)
    if trace.online_scores.get("groundedness") is not None:
        GROUNDED.labels(trace.app).observe(trace.online_scores["groundedness"])


def health_summary(session, app: str, hours: int = 24) -> dict:
    since = datetime.now(timezone.utc) - timedelta(hours=hours)
    traces = list(session.scalars(select(Trace).where(Trace.app == app, Trace.created_at >= since)))
    if not traces:
        return {"app": app, "hours": hours, "traces": 0, "alerts": []}
    ids = [t.id for t in traces]
    feedback = list(session.scalars(select(Feedback).where(Feedback.trace_id.in_(ids))))
    grounded = [t.online_scores["groundedness"] for t in traces if t.online_scores.get("groundedness") is not None]
    latencies = sorted(t.latency_ms for t in traces)
    down = sum(1 for f in feedback if f.rating < 0)
    summary = {
        "app": app, "hours": hours, "traces": len(traces),
        "cost_usd": round(sum(t.cost_usd for t in traces), 4),
        "groundedness_mean": round(sum(grounded) / len(grounded), 3) if grounded else None,
        "p95_latency_ms": latencies[int(0.95 * (len(latencies) - 1))],
        "feedback": len(feedback), "thumbs_down_rate": round(down / len(feedback), 3) if feedback else None,
    }
    alerts = []
    if summary["groundedness_mean"] is not None and summary["groundedness_mean"] < ALERTS["groundedness_min"]:
        alerts.append(f"Groundedness {summary['groundedness_mean']} below {ALERTS['groundedness_min']}")
    if summary["thumbs_down_rate"] is not None and summary["thumbs_down_rate"] > ALERTS["thumbs_down_max"]:
        alerts.append(f"Thumbs-down rate {summary['thumbs_down_rate']} above {ALERTS['thumbs_down_max']}")
    if summary["p95_latency_ms"] > ALERTS["p95_latency_max_ms"]:
        alerts.append(f"p95 latency {summary['p95_latency_ms']} ms above {ALERTS['p95_latency_max_ms']}")
    return summary | {"alerts": alerts}
