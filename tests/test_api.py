import pytest
from fastapi.testclient import TestClient

KEY = {"X-API-Key": "k"}
CONTEXT = ["Refunds go back to the original payment method within 5-7 business days."]


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("EVALKIT_API_KEY", "k")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'api.sqlite'}")
    from evalkit.api import app
    with TestClient(app) as c:
        yield c


def trace(i, output, latency=300.0):
    return {"id": f"trace-{i:04d}", "app": "supportpilot", "name": "rag_answer", "model": "gpt-4o-mini",
            "input": "When do I get my refund?", "output": output, "context": CONTEXT, "latency_ms": latency,
            "input_tokens": 100, "output_tokens": 30, "cost_usd": 0.0001}


def test_ingest_scores_online_and_is_idempotent(client):
    good = client.post("/traces", json=trace(1, "Refunds go back to the original payment method within 5-7 business days."), headers=KEY)
    assert good.status_code == 201 and good.json()["online_scores"]["groundedness"] == 1.0
    again = client.post("/traces", json=trace(1, "different"), headers=KEY)
    assert again.json()["duplicate"] is True
    assert client.post("/traces", json=trace(2, "x")).status_code == 401


def test_metrics_endpoint_for_prometheus(client):
    client.post("/traces", json=trace(3, "Refunds take 5-7 business days."), headers=KEY)
    text = client.get("/metrics").text
    assert 'llm_requests_total{app="supportpilot",model="gpt-4o-mini"}' in text
    assert "llm_latency_seconds_bucket" in text and "llm_cost_usd_total" in text


def test_monitor_raises_alerts(client):
    for i in range(10):
        output = "We guarantee a free iPhone for everyone." if i < 6 else CONTEXT[0]
        client.post("/traces", json=trace(100 + i, output, latency=5000 if i == 9 else 300), headers=KEY)
    for i in range(4):
        client.post("/feedback", json={"trace_id": f"trace-{100 + i:04d}", "rating": -1}, headers=KEY)
    summary = client.get("/monitor/supportpilot", headers=KEY).json()
    assert summary["traces"] == 10 and summary["thumbs_down_rate"] == 1.0
    alerts = " ".join(summary["alerts"])
    assert "Groundedness" in alerts and "Thumbs-down" in alerts


def test_feedback_needs_a_real_trace(client):
    assert client.post("/feedback", json={"trace_id": "missing-trace", "rating": 1}, headers=KEY).status_code == 404
    assert client.post("/feedback", json={"trace_id": "trace-0001", "rating": 5}, headers=KEY).status_code == 422


def test_harvest_turns_bad_answers_into_test_cases(client, tmp_path):
    from evalkit.api import app
    from evalkit.datasets import load_dataset
    from evalkit.feedback import harvest
    client.post("/traces", json=trace(200, "Wrong answer."), headers=KEY)
    client.post("/feedback", json={"trace_id": "trace-0200", "rating": -1, "comment": "wrong"}, headers=KEY)
    client.post("/feedback", json={"trace_id": "trace-0200", "rating": -1}, headers=KEY)
    out = tmp_path / "candidates.jsonl"
    with app.state.sessionmaker() as session:
        assert harvest(session, str(out)) == 1
        assert harvest(session, str(out)) == 0          # already harvested
    item = load_dataset(out).items[0]
    assert item.input == "When do I get my refund?" and "needs-reference" in item.tags
