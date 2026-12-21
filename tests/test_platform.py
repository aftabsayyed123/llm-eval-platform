import json

import httpx
import pytest

from evalkit.calibration import calibrate
from evalkit.compare import compare_runs
from evalkit.datasets import Dataset, Item, load_dataset
from evalkit.exporters import export_langfuse
from evalkit.gate import check_gate
from evalkit.judge import parse_verdict
from evalkit.report import comparison_html
from evalkit.runner import run_eval
from evalkit.store import Trace
from evalkit.targets import demo_chatty, demo_extractive

DATASET = "datasets/support_qa.jsonl"


def test_dataset_loads_with_a_content_version(tmp_path):
    data = load_dataset(DATASET)
    assert len(data.items) == 24 and len(data.version) == 12
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "a", "input": "x"}\n{"id": "a", "input": "y"}\n')
    with pytest.raises(ValueError, match="duplicate id"):
        load_dataset(bad)


def test_judge_output_is_validated():
    assert parse_verdict('{"correctness": 5, "groundedness": 4, "helpfulness": 5, "reason": "ok"}').overall == 4.667
    assert parse_verdict('{"correctness": 9, "groundedness": 4, "helpfulness": 5}') is None
    assert parse_verdict("great answer!") is None


def test_hallucinating_model_loses_and_fails_the_gate(session, tmp_path):
    data = load_dataset(DATASET)
    good = run_eval(session, data, "demo-extractive", demo_extractive)
    bad = run_eval(session, data, "demo-chatty", demo_chatty)
    comparison = compare_runs(session, good.id, bad.id)
    assert comparison["metrics"]["groundedness"]["candidate_better"] is False
    assert comparison["metrics"]["latency_ms"]["candidate_better"] is False
    assert comparison["regressions"] and comparison["regressions"][0]["unsupported"]
    assert check_gate(session, good.id, "gates.yml", baseline_id=good.id) == []
    failures = check_gate(session, bad.id, "gates.yml", baseline_id=good.id)
    assert any("groundedness" in f for f in failures)


def test_a_crashing_item_is_recorded_not_fatal(session):
    def flaky(item):
        if item.id == "b":
            raise TimeoutError("slow")
        return demo_extractive(item)
    data = Dataset(name="t", version="v", items=[Item(id="a", input="refund?", context=["Refunds take 5 days."]),
                                                 Item(id="b", input="x")])
    run = run_eval(session, data, "flaky", flaky)
    assert run.summary["errors"] == 1 and run.summary["items"] == 2


def test_comparing_different_dataset_versions_is_refused(session):
    a = run_eval(session, Dataset(name="t", version="v1", items=[Item(id="a", input="q")]), "x", demo_extractive)
    b = run_eval(session, Dataset(name="t", version="v2", items=[Item(id="a", input="q")]), "x", demo_extractive)
    with pytest.raises(ValueError, match="dataset versions"):
        compare_runs(session, a.id, b.id)


def test_calibration_report():
    report = calibrate("datasets/judge_labels.jsonl")
    assert report["n"] == 30
    assert report["weighted_kappa"] > 0.6 and report["trustworthy"] is True
    assert report["disagreements"]            # the lexical judge misses invented extras: shown, not hidden


def test_report_escapes_model_output(session):
    evil = Item(id="x", input="refund?", reference="Refunds take 5 days.", context=["Refunds take 5 days."])
    data = Dataset(name="t", version="v", items=[evil, Item(id="y", input="q", context=["c"])])
    a = run_eval(session, data, "good", demo_extractive)
    b = run_eval(session, data, "evil", lambda item: {"output": "<script>alert(1)</script>", "latency_ms": 1, "cost_usd": 0})
    html = comparison_html(compare_runs(session, a.id, b.id), a.summary, b.summary)
    assert "<script>alert" not in html and "&lt;script&gt;" in html


def test_langfuse_export(monkeypatch):
    from datetime import datetime, timezone
    monkeypatch.setenv("LANGFUSE_HOST", "https://lf.example")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    sent = {}

    def handler(request):
        sent["path"] = request.url.path
        sent["body"] = json.loads(request.content)
        return httpx.Response(207, json={})
    trace = Trace(id="t1234567", app="a", name="n", model="m", prompt_version="v", input="i", output="o", context=[],
                  latency_ms=1, input_tokens=1, output_tokens=1, cost_usd=0, online_scores={},
                  created_at=datetime.now(timezone.utc))
    assert export_langfuse(trace, httpx.Client(transport=httpx.MockTransport(handler))) is True
    assert sent["path"] == "/api/public/ingestion"
    assert [e["type"] for e in sent["body"]["batch"]] == ["trace-create", "generation-create"]
    assert export_langfuse(trace, httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))) is False
