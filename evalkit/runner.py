"""Run a dataset through a target, score every item, store everything, summarise with confidence intervals."""
import os
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor

from evalkit.datasets import Dataset, Item
from evalkit.judge import JUDGE_VERSION, judge
from evalkit.llm import llm_mode
from evalkit.metrics import groundedness, keyword_recall, token_f1
from evalkit.stats import bootstrap_ci, mean
from evalkit.store import Result, Run

METRICS = ["f1", "keyword_recall", "groundedness", "judge_correctness", "judge_groundedness",
           "judge_helpfulness", "judge_overall", "latency_ms", "cost_usd"]


def git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def score_item(item: Item, target) -> dict:
    try:
        response = target(item)
    except Exception as error:                     # one broken item must not stop the run
        return {"item_id": item.id, "output": "", "metrics": {}, "error": f"{type(error).__name__}: {error}"[:300]}
    output = response["output"]
    grounded = groundedness(output, item.context)
    verdict = judge(item.input, output, item.reference, item.context, item.expected_behaviour)
    metrics = {
        "f1": token_f1(output, item.reference) if item.reference else None,
        "keyword_recall": keyword_recall(output, item.expected_keywords),
        "groundedness": grounded["score"] if grounded else None,
        "unsupported": grounded["unsupported"] if grounded else [],
        "judge_correctness": verdict.correctness if verdict else None,
        "judge_groundedness": verdict.groundedness if verdict else None,
        "judge_helpfulness": verdict.helpfulness if verdict else None,
        "judge_overall": verdict.overall if verdict else None,
        "judge_reason": verdict.reason if verdict else "judge output invalid",
        "latency_ms": response.get("latency_ms"),
        "cost_usd": response.get("cost_usd"),
    }
    return {"item_id": item.id, "output": output, "metrics": metrics, "error": None}


def summarise(rows: list[dict]) -> dict:
    summary = {"items": len(rows), "errors": sum(1 for r in rows if r["error"])}
    for name in METRICS:
        values = [r["metrics"].get(name) for r in rows if not r["error"]]
        summary[name] = {"mean": mean(values), "ci95": bootstrap_ci([v for v in values if v is not None])}
    latencies = sorted(v for r in rows if not r["error"] for v in [r["metrics"].get("latency_ms")] if v is not None)
    summary["latency_p95"] = latencies[int(0.95 * (len(latencies) - 1))] if latencies else None
    return summary


def run_eval(session, dataset: Dataset, target_name: str, target, workers: int = 4) -> Run:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda item: score_item(item, target), dataset.items))
    run = Run(id=str(uuid.uuid4()), dataset=dataset.name, dataset_version=dataset.version, target=target_name,
              judge=f"{JUDGE_VERSION}/{os.getenv('JUDGE_MODEL', 'gpt-4o') if llm_mode() == 'openai' else 'fake'}",
              git_sha=git_sha(), summary=summarise(rows))
    session.add(run)
    session.add_all(Result(run_id=run.id, **row) for row in rows)
    session.commit()
    return run
