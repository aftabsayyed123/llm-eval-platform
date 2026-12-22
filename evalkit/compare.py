"""Compare two runs on the same dataset item by item."""
from evalkit.stats import paired_bootstrap
from evalkit.store import get_run, results_for

COMPARE_METRICS = ["f1", "groundedness", "judge_overall", "judge_groundedness", "latency_ms", "cost_usd"]
LOWER_IS_BETTER = {"latency_ms", "cost_usd"}


def compare_runs(session, baseline_id: str, candidate_id: str, key: str = "judge_overall") -> dict:
    baseline, candidate = get_run(session, baseline_id), get_run(session, candidate_id)
    if baseline is None or candidate is None:
        raise ValueError("Unknown run id")
    if baseline.dataset_version != candidate.dataset_version:
        raise ValueError("Runs used different dataset versions; the comparison would not be fair. "
                         "Run the baseline again on the current dataset, then compare.")
    a = {r.item_id: r for r in results_for(session, baseline_id)}
    b = {r.item_id: r for r in results_for(session, candidate_id)}
    shared = [i for i in a if i in b]

    metrics = {}
    for name in COMPARE_METRICS:
        result = paired_bootstrap([a[i].metrics.get(name) for i in shared], [b[i].metrics.get(name) for i in shared])
        better = None
        if result["significant"]:
            better = (result["delta"] < 0) if name in LOWER_IS_BETTER else (result["delta"] > 0)
        metrics[name] = result | {"candidate_better": better}

    wins = ties = losses = 0
    regressions = []
    for i in shared:
        x, y = a[i].metrics.get(key), b[i].metrics.get(key)
        if x is None or y is None:
            continue
        if y > x:
            wins += 1
        elif y < x:
            losses += 1
            regressions.append({"item_id": i, "baseline": x, "candidate": y, "output": b[i].output[:300],
                                "unsupported": b[i].metrics.get("unsupported", [])})
        else:
            ties += 1
    regressions.sort(key=lambda r: r["candidate"] - r["baseline"])
    return {"baseline": baseline_id, "candidate": candidate_id, "baseline_target": baseline.target,
            "candidate_target": candidate.target, "items": len(shared), "metrics": metrics,
            "win_tie_loss": {"wins": wins, "ties": ties, "losses": losses, "on": key}, "regressions": regressions}
