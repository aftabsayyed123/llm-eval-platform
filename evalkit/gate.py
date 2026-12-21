"""CI quality gate: fail the build when quality drops.

gates.yml
  min:            absolute floors for the candidate run   (e.g. groundedness: 0.85)
  max:            absolute ceilings                       (e.g. latency_p95: 2000)
  max_regression: largest allowed drop vs the baseline    (e.g. judge_overall: 0.2)
"""
from pathlib import Path

import yaml

from evalkit.compare import compare_runs
from evalkit.store import get_run


def check_gate(session, candidate_id: str, config_path: str | Path, baseline_id: str | None = None) -> list[str]:
    config = yaml.safe_load(Path(config_path).read_text()) or {}
    run = get_run(session, candidate_id)
    if run is None:
        raise ValueError(f"Unknown run id {candidate_id}")
    summary = run.summary
    failures = []

    def value(name):
        entry = summary.get(name)
        return entry.get("mean") if isinstance(entry, dict) else entry

    for name, floor in (config.get("min") or {}).items():
        actual = value(name)
        if actual is None or actual < floor:
            failures.append(f"{name} = {actual} is below the minimum {floor}")
    for name, ceiling in (config.get("max") or {}).items():
        actual = value(name)
        if actual is None or actual > ceiling:
            failures.append(f"{name} = {actual} is above the maximum {ceiling}")
    if summary.get("errors"):
        failures.append(f"{summary['errors']} items raised errors")
    if baseline_id:
        comparison = compare_runs(session, baseline_id, candidate_id)
        for name, allowed in (config.get("max_regression") or {}).items():
            metric = comparison["metrics"].get(name)
            if metric and metric["significant"] and metric["delta"] is not None and -metric["delta"] > allowed:
                failures.append(f"{name} dropped by {-metric['delta']:.3f} (allowed {allowed}, CI {metric['ci']})")
    return failures
