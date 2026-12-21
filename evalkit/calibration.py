"""Is the judge trustworthy? Compare its scores with human scores on the same answers."""
import json
from pathlib import Path

from evalkit.judge import judge
from evalkit.stats import spearman, weighted_kappa

TRUST_KAPPA = 0.6


def calibrate(labels_path: str | Path, criterion: str = "correctness") -> dict:
    rows = [json.loads(line) for line in Path(labels_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    human, machine, disagreements = [], [], []
    for row in rows:
        verdict = judge(row["input"], row["answer"], row.get("reference"), row.get("context", []))
        if verdict is None:
            continue
        score = getattr(verdict, criterion)
        human.append(row["human_score"])
        machine.append(score)
        if abs(score - row["human_score"]) >= 2:
            disagreements.append({"id": row["id"], "human": row["human_score"], "judge": score, "reason": verdict.reason})
    n = len(human)
    exact = sum(h == m for h, m in zip(human, machine)) / n if n else 0
    within_one = sum(abs(h - m) <= 1 for h, m in zip(human, machine)) / n if n else 0
    kappa = weighted_kappa(human, machine, [1, 2, 3, 4, 5])
    bias = round(sum(m - h for h, m in zip(human, machine)) / n, 3) if n else None
    return {
        "criterion": criterion, "n": n, "exact_agreement": round(exact, 3), "within_one": round(within_one, 3),
        "weighted_kappa": kappa, "spearman": spearman(human, machine), "mean_bias": bias,
        "trustworthy": kappa is not None and kappa >= TRUST_KAPPA,
        "disagreements": disagreements,
    }
