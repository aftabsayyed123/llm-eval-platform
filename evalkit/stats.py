"""Small, dependency-free statistics. Bootstrap confidence intervals tell you whether a difference between
two runs is real or just noise from a small dataset."""
import math
import random


def mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def bootstrap_ci(values: list[float], iterations: int = 2000, seed: int = 7) -> tuple[float, float] | None:
    values = [v for v in values if v is not None]
    if len(values) < 2:
        return None
    rng = random.Random(seed)                      # fixed seed: the same data gives the same interval
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(iterations))
    return round(means[int(0.025 * iterations)], 4), round(means[int(0.975 * iterations) - 1], 4)


def paired_bootstrap(a: list[float], b: list[float], iterations: int = 2000, seed: int = 7) -> dict:
    """Difference b - a on the same items. If the 95% interval excludes 0, the change is significant."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 2:
        return {"delta": None, "ci": None, "significant": False}
    diffs = [y - x for x, y in pairs]
    ci = bootstrap_ci(diffs, iterations, seed)
    return {"delta": mean(diffs), "ci": ci, "significant": ci is not None and (ci[0] > 0 or ci[1] < 0)}


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            result[order[k]] = (i + j) / 2 + 1          # ties share the average rank
        i = j + 1
    return result


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return round(cov / (sx * sy), 4) if sx and sy else None


def weighted_kappa(x: list[int], y: list[int], categories: list[int]) -> float | None:
    """Quadratic-weighted Cohen's kappa: agreement between two raters beyond chance, where being off by
    2 points is punished more than being off by 1. 1 = perfect, 0 = chance level."""
    if not x:
        return None
    k = len(categories)
    index = {c: i for i, c in enumerate(categories)}
    observed = [[0.0] * k for _ in range(k)]
    for a, b in zip(x, y):
        observed[index[a]][index[b]] += 1
    n = len(x)
    row = [sum(r) for r in observed]
    col = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    weight = lambda i, j: ((i - j) ** 2) / ((k - 1) ** 2)
    obs = sum(weight(i, j) * observed[i][j] for i in range(k) for j in range(k)) / n
    exp = sum(weight(i, j) * row[i] * col[j] for i in range(k) for j in range(k)) / (n * n)
    return round(1 - obs / exp, 4) if exp else None
