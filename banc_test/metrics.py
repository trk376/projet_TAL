"""Statistiques du banc : aucune dépendance autre que la bibliothèque standard."""
from __future__ import annotations

import math
import random
import re
from collections import Counter
from typing import Callable, Iterable, Sequence


# --------------------------------------------------------------------------- #
# Intervalles de confiance
# --------------------------------------------------------------------------- #
def _quantile_pair(means: list[float], confidence: float) -> tuple[float, float]:
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    lo = means[max(0, int(math.floor(alpha * len(means))))]
    hi = means[min(len(means) - 1, int(math.ceil((1.0 - alpha) * len(means))) - 1)]
    return (lo, hi)


def bootstrap_ci(values: Iterable[float], *, seed: int = 20260314, confidence: float = 0.95,
                 replicates: int = 1000) -> tuple[float, float]:
    xs = [float(v) for v in values]
    if not xs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = [sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(replicates)]
    return _quantile_pair(means, confidence)


def bootstrap_ci_clustered(groups: dict[str, Iterable[float]], *, seed: int = 20260314,
                           confidence: float = 0.95, replicates: int = 1000) -> tuple[float, float]:
    """IC par rééchantillonnage des unités primaires (tickets), pas des lignes.

    Les lignes d'un même ticket (répétitions, températures, max_iter) sont corrélées :
    les rééchantillonner une à une donne des intervalles beaucoup trop étroits.
    """
    clusters = [[float(v) for v in vals] for vals in groups.values()]
    clusters = [c for c in clusters if c]
    if not clusters:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = []
    for _ in range(replicates):
        total = count = 0.0
        for _ in range(len(clusters)):
            c = rng.choice(clusters)
            total += sum(c)
            count += len(c)
        means.append(total / count if count else 0.0)
    return _quantile_pair(means, confidence)


def bootstrap_statistic(n: int, statistic: Callable[[list[int]], float], *, seed: int = 20260314,
                        confidence: float = 0.95, replicates: int = 1000) -> tuple[float, float]:
    """IC d'une statistique quelconque calculée sur un sous-ensemble d'indices (cas)."""
    if n == 0:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    values = []
    for _ in range(replicates):
        sample = [rng.randrange(n) for _ in range(n)]
        value = statistic(sample)
        if value == value:  # ignore NaN
            values.append(value)
    if not values:
        return (float("nan"), float("nan"))
    return _quantile_pair(values, confidence)


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """IC de Wilson d'une proportion (préférable au bootstrap pour de petits effectifs)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


# --------------------------------------------------------------------------- #
# Descripteurs
# --------------------------------------------------------------------------- #
def percentiles(values: Iterable[float]) -> dict[str, float]:
    xs = sorted(float(v) for v in values)
    if not xs:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0}

    def pct(p: float) -> float:
        pos = (len(xs) - 1) * p
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        if lo == hi:
            return xs[lo]
        return xs[lo] * (hi - pos) + xs[hi] * (pos - lo)

    return {"p50": pct(0.50), "p95": pct(0.95), "p99": pct(0.99)}


def mean(values: Iterable[float]) -> float:
    xs = [float(v) for v in values]
    return sum(xs) / len(xs) if xs else float("nan")


def safe_div(a: float, b: float) -> float:
    return a / b if b else float("nan")


# --------------------------------------------------------------------------- #
# Classification / accord
# --------------------------------------------------------------------------- #
def auc(positives: Sequence[float], negatives: Sequence[float]) -> float:
    """AUC ROC = P(score positif > score négatif) (Mann-Whitney, ex aequo = 0,5)."""
    pos = [float(x) for x in positives if x is not None and x == x]
    neg = [float(x) for x in negatives if x is not None and x == x]
    if not pos or not neg:
        return float("nan")
    ranked = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum = 0.0
    i = 0
    while i < len(ranked):
        j = i
        while j + 1 < len(ranked) and ranked[j + 1][0] == ranked[i][0]:
            j += 1
        avg_rank = (i + j) / 2 + 1
        rank_sum += avg_rank * sum(1 for k in range(i, j + 1) if ranked[k][1] == 1)
        i = j + 1
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return float("nan")
    n = len(pairs)
    observed = sum(x == y for x, y in pairs) / n
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    expected = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else float("nan")
    return (observed - expected) / (1 - expected)


def mcnemar_exact(b: int, c: int) -> float:
    """p-valeur bilatérale exacte : b = succès→échec, c = échec→succès (paires discordantes)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def binary_metrics(tp: int, fp: int, tn: int, fn: int) -> dict[str, float]:
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    def fbeta(beta: float) -> float:
        if not (precision == precision and recall == recall) or precision + recall == 0:
            return 0.0
        b2 = beta * beta
        return (1 + b2) * precision * recall / (b2 * precision + recall)
    return {
        "precision": precision, "rappel": recall,
        "specificite": safe_div(tn, tn + fp), "fpr": safe_div(fp, fp + tn),
        "f1": fbeta(1.0), "f05": fbeta(0.5),
        "exactitude": safe_div(tp + tn, tp + fp + tn + fn),
    }


# --------------------------------------------------------------------------- #
# Similarité textuelle sans modèle
# --------------------------------------------------------------------------- #
_TOKEN = re.compile(r"\w+", re.UNICODE)


def _toks(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text or "")]


def rouge_l_f1(candidate: str, reference: str) -> float:
    a, b = _toks(candidate), _toks(reference)
    if not a or not b:
        return 0.0
    if len(a) * len(b) > 4_000_000:  # garde-fou mémoire
        a, b = a[:2000], b[:2000]
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, start=1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)


def cosine(u: Sequence[float], v: Sequence[float]) -> float:
    num = sum(x * y for x, y in zip(u, v))
    nu = math.sqrt(sum(x * x for x in u))
    nv = math.sqrt(sum(y * y for y in v))
    return num / (nu * nv) if nu and nv else 0.0
