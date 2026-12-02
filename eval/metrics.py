"""Métriques d'évaluation (cours séance 8)."""
import random


def recall_at_k(retrieved: list[str], gold: list[str], k: int = 5) -> float | None:
    """Part des fiches attendues retrouvées dans les k premières (None si pas de fiche attendue)."""
    if not gold:
        return None
    top = list(dict.fromkeys(retrieved))[:k]
    return len(set(top) & set(gold)) / len(gold)


def mrr(retrieved: list[str], gold: list[str]) -> float | None:
    """1 / rang de la première bonne fiche (0 si absente)."""
    if not gold:
        return None
    for rank, doc in enumerate(dict.fromkeys(retrieved), start=1):
        if doc in gold:
            return 1.0 / rank
    return 0.0


def verdict_score(verdict: dict | None) -> float | None:
    if not verdict:
        return None
    return {"yes": 1.0, "partially": 0.5, "no": 0.0}[verdict["correct"]]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def paired_bootstrap(a: list[float], b: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Différence moyenne b - a et intervalle de confiance à 95 % (bootstrap apparié sur les mêmes questions)."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        sample = [rng.choice(pairs) for _ in pairs]
        diffs.append(sum(y - x for x, y in sample) / len(sample))
    diffs.sort()
    return (sum(y - x for x, y in pairs) / len(pairs), diffs[int(0.025 * n)], diffs[int(0.975 * n)])
