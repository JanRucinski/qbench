"""Classification metrics, bootstrap confidence intervals and McNemar's test.

Implemented with numpy only, so the definitions used in the thesis are explicit.
An unparseable answer (pred is None) is always counted as an error: it is a false
negative for the gold class and a false positive for no class.
"""

from __future__ import annotations

from math import comb

import numpy as np

INVALID = -1


def _arr(pred: list[int | None]) -> np.ndarray:
    return np.array([INVALID if p is None else p for p in pred], dtype=int)


def per_class(gold: np.ndarray, pred: np.ndarray, k: int) -> list[dict]:
    out = []
    for c in range(k):
        tp = int(np.sum((pred == c) & (gold == c)))
        fp = int(np.sum((pred == c) & (gold != c)))
        fn = int(np.sum((pred != c) & (gold == c)))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        out.append({"precision": p, "recall": r, "f1": f, "support": int(np.sum(gold == c))})
    return out


def _scores(gold: np.ndarray, pred: np.ndarray, k: int, primary: str, labels: list[str]) -> dict:
    pc = per_class(gold, pred, k)
    support = np.array([c["support"] for c in pc], dtype=float)
    f1 = np.array([c["f1"] for c in pc])
    s = {
        "accuracy": float(np.mean(gold == pred)) if len(gold) else 0.0,
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(np.sum(f1 * support) / support.sum()) if support.sum() else 0.0,
    }
    s["primary"] = resolve_primary(s, pc, primary, labels)
    return s


def resolve_primary(scores: dict, pc: list[dict], primary: str, labels: list[str]) -> float:
    if primary.startswith("f1:"):
        return float(pc[labels.index(primary[3:])]["f1"])
    return float(scores[primary])


def confusion(gold: np.ndarray, pred: np.ndarray, k: int) -> list[list[int]]:
    """k x (k+1) matrix; the last column counts invalid (unparseable) answers."""
    m = np.zeros((k, k + 1), dtype=int)
    for g, p in zip(gold, pred):
        m[g, k if p == INVALID else p] += 1
    return m.tolist()


def compute_metrics(gold: list[int], pred: list[int | None], labels: list[str],
                    primary: str = "macro_f1", n_boot: int = 1000, seed: int = 0) -> dict:
    k = len(labels)
    g, p = np.array(gold, dtype=int), _arr(pred)
    res = _scores(g, p, k, primary, labels)
    res["primary_metric"] = primary
    res["invalid_rate"] = float(np.mean(p == INVALID)) if len(p) else 0.0
    res["n"] = int(len(g))
    res["per_class"] = {lab: v for lab, v in zip(labels, per_class(g, p, k))}
    res["confusion"] = confusion(g, p, k)
    res["confusion_labels"] = labels + ["<invalid>"]
    if n_boot and len(g):
        rng = np.random.default_rng(seed)
        boot = {"accuracy": [], "macro_f1": [], "primary": []}
        for _ in range(n_boot):
            idx = rng.integers(0, len(g), len(g))
            s = _scores(g[idx], p[idx], k, primary, labels)
            for key in boot:
                boot[key].append(s[key])
        res["ci95"] = {key: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                       for key, v in boot.items()}
    return res


def mcnemar_exact(correct_a: list[bool], correct_b: list[bool]) -> dict:
    """Exact (binomial) McNemar test on paired per-example correctness."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01 = int(np.sum(a & ~b))  # only A correct
    n10 = int(np.sum(~a & b))  # only B correct
    n = n01 + n10
    if n == 0:
        return {"only_a": 0, "only_b": 0, "p_value": 1.0}
    m = min(n01, n10)
    p = 2 * sum(comb(n, i) for i in range(m + 1)) / 2**n
    return {"only_a": n01, "only_b": n10, "p_value": float(min(1.0, p))}


def latency_stats(lat: list[float]) -> dict:
    if not lat:
        return {}
    a = np.asarray(lat)
    return {
        "latency_mean_s": float(a.mean()),
        "latency_median_s": float(np.median(a)),
        "latency_p95_s": float(np.percentile(a, 95)),
        "latency_std_s": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
    }
