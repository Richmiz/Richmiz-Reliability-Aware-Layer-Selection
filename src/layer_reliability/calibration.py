"""Source-only temperature scaling and binary probability evaluation metrics."""

from __future__ import annotations

import math
from typing import Sequence


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def sample_nll(label: int, logit: float, temperature: float = 1.0) -> float:
    """Numerically stable binary negative log-likelihood for one sample."""
    z = logit / temperature
    return max(z, 0.0) - label * z + math.log1p(math.exp(-abs(z)))


def binary_nll(labels: Sequence[int], logits: Sequence[float], temperature: float = 1.0) -> float:
    """Mean binary negative log-likelihood (log loss)."""
    if len(labels) != len(logits) or not labels:
        raise ValueError("labels and logits must be non-empty and of equal length.")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and positive; got {temperature!r}")
    return sum(sample_nll(y, x, temperature) for y, x in zip(labels, logits)) / len(labels)


def fit_temperature(
    labels: Sequence[int],
    logits: Sequence[float],
    min_temp: float = 0.05,
    max_temp: float = 20.0,
    iterations: int = 80,
) -> float:
    """Fit a single positive temperature T > 0 minimizing binary NLL.

    Uses golden-section search in log(T) space over [min_temp, max_temp], which
    is deterministic, derivative-free, and immune to L-BFGS step-size issues.
    """
    if len(labels) != len(logits) or not labels:
        raise ValueError("Calibration labels and logits must be non-empty and equal length.")

    lo = math.log(min_temp)
    hi = math.log(max_temp)
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0

    c = hi - inv_phi * (hi - lo)
    d = lo + inv_phi * (hi - lo)
    fc = binary_nll(labels, logits, math.exp(c))
    fd = binary_nll(labels, logits, math.exp(d))

    for _ in range(iterations):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - inv_phi * (hi - lo)
            fc = binary_nll(labels, logits, math.exp(c))
        else:
            lo, c, fc = c, d, fd
            d = lo + inv_phi * (hi - lo)
            fd = binary_nll(labels, logits, math.exp(d))

    best_log_t = 0.5 * (lo + hi)
    return float(math.exp(best_log_t))


def binary_auroc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    """Exact rank-based binary AUROC."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def binary_ece(labels: Sequence[int], probs: Sequence[float], n_bins: int = 10) -> float:
    """Equal-width Expected Calibration Error (ECE)."""
    n = len(labels)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        indices = [
            i for i, p in enumerate(probs)
            if ((p >= lo and p <= hi) if b == n_bins - 1 else (p >= lo and p < hi))
        ]
        if not indices:
            continue
        avg_conf = sum(probs[i] for i in indices) / len(indices)
        avg_acc = sum(labels[i] for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(avg_acc - avg_conf)
    return ece


def binary_metrics(
    labels: Sequence[int],
    logits: Sequence[float],
    temperature: float = 1.0,
) -> dict[str, float | int | None]:
    """Compute NLL, Brier score, AUROC, ECE, and mean probability at temperature T."""
    scaled = [x / temperature for x in logits]
    probs = [_sigmoid(z) for z in scaled]
    nll = binary_nll(labels, logits, temperature)
    brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(labels)
    auroc = binary_auroc(labels, scaled)
    ece = binary_ece(labels, probs, n_bins=10)
    return {
        "nll": nll,
        "brier": brier,
        "auroc": auroc,
        "ece": ece,
        "n": len(labels),
    }
