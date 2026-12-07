"""Kleine Statistik ohne scipy: Mittel mit Standardfehler und Rangkorrelation nach Spearman (mittlere Ränge bei Gleichständen)."""

import math

import numpy as np


def mean_se(x) -> tuple[float, float]:
    """Mittel und Standardfehler des Mittels (ddof = 1); bei einem Wert ist der Standardfehler nan."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), float("nan")
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))


def ranks(x) -> np.ndarray:
    """Ränge 1..n, bei Gleichständen der mittlere Rang."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return r


def spearman(a, b) -> float:
    """Rangkorrelation; nan, wenn eine der beiden Größen keine Streuung hat (dann ist sie nicht bestimmbar)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 2 or np.ptp(a) < 1e-12 or np.ptp(b) < 1e-12:
        return float("nan")
    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = math.sqrt(float((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / den) if den > 0 else float("nan")
