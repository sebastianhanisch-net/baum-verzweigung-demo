"""Gemeinsame Fixtures: die Mini-Instanzen, an denen jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bve_scenario import Inst  # noqa: E402


def make_tiny(T, werte, probs, c, h, b, U, F=0.0, L=0, y0=0):
    """Winzige Instanz ohne Generator: Nachfrage je Stufe aus `werte` mit `probs` (stufenweise unabhängig), konstante Preise und Kosten."""
    inst = Inst()
    inst.T, inst.L, inst.U, inst.F, inst.rho = T, L, U, float(F), 0.0
    inst.Dmax = int(max(werte))
    inst.nprev = 1
    inst.y0, inst.p0, inst.d0 = y0, 0, 0
    pm = np.zeros((1, inst.Dmax + 1))
    for v, p in zip(werte, probs):
        pm[0, v] = p
    inst.pmf = [pm.copy() for _ in range(T)]
    inst.cdf = []
    for w in inst.pmf:
        cs = np.cumsum(w, axis=1)
        cs[:, -1] = 1.0
        inst.cdf.append(cs)
    inst.c = np.full(T, float(c))
    inst.h = np.full(T, float(h))
    inst.b = np.full(T, float(b))
    return inst


@pytest.fixture
def winz():
    """Winzbestand aus dem Handbeispiel: T = 2, Nachfrage 0 oder 2 mit je 1/2, c = 1/10, h = 1, b = 3, Bestellungen 0..4."""
    return make_tiny(2, (0, 2), (0.5, 0.5), 0.1, 1.0, 3.0, 4)


@pytest.fixture
def fix_winz():
    """Fixkosten-Gegenfall aus dem Handbeispiel: T = 2, Nachfrage 0 (3/4) oder 2 (1/4), c = 1/10, h = 1/2, b = 4, Fixkosten 1, Bestellungen 0..4."""
    return make_tiny(2, (0, 2), (0.75, 0.25), 0.1, 0.5, 4.0, 4, F=1.0)
