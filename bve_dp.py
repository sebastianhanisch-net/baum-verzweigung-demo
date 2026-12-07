"""Exakte dynamische Programmierung (DP) als Wahrheit: ganzzahlige Bestellungen, optional Fixkosten F je Bestellung.

Zustand: Position z = Bestand + noch nicht eingetroffene Bestellung (bei L = 0 nur der Bestand), dazu die letzte Nachfrage (bei ρ > 0). Rückwärts über die Stufen,
je Stufe alle Bestellungen 0..U. Die DP rechnet über das ganze Gitter, nicht über einen Baum; sie ist der Maßstab für alles, was ein Baum liefert."""

import numpy as np

from bve_scenario import pidx

BIG = 1e12


def _shift(a, s):
    n = a.shape[-1]
    out = np.full_like(a, BIG)
    if s >= n or -s >= n:
        return out
    if s >= 0:
        out[..., s:] = a[..., : n - s]
    else:
        out[..., : n + s] = a[..., -s:]
    return out


class DP:
    """Ergebnis: A = kleinste Position im Gitter, pol[t][Zeile, Position - A] = optimale Bestellung, Q0[x] = Kosten bei Erstbestellung x, V0 = Optimalwert, x0 = Optimum."""


def solve_dp(inst) -> DP:
    T, L, U, Dm, F = inst.T, inst.L, inst.U, inst.Dmax, inst.F
    z0 = inst.y0 + (inst.p0 if L == 1 else 0)
    A = z0 - T * Dm - 2
    B = z0 + (T + 1) * U + 2
    nz = B - A + 1
    zs = np.arange(A, B + 1, dtype=float)
    npv = inst.nprev
    Vnext = np.zeros((npv, nz))
    pol = [None] * T
    Q0 = None
    for t in reversed(range(T)):
        cost = inst.h[t] * np.maximum(zs, 0) + inst.b[t] * np.maximum(-zs, 0)
        pm = inst.pmf[t]
        cv = inst.c[t]
        best = np.full((npv, nz), BIG * 10)
        arg = np.zeros((npv, nz), dtype=int)
        qrow = np.zeros(U + 1)
        if L == 0:
            G = np.zeros((npv, nz))
            for d in range(Dm + 1):
                w = pm[:, d]
                if not w.any():
                    continue
                term = cost + Vnext[pidx(inst, d)]
                G += w[:, None] * _shift(term, d)[None, :]
            for x in range(U + 1):
                cand = np.full((npv, nz), BIG * 10)
                cand[:, : nz - x] = cv * x + (F if x > 0 else 0.0) + G[:, x:]
                better = cand < best - 1e-12
                best = np.where(better, cand, best)
                arg = np.where(better, x, arg)
                if t == 0:
                    qrow[x] = cand[0, int(inst.y0 - A)]
        else:
            for x in range(U + 1):
                H = np.zeros((npv, nz))
                for d in range(Dm + 1):
                    w = pm[:, d]
                    if not w.any():
                        continue
                    vrow = Vnext[pidx(inst, d)]
                    term = _shift(cost, d) + _shift(vrow, d - x)
                    H += w[:, None] * term[None, :]
                cand = cv * x + (F if x > 0 else 0.0) + H
                better = cand < best - 1e-12
                best = np.where(better, cand, best)
                arg = np.where(better, x, arg)
                if t == 0:
                    qrow[x] = cand[0, int(z0 - A)]
        pol[t] = arg
        Vnext = best
        if t == 0:
            Q0 = qrow
    d = DP()
    d.A, d.nz, d.pol, d.Q0, d.z0 = A, nz, pol, Q0, z0
    d.V0 = float(Q0.min())
    d.x0 = int(np.argmin(Q0))
    return d


def sim_dp(inst, dp, dem):
    """Kosten der exakten Politik auf den Nachfragepfaden dem (N, T), vektorisiert."""
    N = len(dem)
    T, L = inst.T, inst.L
    y = np.full(N, float(inst.y0))
    p = np.full(N, float(inst.p0))
    dprev = np.full(N, inst.d0)
    tot = np.zeros(N)
    for t in range(T):
        s = y if L == 0 else y + p
        iz = np.rint(s).astype(int) - dp.A
        assert iz.min() >= 0 and iz.max() < dp.nz
        rows = np.zeros(N, dtype=int) if inst.rho == 0 else dprev
        x = dp.pol[t][rows, iz].astype(float)
        arr = x if L == 0 else p
        d = dem[:, t].astype(float)
        ye = y + arr - d
        tot += inst.c[t] * x + (inst.F * (x > 0)) + inst.h[t] * np.maximum(ye, 0) + inst.b[t] * np.maximum(-ye, 0)
        y, p, dprev = ye, x, dem[:, t]
    return tot


def q_interp(dp, x) -> float:
    """Kosten Q(x) der ersten Stufe bei Erstbestellung x (zwischen ganzen Zahlen linear: LP-Bestellungen sind nicht immer ganzzahlig)."""
    return float(np.interp(x, np.arange(len(dp.Q0)), dp.Q0))
