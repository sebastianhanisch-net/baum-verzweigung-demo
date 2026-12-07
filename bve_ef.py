"""Erweiterte Form (EF) eines Szenariobaums als ein LP (mit Fixkosten je Bestellung als MIP), gelöst mit `highspy` (HiGHS, `threads = 1`).

Je Entscheidungsknoten eine Bestellung x_n in [0, U], je Nicht-Wurzel-Knoten Bestand und Rückstand (nicht negativ); die Bilanz y_n = y_Eltern + Zugang − d_n
koppelt sie (Zugang: bei L = 0 die Bestellung des Elternknotens, bei L = 1 die des Großelternknotens, an der Wurzel die offene Bestellung p). Das Ziel ist der
wahrscheinlichkeitsgewichtete Kostenerwartungswert über alle Knoten. Nichtantizipativität ergibt sich aus dem Baum selbst: Knoten mit gleichem Elternknoten
teilen dessen Entscheidung. Beim Fächer (jeder Pfad eine eigene Kette) kennen die Entscheidungen hinter dem ersten Knoten den ganzen Pfad."""

import time
from dataclasses import dataclass

import numpy as np

import highspy

INF = highspy.kHighsInf


@dataclass
class TreeSolution:
    """Optimalwert z, Wurzelbestellung x0, Bestellung xn und Bestand yn je Knoten (nan wo keine Entscheidung), Spalten, Simplex-Iterationen, LP-Zeit in s."""

    z: float
    x0: float
    xn: np.ndarray
    yn: np.ndarray
    cols: int
    iterations: int
    seconds: float


def _csc(rows, cols, vals, shape):
    """Spaltenweise (CSC) aus Koordinatenlisten; doppelte Einträge gibt es in der EF nicht."""
    r = np.concatenate(rows).astype(np.int64)
    c = np.concatenate(cols).astype(np.int64)
    v = np.concatenate(vals).astype(np.float64)
    order = np.lexsort((r, c))
    r, c, v = r[order], c[order], v[order]
    start = np.zeros(shape[1] + 1, dtype=np.int32)
    np.add.at(start, c + 1, 1)
    return np.cumsum(start).astype(np.int32), r.astype(np.int32), v


def solve_lp(c, start, index, value, nrow, rlo, rhi, clo, chi, integer=None):
    """Ein LP oder MIP. Der Status wird geprüft: nur „optimal“ gilt (MIP mit relativer und absoluter Lücke 1e-9). Rückgabe (Zielwert, x, Iterationen, Sekunden)."""
    lp = highspy.HighsLp()
    lp.num_col_ = len(c)
    lp.num_row_ = nrow
    lp.col_cost_ = np.asarray(c, dtype=float)
    lp.col_lower_ = np.asarray(clo, dtype=float)
    lp.col_upper_ = np.asarray(chi, dtype=float)
    lp.row_lower_ = np.asarray(rlo, dtype=float)
    lp.row_upper_ = np.asarray(rhi, dtype=float)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = start
    lp.a_matrix_.index_ = index
    lp.a_matrix_.value_ = value
    is_mip = integer is not None and bool(np.any(integer))
    if is_mip:
        lp.integrality_ = [highspy.HighsVarType.kInteger if v else highspy.HighsVarType.kContinuous for v in integer]
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    if is_mip:
        h.setOptionValue("mip_rel_gap", 1e-9)
        h.setOptionValue("mip_abs_gap", 1e-9)
    h.passModel(lp)
    t0 = time.perf_counter()
    h.run()
    seconds = time.perf_counter() - t0
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(f"highspy: Status {h.getModelStatus()} (nicht optimal)")
    info = h.getInfo()
    return info.objective_function_value, np.array(h.getSolution().col_value), int(info.simplex_iteration_count), seconds


def solve_tree(inst, t0, y, p, tr, fixcost=False) -> TreeSolution:
    """EF des Baums `tr` (erste Stufe t0, Bestand y, offene Bestellung p). Mit `fixcost` und F > 0 zahlt jede Bestellung > 0 die Fixkosten F (MIP)."""
    n, R, depth = tr.n, tr.R, tr.depth
    L = inst.L
    xmask = depth < R
    xid = -np.ones(n, dtype=int)
    nx = int(xmask.sum())
    xid[xmask] = np.arange(nx)
    ny = n - 1
    nodes = np.arange(1, n)
    st = t0 + depth[nodes] - 1
    cx = tr.prob[xmask] * inst.c[t0 + depth[xmask]]
    cyp = tr.prob[nodes] * inst.h[st]
    cym = tr.prob[nodes] * inst.b[st]
    use_z = bool(fixcost and inst.F > 0)
    obj = [cx, cyp, cym]
    if use_z:
        obj.append(tr.prob[xmask] * inst.F)
    obj = np.concatenate(obj)
    q = tr.parent[nodes]
    r = np.arange(ny)
    rows = [r, r]
    cols = [nx + r, nx + ny + r]
    vals = [np.ones(ny), -np.ones(ny)]
    nonroot = q > 0
    rows += [r[nonroot], r[nonroot]]
    cols += [nx + q[nonroot] - 1, nx + ny + q[nonroot] - 1]
    vals += [-np.ones(nonroot.sum()), np.ones(nonroot.sum())]
    rhs = -tr.dem[nodes].copy()
    rhs[q == 0] += y
    if L == 0:
        rows.append(r)
        cols.append(xid[q])
        vals.append(-np.ones(ny))
    else:
        rhs[q == 0] += p
        gq = tr.parent[q]
        sel = q > 0
        rows.append(r[sel])
        cols.append(xid[gq[sel]])
        vals.append(-np.ones(sel.sum()))
    ncol = nx + 2 * ny + (nx if use_z else 0)
    nrow = ny
    rlo = list(rhs)
    rhi = list(rhs)
    if use_z:
        rr = ny + np.arange(nx)
        rows += [rr, rr]
        cols += [np.arange(nx), nx + 2 * ny + np.arange(nx)]
        vals += [np.ones(nx), -np.full(nx, float(inst.U))]
        rlo += [-INF] * nx
        rhi += [0.0] * nx
        nrow = ny + nx
    start, index, value = _csc(rows, cols, vals, (nrow, ncol))
    clo = np.zeros(ncol)
    chi = np.concatenate([np.full(nx, float(inst.U)), np.full(2 * ny, INF)] + ([np.ones(nx)] if use_z else []))
    integer = None
    if use_z:
        integer = np.zeros(ncol, dtype=bool)
        integer[nx + 2 * ny:] = True
    z, xs, it, sec = solve_lp(obj, start, index, value, nrow, rlo, rhi, clo, chi, integer)
    xn = np.full(n, np.nan)
    xn[xmask] = xs[:nx]
    yn = np.full(n, np.nan)
    yn[nodes] = xs[nx:nx + ny] - xs[nx + ny:nx + 2 * ny]
    yn[0] = y
    return TreeSolution(float(z), float(xs[0]), xn, yn, ncol, it, sec)
