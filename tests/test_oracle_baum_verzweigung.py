"""Orakel (DEMO-PLAYBOOK §12): die Kernroutinen gegen einen anderen Rechenweg.

* Erweiterte Form (highspy) des vollen Baums = exakte DP = `scipy.linprog` auf einem LP, das hier unabhängig und dicht aus der Definition aufgebaut wird.
* DP gegen eine einfache Aufzählung (Rekursion über alle Bestellungen) auf winzigen Instanzen.
* Mit Fixkosten: MIP des vollen Baums = DP mit Fixkosten.
* Die Niveau-Politik des vollen Baums (Fortsetzung nächster Knoten) kostet so viel wie die exakte DP-Politik.
* NZ ≥ MS ≥ WS, mit Handbeispiel in Brüchen; Spearman und Ränge gegen scipy."""

import itertools
from fractions import Fraction as Fr
from functools import lru_cache

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.stats import rankdata, spearmanr

import bve_dp
import bve_draw
import bve_ef
import bve_nz
import bve_policy as P
import bve_scenario as S
import bve_stats as ST
import bve_tree as T

def scipy_tree_value(inst, tr, y, p):
    """Optimalwert der Erweiterten Form mit `scipy.linprog`, dicht aus der Definition gebaut (anderer Code als bve_ef)."""
    n = tr.n
    dec = [i for i in range(n) if tr.depth[i] < tr.R]
    xi = {i: j for j, i in enumerate(dec)}
    nx = len(dec)
    ncol = nx + 2 * (n - 1)

    def ypi(i):
        return nx + (i - 1)

    def ymi(i):
        return nx + (n - 1) + (i - 1)

    cost = np.zeros(ncol)
    for i in dec:
        cost[xi[i]] = tr.prob[i] * inst.c[tr.t0 + tr.depth[i]]
    A = np.zeros((n - 1, ncol))
    rhs = np.zeros(n - 1)
    for i in range(1, n):
        st = tr.t0 + tr.depth[i] - 1
        cost[ypi(i)] = tr.prob[i] * inst.h[st]
        cost[ymi(i)] = tr.prob[i] * inst.b[st]
        q, row = tr.parent[i], i - 1
        A[row, ypi(i)] += 1
        A[row, ymi(i)] -= 1
        if q == 0:
            rhs[row] = y - tr.dem[i] + (p if inst.L == 1 else 0.0)        # y_i = y + Zugang − d_i
            if inst.L == 0:
                A[row, xi[0]] -= 1
        else:
            A[row, ypi(q)] -= 1
            A[row, ymi(q)] += 1
            rhs[row] = -tr.dem[i]
            A[row, xi[q if inst.L == 0 else tr.parent[q]]] -= 1
    bounds = [(0, inst.U)] * nx + [(0, None)] * (2 * (n - 1))
    res = linprog(cost, A_eq=A, b_eq=rhs, bounds=bounds, method="highs")
    assert res.status == 0
    return float(res.fun)


KLEIN = [(11, dict(T=3, L=0, rho=0.0)), (12, dict(T=3, L=1, rho=0.0)), (13, dict(T=4, L=0, rho=0.6)),
         (14, dict(T=4, L=1, rho=0.6)), (15, dict(T=3, L=1, rho=0.8)), (16, dict(T=4, L=0, rho=0.0))]


@pytest.mark.parametrize("seed,over", KLEIN)
def test_ef_voller_baum_gleich_dp_gleich_scipy(seed, over):
    inst = S.gen_instance(seed, support=3, **over)
    dp = bve_dp.solve_dp(inst)
    tr = T.make_tree(inst, 0, inst.d0, "full")
    sol = bve_ef.solve_tree(inst, 0, inst.y0, inst.p0, tr)
    assert sol.z == pytest.approx(dp.V0, abs=1e-9)
    assert scipy_tree_value(inst, tr, inst.y0, inst.p0) == pytest.approx(sol.z, abs=1e-8)


@pytest.mark.parametrize("seed,over", [(21, dict(T=3, L=0, rho=0.0, F=3.0)), (22, dict(T=3, L=1, rho=0.5, F=4.0)), (23, dict(T=4, L=0, rho=0.6, F=5.0))])
def test_mip_mit_fixkosten_voller_baum_gleich_dp(seed, over):
    inst = S.gen_instance(seed, support=3, **over)
    dp = bve_dp.solve_dp(inst)
    sol = bve_ef.solve_tree(inst, 0, inst.y0, inst.p0, T.make_tree(inst, 0, inst.d0, "full"), fixcost=True)
    assert sol.z == pytest.approx(dp.V0, abs=1e-6)


def brute(inst):
    """Wahrheit durch Aufzählung: Rekursion über Zustand (Stufe, Bestand, offene Bestellung, letzte Nachfrage) und alle Bestellungen 0..U; keine Gitterlogik wie in bve_dp."""

    @lru_cache(maxsize=None)
    def rec(t, y, p, dprev):
        if t == inst.T:
            return 0.0
        row = inst.pmf[t][S.pidx(inst, dprev)]
        best = float("inf")
        for x in range(inst.U + 1):
            arr = x if inst.L == 0 else p
            tot = inst.c[t] * x + (inst.F if x > 0 else 0.0)
            for d in np.nonzero(row > 1e-14)[0]:
                ye = y + arr - int(d)
                tot += row[d] * (inst.h[t] * max(ye, 0) + inst.b[t] * max(-ye, 0) + rec(t + 1, ye, x, int(d)))
            best = min(best, tot)
        return best

    return rec(0, inst.y0, inst.p0, inst.d0)


@pytest.mark.parametrize("seed,over", [(3, dict(T=3, L=0, rho=0.0, kappa=1.2, mu_base=5)), (4, dict(T=3, L=1, rho=0.6, kappa=1.2, mu_base=5)),
                                       (5, dict(T=3, L=0, rho=0.5, kappa=1.2, mu_base=5, F=2.0)), (6, dict(T=2, L=1, rho=0.0, kappa=1.2, mu_base=5, F=1.0))])
def test_dp_gleich_aufzaehlung(seed, over):
    inst = S.gen_instance(seed, support=3, **over)
    assert bve_dp.solve_dp(inst).V0 == pytest.approx(brute(inst), abs=1e-9)


def test_dp_erststufenkosten_q0_gegen_aufzaehlung():
    """Q0[x] der DP = Kosten der ersten Stufe bei Bestellung x plus Rest-Optimum, auch das nicht optimale x (der Erststufen-Regret braucht die ganze Kurve)."""
    inst = S.gen_instance(5, support=3, T=3, L=0, rho=0.5, kappa=1.2, mu_base=5)
    dp = bve_dp.solve_dp(inst)

    @lru_cache(maxsize=None)
    def rest(t, y, p, dprev):
        if t == inst.T:
            return 0.0
        row = inst.pmf[t][S.pidx(inst, dprev)]
        out = []
        for x in range(inst.U + 1):
            tot = inst.c[t] * x
            for d in np.nonzero(row > 1e-14)[0]:
                ye = y + x - int(d)
                tot += row[d] * (inst.h[t] * max(ye, 0) + inst.b[t] * max(-ye, 0) + rest(t + 1, ye, x, int(d)))
            out.append(tot)
        return min(out)

    row0 = inst.pmf[0][S.pidx(inst, inst.d0)]
    for x in range(inst.U + 1):
        q = inst.c[0] * x
        for d in np.nonzero(row0 > 1e-14)[0]:
            ye = inst.y0 + x - int(d)
            q += row0[d] * (inst.h[0] * max(ye, 0) + inst.b[0] * max(-ye, 0) + rest(1, ye, x, int(d)))
        assert dp.Q0[x] == pytest.approx(q, abs=1e-9)


@pytest.mark.parametrize("seed,over", [(31, dict(T=4, L=0, rho=0.0)), (32, dict(T=4, L=1, rho=0.6)), (33, dict(T=4, L=0, rho=0.7))])
def test_niveaupolitik_des_vollen_baums_kostet_wie_die_dp_politik(seed, over):
    """Fortsetzung nächster Knoten am vollen Baum (alle Ausgänge): dieselbe Politik wie die DP, auf 2000 Pfaden gleiche Kosten (Band 1 % von V*, gemessen kleiner)."""
    inst = S.gen_instance(seed, support=3, **over)
    dp = bve_dp.solve_dp(inst)
    tr = T.make_tree(inst, 0, inst.d0, "full")
    sol = bve_ef.solve_tree(inst, 0, inst.y0, inst.p0, tr)
    dem = S.gen_paths(inst, 2000, 987)
    c_tree = P.next_node_cost(inst, tr, sol, dem)
    c_dp = bve_dp.sim_dp(inst, dp, dem)
    assert abs(c_tree.mean() - c_dp.mean()) / dp.V0 < 0.01
    assert c_dp.mean() == pytest.approx(dp.V0, abs=4 * c_dp.std() / np.sqrt(len(dem)) + 1e-9)       # die DP-Politik kostet im Mittel V* (4 SE)


def test_faecher_ef_gegen_scipy_und_aus_x_und_y_nachgerechnet():
    inst = S.gen_instance(41, T=5, L=1, rho=0.6)
    tr = T.make_tree(inst, 0, inst.d0, "sample", [40, 1, 1, 1, 1], bve_draw.sub_stream(5, 5))
    sol = bve_ef.solve_tree(inst, 0, inst.y0, inst.p0, tr)
    assert scipy_tree_value(inst, tr, inst.y0, inst.p0) == pytest.approx(sol.z, abs=1e-7)
    cost = 0.0
    for nd in range(tr.n):
        if tr.depth[nd] < tr.R:
            cost += tr.prob[nd] * inst.c[tr.depth[nd]] * sol.xn[nd]
        if nd > 0:
            st = tr.depth[nd] - 1
            cost += tr.prob[nd] * (inst.h[st] * max(sol.yn[nd], 0) + inst.b[st] * max(-sol.yn[nd], 0))
    assert cost == pytest.approx(sol.z, abs=1e-7)


def test_newsvendor_t1_gegen_aufzaehlung():
    inst = S.gen_instance(51, support=3, T=1, L=0, rho=0.0)
    sol = bve_ef.solve_tree(inst, 0, inst.y0, inst.p0, T.make_tree(inst, 0, inst.d0, "full"))
    row = inst.pmf[0][0]
    best = min(inst.c[0] * x + sum(row[d] * (inst.h[0] * max(inst.y0 + x - d, 0) + inst.b[0] * max(d - inst.y0 - x, 0)) for d in range(inst.Dmax + 1)) for x in range(inst.U + 1))
    assert sol.z == pytest.approx(best, abs=1e-8)


# ---------------------------------------------------------------------------------------------------------------------------------------
# NZ ≥ MS ≥ WS
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_nz_ms_ws_im_handbeispiel_in_brueche(fix_winz):
    """Mit Fixkosten 1: MS = 3, NZ = 4, WS von Hand aus den vier Pfaden (zweiter Weg: Aufzählung mit Brüchen)."""
    cc, hh, bb, ff = Fr(1, 10), Fr(1, 2), Fr(4), Fr(1)
    pr = {0: Fr(3, 4), 2: Fr(1, 4)}
    ws = Fr(0)
    for d1, d2 in itertools.product((0, 2), (0, 2)):
        best = None
        for x1, x2 in itertools.product(range(5), range(5)):
            y1 = x1 - d1
            y2 = y1 + x2 - d2
            c = (ff if x1 else 0) + cc * x1 + hh * max(y1, 0) + bb * max(-y1, 0) + (ff if x2 else 0) + cc * x2 + hh * max(y2, 0) + bb * max(-y2, 0)
            best = c if best is None or c < best else best
        ws += pr[d1] * pr[d2] * best
    assert bve_nz.ws_value(fix_winz) == pytest.approx(float(ws), abs=1e-7)
    assert bve_dp.solve_dp(fix_winz).V0 == pytest.approx(3.0, abs=1e-9)
    assert bve_nz.nz_value(fix_winz) == pytest.approx(4.0, abs=1e-7)
    assert float(ws) < 3.0 < 4.0


@pytest.mark.parametrize("i,fix", [(0, False), (5, False), (1, True), (2, True)])
def test_nz_zwischen_ms_und_ws_auf_echten_instanzen(i, fix):
    r = bve_nz.gap_record(i, fix)
    assert r["NZ"] >= r["MS"] - 1e-7 * r["MS"] and r["WS"] <= r["MS"] + 1e-7 * r["MS"]
    assert (r["F"] > 0) == fix


# ---------------------------------------------------------------------------------------------------------------------------------------
# Statistik gegen scipy
# ---------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(8))
def test_spearman_und_raenge_gegen_scipy(seed):
    rng = np.random.default_rng(seed)
    a = np.round(rng.normal(size=12), 1)           # mit Gleichständen
    b = np.round(a * 0.5 + rng.normal(size=12), 1)
    assert np.allclose(ST.ranks(a), rankdata(a))
    assert ST.spearman(a, b) == pytest.approx(float(spearmanr(a, b)[0]), abs=1e-12)
