"""Messung einer Zelle: Instanz × Form × Knotenbudget, je `n_trees` gezogene Bäume.

Dieselben Funktionen rechnen die eingefrorenen Tabellen (`tools/bve_make_tables.py`) und die Live-Experimente der App: Was die App live zeigt, ist also dasselbe
Verfahren wie das, was in `data/bve_tables.json` steht, nur mit weniger Wiederholungen.

Je Baum: Optimalwert z des Baums, Erstbestellung x0, Erststufen-Regret (Q(x0) − V*)/V* in Prozent, Verzerrung (z − V*)/V* in Prozent und die Mehrkosten gegen die
exakte Politik (in Prozent von V*) unter der Fortsetzung nächster Knoten (`oosN`, auf `n_paths_n` Pfaden, gepaart) und unter der Fortsetzung frisch (`oosF`, auf
`n_paths_f` Pfaden, Zufallszahlen der frischen Bäume für alle Bäume der Zelle gemeinsam)."""

import numpy as np

import bve_draw
from bve_dp import q_interp, sim_dp, solve_dp
from bve_ef import solve_tree
from bve_policy import fresh_cost, next_node_cost
from bve_scenario import family_instance, gen_paths
from bve_tree import make_tree, shape_branching

# Zufalls-Seeds der Messung (Baum-Seeds, Pfad-Seeds, Seeds der frischen Bäume); je Menge getrennt, alle neu gegenüber den Vormessungen des Plans
SEED_BAUM = {1: 31_000_000, 2: 32_000_000, 3: 33_000_000}
SEED_PFAD_N = {1: 515_152, 2: 777_778, 3: 111_113}
SEED_PFAD_F = {1: 616_162, 2: 888_889, 3: 222_224}
SEED_FRISCH = {1: 8_610_000, 2: 8_620_000, 3: 8_630_000}
N_TREES = 12
N_PATHS_N = 300
N_PATHS_F = 40
BUDGET_FRISCH = 600


def instance_meta(inst, dp) -> dict:
    return dict(T=inst.T, L=inst.L, rho=float(inst.rho), cv=float(inst.P["cv"]), h=float(inst.P["h"]), b=float(inst.P["b"]), U=int(inst.U),
                V=float(dp.V0), xstar=int(dp.x0))


def baum_stream(menge: int, i: int, k: int, budget: int, ts: int):
    """Zufallsstrom des Baums Nr. ts in der Zelle (Instanz i, Form k, Budget)."""
    return bve_draw.sub_stream(SEED_BAUM[menge] + 1000 * i + 10 * k + budget // 600, ts)


def draw_tree(inst, k: int, budget: int, rng):
    """Gezogener Baum der Form k mit höchstens `budget` Knoten, gelöst als EF. Rückgabe (Baum, Lösung)."""
    br, _ = shape_branching(inst.T, k, budget)
    tr = make_tree(inst, 0, inst.d0, "sample", br, rng)
    return tr, solve_tree(inst, 0, inst.y0, inst.p0, tr)


def tree_measures(inst, dp, tr, sol, dem, c_dp) -> dict:
    """Optimalwert, Erstbestellung, Erststufen-Regret, Verzerrung und Mehrkosten (Fortsetzung nächster Knoten) eines gelösten Baums, in Prozent von V*."""
    c_tr = next_node_cost(inst, tr, sol, dem)
    return dict(z=float(sol.z), x0=float(sol.x0), reg1=float(100 * (q_interp(dp, sol.x0) - dp.V0) / dp.V0),
                bias=float(100 * (sol.z - dp.V0) / dp.V0), oosN=float(100 * (c_tr - c_dp).mean() / dp.V0),
                oosN_se=float(100 * (c_tr - c_dp).std(ddof=1) / np.sqrt(len(dem)) / dp.V0), nodes=int(tr.n))


def measure_cell(menge: int, i: int, k: int, budget: int, n_trees: int = N_TREES, fresh: bool = False, inst=None, dp=None) -> dict:
    """Eine Zelle der Tabelle: n_trees Bäume; `fresh` ergänzt die Fortsetzung frisch (Zwischenspeicher je Erstbestellung, weil die frischen Bäume nur von x0 abhängen)."""
    inst = family_instance(menge, i) if inst is None else inst
    dp = solve_dp(inst) if dp is None else dp
    dem_n = gen_paths(inst, N_PATHS_N, SEED_PFAD_N[menge])
    c_dp_n = sim_dp(inst, dp, dem_n)
    if fresh:
        dem_f = gen_paths(inst, N_PATHS_F, SEED_PFAD_F[menge])
        c_dp_f = sim_dp(inst, dp, dem_f)
        cache = {}
    rec = dict(i=i, k=k, bud=budget, nodes=0, z=[], x0=[], reg1=[], bias=[], oosN=[])
    if fresh:
        rec["oosF"] = []
    for ts in range(n_trees):
        tr, sol = draw_tree(inst, k, budget, baum_stream(menge, i, k, budget, ts))
        m = tree_measures(inst, dp, tr, sol, dem_n, c_dp_n)
        rec["nodes"] = m["nodes"]
        for key in ("z", "x0", "reg1", "bias", "oosN"):
            rec[key].append(round(m[key], 8))
        if fresh:
            key = round(m["x0"], 6)
            if key not in cache:
                diff = fresh_cost(inst, dem_f, m["x0"], k, BUDGET_FRISCH, SEED_FRISCH[menge] + 100 * i + k) - c_dp_f
                cache[key] = float(100 * diff.mean() / dp.V0)
            rec["oosF"].append(round(cache[key], 8))
    return rec
