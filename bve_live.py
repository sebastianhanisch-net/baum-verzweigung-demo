"""Live-Rechnungen der App: dasselbe Verfahren wie in den eingefrorenen Tabellen (bve_measure), nur mit weniger Bäumen und eigenen Zufallsströmen.

Alle Funktionen sind rein (gleiche Eingabe, gleiche Ausgabe) und haben keine Streamlit-Abhängigkeit; die App legt sie hinter `st.cache_data`.
Zeitangaben (`seconds`) sind Wanduhr-Messungen dieses Laufs und stehen in keinem Test."""

import time
from functools import lru_cache

import numpy as np

import bve_constants as C
import bve_draw
from bve_dp import sim_dp, solve_dp
from bve_ef import solve_tree
from bve_measure import SEED_PFAD_F, SEED_PFAD_N, draw_tree, instance_meta, tree_measures
from bve_policy import fresh_cost, next_node_cost
from bve_scenario import family_instance, gen_instance, gen_paths
from bve_stats import mean_se, spearman
from bve_tree import make_tree, n_nodes, shape_branching

LIVE_SEED = 7_000_000          # Zufallsströme der Live-Bäume (getrennt von den Strömen der eingefrorenen Messung)
LIVE_FRISCH_SEED = 7_500_000


def instanz_von_nr(nr: int) -> tuple[int, int]:
    """Instanz Nr. 1 bis 32 → (Menge, Index 0 bis 15)."""
    return (1, nr - 1) if nr <= 16 else (2, nr - 17)


@lru_cache(maxsize=48)
def instanz_und_dp(nr: int):
    """Instanz und exakte DP (die DP rechnet T = 8 Stufen in wenigen Millisekunden)."""
    menge, i = instanz_von_nr(nr)
    inst = family_instance(menge, i)
    return inst, solve_dp(inst)


def live_baum_strom(tree_seed: int, k: int, budget: int, ts: int):
    return bve_draw.sub_stream(LIVE_SEED + 1_000_003 * tree_seed + 10 * k + budget // 600, ts)


def live_formen(nr: int, budget: int, tree_seed: int, n_trees: int = C.LIVE_TREES) -> dict:
    """Experiment 3: je Form n_trees gezogene Bäume der gewählten Instanz; Erststufen-Regret, Verzerrung, Erstbestellung, Mehrkosten (nächster Knoten)."""
    inst, dp = instanz_und_dp(nr)
    menge, _ = instanz_von_nr(nr)
    dem = gen_paths(inst, C.LIVE_PATHS_N, SEED_PFAD_N[menge])
    c_dp = sim_dp(inst, dp, dem)
    out = dict(meta=instance_meta(inst, dp), formen={})
    for k in C.FORMEN:
        recs = []
        for ts in range(n_trees):
            tr, sol = draw_tree(inst, k, budget, live_baum_strom(tree_seed, k, budget, ts))
            recs.append(tree_measures(inst, dp, tr, sol, dem, c_dp))
        out["formen"][k] = dict(nodes=recs[0]["nodes"], **{key: [r[key] for r in recs] for key in ("z", "x0", "reg1", "bias", "oosN")})
    return out


def live_fortsetzung(nr: int, k: int, budget: int, tree_seed: int, fortsetzung: str, pfade: int) -> dict:
    """Experiment 4: ein gezogener Baum, bewertet unter der gewählten Fortsetzung gegen die exakte Politik auf denselben Pfaden (gepaart).
    „nächster Knoten“: 300 Pfade; „frisch“: `pfade` Pfade mit je Stufe einem neuen Baum (600 Knoten)."""
    inst, dp = instanz_und_dp(nr)
    menge, _ = instanz_von_nr(nr)
    tr, sol = draw_tree(inst, k, budget, live_baum_strom(tree_seed, k, budget, 0))
    t0 = time.perf_counter()
    if fortsetzung == "nächster Knoten":
        dem = gen_paths(inst, C.LIVE_PATHS_N, SEED_PFAD_N[menge])
        diff = next_node_cost(inst, tr, sol, dem) - sim_dp(inst, dp, dem)
        lps = 1
    else:
        dem = gen_paths(inst, pfade, SEED_PFAD_F[menge])
        diff = fresh_cost(inst, dem, sol.x0, k, 600, LIVE_FRISCH_SEED + 100 * nr + k) - sim_dp(inst, dp, dem)
        lps = 1 + pfade * (inst.T - 1)
    pct = 100 * diff / dp.V0
    m, se = mean_se(pct)
    return dict(fortsetzung=fortsetzung, k=k, mehrkosten=m, se=se, n_pfade=len(dem), lps=lps, seconds=time.perf_counter() - t0, nodes=int(tr.n), x0=float(sol.x0),
                xstar=int(dp.x0), V=float(dp.V0), z=float(sol.z))


def live_wahl(nr: int, k: int, budget: int, tree_seed: int, mass: str, n: int) -> dict:
    """Experiment 5: n gezogene Bäume gleicher Form; Optimalwert z gegen die Güte (Maß: Fortsetzung nächster Knoten oder Erststufen-Regret, in Prozent von V*)."""
    inst, dp = instanz_und_dp(nr)
    menge, _ = instanz_von_nr(nr)
    dem = gen_paths(inst, C.LIVE_PATHS_N, SEED_PFAD_N[menge])
    c_dp = sim_dp(inst, dp, dem)
    key = "oosN" if mass == "Fortsetzung nächster Knoten" else "reg1"
    z, g, x0 = [], [], []
    for ts in range(n):
        tr, sol = draw_tree(inst, k, budget, live_baum_strom(tree_seed, k, budget, 100 + ts))
        m = tree_measures(inst, dp, tr, sol, dem, c_dp)
        z.append(m["z"])
        g.append(m[key])
        x0.append(m["x0"])
    z, g = np.array(z), np.array(g)
    j = int(np.argmin(z))
    return dict(z=z, guete=g, x0=np.array(x0), j_min=j, rho=spearman(z, g), diff=float(g[j] - g.mean()), mean=float(g.mean()), V=float(dp.V0), mass=mass)


def live_groesse(T: int, b: int, k: int, seed: int = 0) -> dict:
    """Experiment 2: Knotenzahl (Formel gegen Zählung am gezogenen Baum), LP-Spalten und LP-Zeit; über MAX_LP_KNOTEN wird nur gezählt."""
    k_eff = min(k, T)
    br = [b] * k_eff + [1] * (T - k_eff)
    nodes = n_nodes(br)
    out = dict(T=T, b=b, k=k_eff, nodes=nodes, gelost=False, cols=None, seconds=None, iterations=None, br=br)
    if nodes <= C.MAX_LP_KNOTEN:
        inst = gen_instance(5_000 + seed, T=T, rho=0.6, L=0, cv=0.3, y0f=0.5)
        tr = make_tree(inst, 0, inst.d0, "sample", br, bve_draw.sub_stream(LIVE_SEED + 99, 0))
        sol = solve_tree(inst, 0, inst.y0, inst.p0, tr)
        out.update(gelost=True, tree_nodes=int(tr.n), cols=sol.cols, seconds=sol.seconds, iterations=sol.iterations)
    return out


def faecher_gleiche_knoten(nodes: int, T: int) -> tuple[int, int]:
    """Fächer mit höchstens `nodes` Knoten: (Pfade, tatsächliche Knotenzahl) = 1 + S · T."""
    s = max((nodes - 1) // T, 1)
    return s, 1 + s * T


def form_knoten(T: int, budget: int) -> dict:
    """Knotenzahl je Form bei gleichem Budget (die Knotenzahlen sind nicht gleich)."""
    return {k: shape_branching(T, min(k, T), budget)[1] for k in C.FORMEN}
