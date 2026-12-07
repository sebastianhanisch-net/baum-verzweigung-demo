"""Fortsetzungen: wie wendet man die Entscheidungen eines Baums auf neue Nachfragepfade an?

Ein Baum entscheidet nur an seinen eigenen Knoten. Für die Güte „außerhalb der Stichprobe“ (Keutchayan, Gendreau und Saucier, Stufe K der Quellenliste) braucht
man eine **Fortsetzung**: eine Vorschrift für Pfade, die nicht im Baum stehen. Es gibt mehrere; gemessen sind hier **zwei**:

* **Fortsetzung nächster Knoten:** In jeder Stufe gilt das Bestellniveau (Position + Bestellung) des Baumknotens gleicher Tiefe, dessen letzte Nachfrage der beobachteten
  am nächsten liegt; bestellt wird clip(Niveau − Position, 0, U). Knoten mit Bestellung 0 oder an der Grenze U sind zensiert (das Niveau liegt unter bzw. über
  dem Wert des Knotens) und zählen nur als Schranke.
* **Fortsetzung frisch:** In jeder Stufe wird ein neuer Baum gleicher Form gezogen (k' = min(k, Reststufen), gleiches Knotenbudget) und nur dessen Entscheidung der
  aktuellen Stufe umgesetzt; die Entscheidung der ersten Stufe stammt aus dem Baum, der bewertet wird.

Dazu der **Erststufen-Regret** (Q(x₀) − V*)/V*: braucht keine Fortsetzung, Q und V* kommen aus der DP."""

import numpy as np

import bve_draw
from bve_ef import solve_tree
from bve_tree import make_tree, shape_branching


def tree_levels(inst, tr, xn, yn):
    """Bestellniveau S je Entscheidungsknoten = Bestand + noch nicht eingetroffene Bestellung vor der Bestellung + Bestellung."""
    S = np.full(tr.n, np.nan)
    dec = np.where(tr.depth < tr.R)[0]
    for nd in dec:
        if nd == 0:
            base = yn[0] + (inst.p0 if inst.L == 1 else 0)
        else:
            base = yn[nd] + (xn[tr.parent[nd]] if inst.L == 1 else 0.0)
        S[nd] = base + xn[nd]
    return S


def _level_of(Sv, xv, w, U):
    """Niveau aus Knoten gleicher Stufe und gleicher letzter Nachfrage. Nur Knoten mit 0 < x < U zählen (gewichtet); gibt es keinen, gilt die Schranke
    (Mitte zwischen größtem Niveau der Knoten an der Grenze U und kleinstem Niveau der Knoten mit Bestellung 0)."""
    unc = (xv > 1e-9) & (xv < U - 1e-9)
    if unc.any():
        return float((w[unc] * Sv[unc]).sum() / w[unc].sum())
    cap = xv >= U - 1e-9
    zero = xv <= 1e-9
    lo = Sv[cap].max() if cap.any() else -np.inf
    hi = Sv[zero].min() if zero.any() else np.inf
    if np.isfinite(lo) and np.isfinite(hi):
        return 0.5 * (lo + hi) if lo <= hi else lo
    return float(lo if np.isfinite(lo) else hi)


def level_tables(inst, tr, S, xn):
    """Je Stufe eine Tabelle Niveau[d] für d = 0..Dmax: Niveau des Knotens gleicher Tiefe mit der nächsten letzten Nachfrage. Bei ρ = 0 und an der Wurzel das Niveau aus allen Knoten der Stufe."""
    tabs = []
    dgrid = np.arange(inst.Dmax + 1)
    for s in range(tr.R):
        idx = np.where(tr.depth == s)[0]
        dv = tr.dem[idx]
        w = tr.prob[idx]
        Sv = S[idx]
        xv = xn[idx]
        if inst.rho == 0 or s == 0:
            tabs.append(np.full(len(dgrid), _level_of(Sv, xv, w, inst.U)))
            continue
        ud = np.unique(dv)
        Sm = np.array([_level_of(Sv[dv == u_], xv[dv == u_], w[dv == u_], inst.U) for u_ in ud])
        near = np.abs(dgrid[:, None] - ud[None, :]).argmin(axis=1)
        tabs.append(Sm[near])
    return tabs


def sim_levels(inst, tabs, dem):
    """Kosten der Niveau-Politik (x = clip(Niveau − Position, 0, U)) auf den Pfaden dem (N, T)."""
    N = len(dem)
    T, L, U = inst.T, inst.L, inst.U
    y = np.full(N, float(inst.y0))
    p = np.full(N, float(inst.p0))
    dprev = np.full(N, inst.d0)
    tot = np.zeros(N)
    for t in range(T):
        S = tabs[t][dprev]
        pos = y + (p if L == 1 else 0.0)
        x = np.clip(S - pos, 0.0, float(U))
        arr = x if L == 0 else p
        d = dem[:, t].astype(float)
        ye = y + arr - d
        tot += inst.c[t] * x + inst.F * (x > 1e-9) + inst.h[t] * np.maximum(ye, 0) + inst.b[t] * np.maximum(-ye, 0)
        y, p, dprev = ye, x, dem[:, t]
    return tot


def next_node_cost(inst, tr, sol, dem):
    """Kosten je Pfad bei der Fortsetzung nächster Knoten für den gelösten Baum."""
    S = tree_levels(inst, tr, sol.xn, sol.yn)
    return sim_levels(inst, level_tables(inst, tr, S, sol.xn), dem)


def fresh_cost(inst, dem, x0, k, budget, seed):
    """Kosten je Pfad bei der Fortsetzung frisch: Erstbestellung x0, danach je Stufe ein neuer Baum der Form k' = min(k, Reststufen) mit `budget` Knoten.
    Die Zufallszahlen der frischen Bäume hängen nur von (seed, Pfad, Stufe) ab: verschiedene x0 sehen dieselben Bäume (gepaart)."""
    N = len(dem)
    L, U = inst.L, inst.U
    tot = np.zeros(N)
    for j in range(N):
        y, p, dprev = float(inst.y0), float(inst.p0), inst.d0
        c = 0.0
        for t in range(inst.T):
            if t == 0:
                x = min(max(x0, 0.0), float(U))
            else:
                R = inst.T - t
                br, _ = shape_branching(R, min(k, R), budget)
                rng = bve_draw.sub_stream(seed, 1000003 * (j + 1) + t)
                tr = make_tree(inst, t, dprev, "sample", br, rng)
                x = min(max(solve_tree(inst, t, y, p, tr).x0, 0.0), float(U))
            arr = x if L == 0 else p
            d = float(dem[j, t])
            ye = y + arr - d
            c += inst.c[t] * x + inst.h[t] * max(ye, 0.0) + inst.b[t] * max(-ye, 0.0)
            y, p, dprev = ye, x, int(dem[j, t])
        tot[j] = c
    return tot
