"""Szenariobäume: Knotenzahl, Formen bei fester Knotenzahl, Ziehen, voller Baum, Fächer.

Ein Baum hat die Wurzel (Entscheidung der ersten Stufe, Knoten 0) und je Stufe s = 1..R die Knoten der beobachteten Nachfrage. Je Knoten: Elternknoten,
Nachfrage, Wahrscheinlichkeit, Tiefe. **Form k:** b Kinder je Knoten in den ersten k Stufen, danach genau 1 Kind. k = 1 ist der Fächer (viele Pfade, spätere
Stufen kennen den ganzen Pfad), k = T ist schmal und tief. Beim Ziehen wird bedingt auf die Nachfrage des Elternknotens gezogen (Gewicht 1/b je Kind)."""

import numpy as np

from bve_scenario import sample_next


class Tree:
    """parent, dem, prob, depth je Knoten (Arrays), n = Knotenzahl, R = Zahl der Stufen ab der Wurzel, t0 = erste Stufe."""


def n_nodes(br) -> int:
    """Knotenzahl bei Verzweigungen br = (b_1, ..., b_R): 1 + b_1 + b_1 b_2 + ... (Formel; die Aufzählung ist in den Tests)."""
    n, prod = 1, 1
    for b in br:
        prod *= int(b)
        n += prod
    return n


def fan_nodes(paths: int, stages: int) -> int:
    """Fächer mit S Pfaden und T Stufen: Wurzel plus S Ketten der Länge T."""
    return 1 + paths * stages


def uniform_nodes(b: int, stages: int) -> int:
    """Gleichmäßiger Baum mit b Kindern je Knoten und `stages` Stufen: (b^(T+1) − 1)/(b − 1) bzw. T + 1 bei b = 1."""
    return stages + 1 if b == 1 else (b ** (stages + 1) - 1) // (b - 1)


def shape_branching(T: int, k: int, budget: int):
    """Verzweigungsprofil mit b (oder b + 1 in den ersten j Stufen) auf den ersten k Stufen, danach 1; die größte Knotenzahl ≤ budget.
    Rückgabe (Profil, Knotenzahl). Die Knotenzahlen verschiedener Formen sind **nicht gleich** (k = 8 gegen k = 1: 511 gegen 593 bei Budget 600)."""
    k = max(1, min(k, T))
    best = None
    for b in range(1, 400):
        for j in range(0, k + 1):
            br = [b + 1] * j + [b] * (k - j) + [1] * (T - k)
            nn = n_nodes(br)
            if nn <= budget and (best is None or nn > best[0]):
                best = (nn, br)
        if n_nodes([b] * k + [1] * (T - k)) > budget:
            break
    if best is None:
        raise ValueError(f"Budget {budget} ist kleiner als der kleinste Baum mit {T} Stufen ({T + 1} Knoten)")
    return best[1], best[0]


def _finish(par, dem, prb, gid, n, R, t0) -> Tree:
    tr = Tree()
    tr.R = R
    tr.parent = np.concatenate(par)
    tr.dem = np.concatenate(dem)
    tr.prob = np.concatenate(prb)
    tr.depth = np.concatenate([np.full(len(g), s) for s, g in enumerate(gid)])
    tr.n = n
    tr.t0 = t0
    return tr


def make_tree(inst, t0, dprev, mode, branching=None, rng=None, path=None) -> Tree:
    """Baum der Restlaufzeit R = T − t0. Betriebsarten: 'sample' = branching[s−1] Kinder je Knoten, gezogen aus der bedingten Verteilung (Gewicht 1/b);
    'full' = alle Ausprägungen (Wahrscheinlichkeit über 1e-14); 'path' = ein Kind je Stufe mit Nachfrage path[s−1]."""
    R = inst.T - t0
    par = [np.array([-1])]
    dem = [np.array([float(dprev)])]
    prb = [np.array([1.0])]
    gid = [np.array([0])]
    n = 1
    for s in range(1, R + 1):
        t = t0 + s - 1
        pd, pp, pg = dem[-1], prb[-1], gid[-1]
        npar = len(pg)
        if mode == "sample":
            b = int(branching[s - 1])
            pg_r = np.repeat(pg, b)
            prev = np.repeat(pd, b)
            u = rng.uniform(npar * b)
            d = sample_next(inst, t, prev.astype(int), u).astype(float)
            pr = np.repeat(pp / b, b)
        elif mode == "full":
            rows = np.zeros(npar, dtype=int) if inst.rho == 0 else pd.astype(int)
            M = inst.pmf[t][rows]
            ii, dd = np.nonzero(M > 1e-14)
            pg_r = pg[ii]
            d = dd.astype(float)
            pr = pp[ii] * M[ii, dd]
        elif mode == "path":
            pg_r = pg.copy()
            d = np.full(npar, float(path[s - 1]))
            pr = pp.copy()
        else:
            raise ValueError(mode)
        k = len(pg_r)
        ids = np.arange(n, n + k)
        par.append(pg_r)
        dem.append(d)
        prb.append(pr)
        gid.append(ids)
        n += k
    return _finish(par, dem, prb, gid, n, R, t0)


def make_fan(inst, t0, paths, probs) -> Tree:
    """Fächer: Wurzel plus je Pfad eine Kette; alle Folgeentscheidungen kennen den ganzen Pfad (zweistufig: jetzt entscheiden, danach alles wissen)."""
    R = inst.T - t0
    n_p = len(paths)
    par = [-1]
    dem = [0.0]
    prb = [1.0]
    dep = [0]
    for s in range(1, R + 1):
        for j in range(n_p):
            idx = len(par)
            par.append(0 if s == 1 else idx - n_p)
            dem.append(float(paths[j][s - 1]))
            prb.append(float(probs[j]))
            dep.append(s)
    tr = Tree()
    tr.R = R
    tr.t0 = t0
    tr.parent = np.array(par)
    tr.dem = np.array(dem)
    tr.prob = np.array(prb)
    tr.depth = np.array(dep)
    tr.n = len(par)
    return tr


def enumerate_paths(inst, t0, dprev):
    """Alle Nachfragepfade ab Stufe t0 mit ihren Wahrscheinlichkeiten (aus dem vollen Baum)."""
    tr = make_tree(inst, t0, dprev, "full")
    leaves = np.where(tr.depth == tr.R)[0]
    paths, probs = [], []
    for leaf in leaves:
        seq = []
        n = leaf
        while n > 0:
            seq.append(tr.dem[n])
            n = tr.parent[n]
        paths.append(seq[::-1])
        probs.append(tr.prob[leaf])
    return paths, probs
