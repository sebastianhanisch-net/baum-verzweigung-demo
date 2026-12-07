"""Wert der Mehrstufigkeit gegen die Neuplanung zweistufig (NZ): exakt, ohne Stichprobe.

Die Vergleichsgrößen (alle in erwarteten Gesamtkosten, T = 4, höchstens 3 Ausprägungen der Nachfrage je Zeile):
* **MS** = exakte mehrstufige Lösung (DP): jede Entscheidung kennt nur die bisher beobachtete Nachfrage.
* **NZ** = Neuplanung zweistufig: in jedem Zustand wird ein zweistufiges Problem mit **allen** Pfaden neu gelöst (jetzt entscheiden, danach weiß jede Folgeentscheidung
  den ganzen Rest-Pfad); umgesetzt wird nur die Entscheidung jetzt. Bewertet wird die NZ-Politik exakt über den vollen Baum. Das ist **eine** zweistufige Variante;
  Mittelwertplan, Quantilplan oder Stichproben-Varianten sind nicht gemessen.
* **WS** = Wait-and-see: Wert bei Kenntnis des ganzen Pfades vor der ersten Entscheidung (untere Schranke).
Lücke = (NZ − MS)/MS, Informationslücke = (MS − WS)/MS. Kontrollen je Instanz: NZ ≥ MS und WS ≤ MS."""

import numpy as np

from bve_dp import solve_dp
from bve_ef import solve_tree
from bve_scenario import gen_instance, pidx
from bve_tree import enumerate_paths, make_fan, make_tree

N_BESTAND = 72
RHO_REIHE = (0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85)


def ffac_of(i: int, fix: bool) -> float:
    """Fixkosten je Bestellung als Vielfaches der mittleren Nachfrage: 0 (Basis) oder 0,4 bis 0,8 (Preis je Einheit 1)."""
    return 0.4 + 0.1 * (i % 5) if fix else 0.0


def bestand_instance(i: int, fix: bool):
    """Instanz i (0 bis 71) des Gegenfalls: T = 4, höchstens 3 Ausprägungen je Zeile, ρ aus RHO_REIHE (fünf von zwölf mit ρ = 0), Lieferverzug (i // 2) mod 2."""
    over = dict(T=4, L=(i // 2) % 2, rho=RHO_REIHE[i % 12], cv=0.2 + 0.05 * (i % 6), y0f=0.5 + 0.25 * (i % 3))
    inst = gen_instance(300 + i, support=3, **over)
    inst.F = ffac_of(i, fix) * inst.P["mu_base"]
    return inst


def _nz_decide(inst):
    def decide(t, y, p, dprev):
        paths, probs = enumerate_paths(inst, t, dprev)
        return solve_tree(inst, t, y, p, make_fan(inst, t, paths, probs), fixcost=True).x0

    return decide


def policy_value(inst, decide) -> float:
    """Exakter Erwartungswert einer Politik `decide(t, y, p, dprev)` über den vollen Baum (Aufzählung aller Pfade)."""
    L = inst.L

    def rec(t, y, p, dprev):
        if t == inst.T:
            return 0.0
        x = min(max(decide(t, y, p, dprev), 0.0), float(inst.U))
        arr = x if L == 0 else p
        row = inst.pmf[t][pidx(inst, dprev)]
        tot = 0.0
        for d in np.nonzero(row > 1e-14)[0]:
            ye = y + arr - d
            c = inst.c[t] * x + (inst.F if x > 1e-7 else 0.0) + inst.h[t] * max(ye, 0.0) + inst.b[t] * max(-ye, 0.0)
            tot += row[d] * (c + rec(t + 1, ye, x, int(d)))
        return tot

    return rec(0, float(inst.y0), float(inst.p0), inst.d0)


def nz_value(inst) -> float:
    return policy_value(inst, _nz_decide(inst))


def ws_value(inst) -> float:
    """Wait-and-see: je Pfad ein LP (bzw. MIP mit Fixkosten) mit bekanntem Pfad, gewichtet."""
    paths, probs = enumerate_paths(inst, 0, inst.d0)
    tot = 0.0
    for pa, pr in zip(paths, probs):
        tot += pr * solve_tree(inst, 0, inst.y0, inst.p0, make_tree(inst, 0, inst.d0, "path", path=pa), fixcost=True).z
    return tot


def gap_record(i: int, fix: bool) -> dict:
    """Eine Zeile der eingefrorenen Tabelle: Instanzdaten, MS, NZ, WS."""
    inst = bestand_instance(i, fix)
    ms = solve_dp(inst).V0
    nz = nz_value(inst)
    ws = ws_value(inst)
    return dict(i=i, fix=fix, L=inst.L, rho=inst.rho, F=float(inst.F), MS=ms, NZ=nz, WS=ws)
