"""Erzeuger der eingefrorenen Messtabellen von „Welcher Baum?“ (`data/bve_tables.json`).

Aufruf (Test-venv, immer `OMP_NUM_THREADS=1`, `< /dev/null`; höchstens ein Rechenprozess zur Zeit):
  bve_make_tables.py [--teile 1,2,3,g]   rechnet die gewählten Teile neu und schreibt sie in die Datei (die übrigen Teile bleiben stehen)
  bve_make_tables.py --check [--teile ...] rechnet neu und vergleicht mit der Datei (relative Toleranz 1e-6; Exit-Code 1 bei Abweichung)
Teile: 1 = Menge 1 (T = 8, Instanzen 100 bis 115, Formen 1, 2, 3, 4, 8, Budgets 600 und 2400), 2 = Menge 2 (T = 8, Instanzen 900 bis 915, Formen 1, 3, 8, Budget 600),
3 = Menge 3 (T = 6, Instanzen 950 bis 965, Formen 1, 3, 6, Budgets 600 und 10000), g = Gegenfall (72 Instanzen, T = 4, Basis und Fixkosten).
Die Rechnung ist deterministisch (SplitMix64, `threads = 1`, Aufzählung statt Zeitgrenzen); die Wanduhr steht nicht in der Datei.

======================================================================================================================================
ENTSCHEIDUNGSKRITERIEN, VOR DEN LÄUFEN FESTGELEGT (2026-12-07; die Zahlen des Plans sind Erwartungen, keine Ergebnisse)
======================================================================================================================================
Alle Größen in Prozent von V* (exakter Optimalwert der DP). Ein Wert je Instanz = Mittel über die 12 Bäume der Zelle; Mittel und Standardfehler (SE) über die 16 Instanzen
einer Menge; „gepaart“ = Differenz je Instanz, dann Mittel und SE über die Instanzen. Die Mengen 1 und 2 werden getrennt ausgewiesen, nie vermischt.
K1 „Für die Entscheidung jetzt gewinnt der Fächer (k = 1) gegen schmal-tief (k = 8)“, Maß Erststufen-Regret und Fortsetzung frisch: bestätigt in einer Menge, wenn der Fächer in
   mindestens 14 von 16 Instanzen besser ist UND die gepaarte Differenz (Fächer minus k = 8) unter −2 SE liegt; widerlegt, wenn k = 8 in mehr als der Hälfte der Instanzen besser ist;
   sonst „nicht entschieden“. Eine Schlagzeile „Fächer vorn“ steht nur, wenn K1 in beiden Mengen und in beiden Maßen bestätigt ist.
K2 „Unter der Fortsetzung nächster Knoten kehrt sich die Rangfolge um“: bestätigt in einer Menge, wenn der Fächer in mindestens 12 von 16 Instanzen schlechter ist UND die gepaarte
   Differenz über +2 SE liegt; sonst wird nur die Zählung berichtet, die Schlagzeile „kehrt um“ entfällt.
K3 Verzerrung des Baum-Optimalwerts (z − V*)/V*: „der Fächer liegt strukturell unter dem wahren Wert“, wenn das Instanzmittel in jeder Instanz negativ ist; „schrumpft nicht mit der
   Knotenzahl“, wenn sich der Fächer-Mittelwert zwischen Budget 600 und 2400 um weniger als 2 SE (der größeren) unterscheidet.
K4 Wahl nach kleinstem Baum-Optimalwert z (Menge 2, Formen 1, 3, 8; Maße nächster Knoten, frisch, Erststufen-Regret): je Instanz Differenz „Baum mit kleinstem z minus Mittel der 12 Bäume“;
   „schädlich“, wenn das Mittel über die Instanzen über +2 SE liegt, „nützlich“, wenn unter −2 SE, sonst „unwirksam“. Rangkorrelation (Spearman, mittlere Ränge) von z gegen
   das Maß je Zelle; Zellen ohne Streuung zählen als „nicht bestimmbar“.
K5 Erststufenbestellung neben dem Optimum (|x0 − x*| > 1 Einheit): T = 6, k = 6, 10000 Knoten gilt als „V1 reproduziert“ (32 %), wenn der Anteil zwischen 25 und 40 % liegt; liegt er
   darüber oder darunter, steht die gemessene Zahl mit der Spanne über die Instanzen, ohne Bezug auf V1.
K6 Gegenfall Fixkosten (T = 4, alle Pfade): Kontrollen NZ ≥ MS − 1e-7 und WS ≤ MS + 1e-7 in jeder Instanz (sonst Fehler). „Mäßiger Gegenfall“, wenn der Median der Lücke mit Fixkosten
   unter 1 % und das Maximum unter 15 % liegt; „großer Gegenfall“ sonst. „Fixkosten vergrößern die Lücke“, wenn der Anteil der Instanzen über 1 % mit Fixkosten mindestens doppelt so groß ist
   wie ohne und gepaart (gleiche Instanz) die Lücke in mehr als der Hälfte der Instanzen steigt.
Zahlen des Plans (Vormessungen, nur zum Vergleich in der README, nicht für die Entscheidung): Regret Fächer 0,08 gegen k = 8 1,3 bis 1,6; nächster Knoten Fächer 11,1 und 21,5 gegen 6,5
und 8,7; frisch 0,3 bis 0,5 gegen 3,2 bis 3,5; Verzerrung −14 bis −16 % (Fächer); Wahl nach kleinstem z in 9 von 9 nicht besser, in 3 schädlich; Gegenfall Median 0,21 %, über 1 % in 28 %, Maximum 9,23 %.
======================================================================================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import bve_measure as M  # noqa: E402
import bve_nz as NZ  # noqa: E402
from bve_dp import solve_dp  # noqa: E402
from bve_scenario import N_FAMILIE, family_instance  # noqa: E402

PFAD = os.path.join(ROOT, "data", "bve_tables.json")
PLAN = {
    "1": dict(forms=(1, 2, 3, 4, 8), budgets=(600, 2400), fresh_forms=(1, 3, 8)),
    "2": dict(forms=(1, 3, 8), budgets=(600,), fresh_forms=(1, 3, 8)),
    "3": dict(forms=(1, 3, 6), budgets=(600, 10000), fresh_forms=()),
}


def rechne_menge(teil: str) -> dict:
    p = PLAN[teil]
    menge = int(teil)
    out = dict(T=family_instance(menge, 0).T, inst=[], cells=[])
    for i in range(N_FAMILIE):
        t0 = time.time()
        inst = family_instance(menge, i)
        dp = solve_dp(inst)
        out["inst"].append(dict(i=i, **M.instance_meta(inst, dp)))
        for budget in p["budgets"]:
            for k in p["forms"]:
                fresh = k in p["fresh_forms"] and budget == M.BUDGET_FRISCH
                out["cells"].append(M.measure_cell(menge, i, k, budget, fresh=fresh, inst=inst, dp=dp))
        print(f"Menge {menge}, Instanz {i}: V* = {dp.V0:.3f}, x* = {dp.x0}, {time.time() - t0:.1f} s", flush=True)
    return out


def rechne_gegenfall() -> list:
    rows = []
    for i in range(NZ.N_BESTAND):
        for fix in (False, True):
            t0 = time.time()
            r = NZ.gap_record(i, fix)
            rows.append({k: (round(v, 9) if isinstance(v, float) else v) for k, v in r.items()})
            print(f"Gegenfall Instanz {i} fix={fix}: MS {r['MS']:.4f} NZ {r['NZ']:.4f} WS {r['WS']:.4f}  {time.time() - t0:.1f} s", flush=True)
    return rows


def rechne(teile) -> dict:
    out = {}
    for t in teile:
        out["gegenfall" if t == "g" else "menge" + t] = rechne_gegenfall() if t == "g" else rechne_menge(t)
    return out


def schreibe(data: dict) -> None:
    text = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    text = text.replace('},{"i":', '},\n{"i":').replace(',"menge', ',\n"menge').replace(',"gegenfall"', ',\n"gegenfall"')
    with open(PFAD, "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")


def lade() -> dict:
    if not os.path.exists(PFAD):
        return {}
    with open(PFAD, encoding="utf-8") as f:
        return json.load(f)


def abweichung(a, b, pfad="") -> list[str]:
    """Vergleich mit relativer Toleranz 1e-6 (und absolut 1e-7 für Werte nahe null); Rückgabe der Abweichungen."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{pfad}: Schlüssel {sorted(set(a) ^ set(b))}"]
        return [x for k in a for x in abweichung(a[k], b[k], f"{pfad}/{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{pfad}: Länge {len(a)} gegen {len(b)}"]
        return [x for j, (u, v) in enumerate(zip(a, b)) for x in abweichung(u, v, f"{pfad}[{j}]")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return [] if abs(a - b) <= 1e-7 + 1e-6 * max(abs(a), abs(b)) else [f"{pfad}: {a} gegen {b}"]
    return [] if a == b else [f"{pfad}: {a!r} gegen {b!r}"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--teile", default="1,2,3,g")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    teile = [t.strip() for t in args.teile.split(",") if t.strip()]
    neu = rechne(teile)
    alt = lade()
    if args.check:
        fehler = []
        for k, v in neu.items():
            fehler += abweichung(v, alt.get(k), "/" + k) if k in alt else [f"/{k}: fehlt in der Datei"]
        print("ABWEICHUNGEN:" if fehler else "OK: die Datei folgt aus der Rechnung.", *fehler[:20], sep="\n")
        return 1 if fehler else 0
    alt.update(neu)
    schreibe(alt)
    print("geschrieben:", PFAD, sorted(alt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
