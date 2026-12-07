"""Auswertung der eingefrorenen Messtabellen (`data/bve_tables.json`, erzeugt von `tools/bve_make_tables.py`).

Alle Größen in Prozent von V* (exakter Optimalwert der DP). Ein Wert je Instanz ist das Mittel über die Bäume einer Zelle; „Mittel (SE)“ ist das Mittel dieser
Instanzwerte mit Standardfehler über die 16 Instanzen einer Menge. „Gepaart“: Differenz je Instanz, danach Mittel und Standardfehler. Die Mengen 1 und 2 werden
getrennt ausgewiesen. Jede Zahl der App und der README, die aus diesen Messungen stammt, kommt aus den Funktionen dieses Moduls (und steht in tests/test_claims.py)."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from bve_stats import mean_se, spearman

PFAD = Path(__file__).resolve().parent / "data" / "bve_tables.json"
FORMEN_1 = (1, 2, 3, 4, 8)
MASSE = {"oosN": "Fortsetzung nächster Knoten", "oosF": "Fortsetzung frisch", "reg1": "Erststufen-Regret"}


@lru_cache(maxsize=1)
def load() -> dict:
    with open(PFAD, encoding="utf-8") as f:
        return json.load(f)


def zellen(menge: int) -> list[dict]:
    return load()[f"menge{menge}"]["cells"]


def instanzen(menge: int) -> list[dict]:
    return load()[f"menge{menge}"]["inst"]


def zelle(menge: int, i: int, k: int, bud: int) -> dict:
    for c in zellen(menge):
        if c["i"] == i and c["k"] == k and c["bud"] == bud:
            return c
    raise KeyError((menge, i, k, bud))


def je_instanz(menge: int, k: int, bud: int, key: str) -> np.ndarray:
    """Mittel über die Bäume der Zelle, ein Wert je Instanz (in der Reihenfolge der Instanzen)."""
    return np.array([np.mean(zelle(menge, m["i"], k, bud)[key]) for m in instanzen(menge)])


def formen(menge: int) -> tuple:
    return tuple(sorted({c["k"] for c in zellen(menge)}))


def budgets(menge: int) -> tuple:
    return tuple(sorted({c["bud"] for c in zellen(menge)}))


def n_instanzen(menge: int) -> int:
    return len(instanzen(menge))


def knoten(menge: int, k: int, bud: int) -> float:
    """Mittlere Knotenzahl der Form über die Instanzen (je Instanz ist sie fest, aber T und Budget bestimmen sie)."""
    return float(np.mean([zelle(menge, m["i"], k, bud)["nodes"] for m in instanzen(menge)]))


def form_zeile(menge: int, k: int, bud: int) -> dict:
    """Eine Zeile der Formentabelle: Knoten, Erststufen-Regret, Mehrkosten (beide Fortsetzungen, falls gemessen), Verzerrung, Anteil der Erstbestellungen mehr als eine Einheit daneben."""
    z0 = zelle(menge, 0, k, bud)
    row = dict(k=k, bud=bud, nodes=knoten(menge, k, bud))
    for key in ("reg1", "oosN", "bias") + (("oosF",) if "oosF" in z0 else ()):
        row[key] = mean_se(je_instanz(menge, k, bud, key))
    fr = daneben_je_instanz(menge, k, bud)
    row["daneben"] = (float(100 * fr.mean()), float(100 * fr.min()), float(100 * fr.max()))
    return row


def daneben_je_instanz(menge: int, k: int, bud: int, schwelle: float = 1.0) -> np.ndarray:
    """Anteil der Bäume je Instanz, deren Erstbestellung um mehr als `schwelle` Einheiten vom DP-Optimum x* abweicht."""
    out = []
    for m in instanzen(menge):
        x0 = np.array(zelle(menge, m["i"], k, bud)["x0"])
        out.append(np.mean(np.abs(x0 - m["xstar"]) > schwelle))
    return np.array(out)


def streng_geordnet(menge: int, bud: int, key: str = "reg1") -> int:
    """Zahl der Instanzen, in denen das Mittel von `key` über die Formen 1, 2, 3, 4, 8 streng aufsteigend ist (Menge 1)."""
    werte = np.array([je_instanz(menge, k, bud, key) for k in FORMEN_1])  # (Formen, Instanzen)
    return int(sum(bool(np.all(np.diff(werte[:, j]) > 0)) for j in range(werte.shape[1])))


def gepaart(menge: int, key: str, k_a: int = 1, k_b: int = 8, bud: int = 600) -> dict:
    """Gepaarte Differenz k_a minus k_b je Instanz: Mittel, Standardfehler, Zahl der Instanzen mit k_a schlechter (Differenz > 0) und Zahl der Instanzen."""
    d = je_instanz(menge, k_a, bud, key) - je_instanz(menge, k_b, bud, key)
    m, se = mean_se(d)
    return dict(mean=m, se=se, a_schlechter=int(np.sum(d > 0)), a_besser=int(np.sum(d < 0)), n=len(d))


def median_instanz(menge: int, k: int, key: str, bud: int = 600) -> float:
    return float(np.median(je_instanz(menge, k, bud, key)))


def wahl(menge: int, k: int, key: str, bud: int = 600) -> dict:
    """Wahl nach kleinstem Baum-Optimalwert z gegen das Mittel aller Bäume der Zelle, Maß `key`; Urteil nach dem vorab festgelegten Kriterium (2 SE)."""
    diffs, rhos, nicht_bestimmbar, n_x0 = [], [], 0, []
    for m in instanzen(menge):
        c = zelle(menge, m["i"], k, bud)
        z, v = np.array(c["z"]), np.array(c[key])
        diffs.append(v[int(np.argmin(z))] - v.mean())
        r = spearman(z, v)
        if np.isnan(r):
            nicht_bestimmbar += 1
        else:
            rhos.append(r)
        n_x0.append(len(set(round(x, 6) for x in c["x0"])))
    diffs = np.array(diffs)
    m, se = mean_se(diffs)
    urteil = "schädlich" if m > 2 * se else ("nützlich" if m < -2 * se else "unwirksam")
    return dict(mean=m, se=se, schlechter=int(np.sum(diffs > 1e-9)), besser=int(np.sum(diffs < -1e-9)), gleich=int(np.sum(np.abs(diffs) <= 1e-9)),
                n=len(diffs), urteil=urteil, rho_mean=float(np.mean(rhos)), rho_median=float(np.median(rhos)), rho_min=float(np.min(rhos)), rho_max=float(np.max(rhos)),
                rho_positiv=int(np.sum(np.array(rhos) > 0)), rho_n=len(rhos), nicht_bestimmbar=nicht_bestimmbar, x0_verschieden=float(np.mean(n_x0)),
                x0_min=int(np.min(n_x0)), x0_max=int(np.max(n_x0)))


# ---- Gegenfall: Wert der Mehrstufigkeit gegen NZ ------------------------------------------------------------------------------------

def gegenfall_zeilen(fix: bool) -> list[dict]:
    return [r for r in load()["gegenfall"] if r["fix"] == fix]


def luecke(r: dict) -> float:
    """(NZ − MS)/MS in Prozent."""
    return 100.0 * (r["NZ"] - r["MS"]) / r["MS"]


def info_luecke(r: dict) -> float:
    """(MS − WS)/MS in Prozent."""
    return 100.0 * (r["MS"] - r["WS"]) / r["MS"]


def gegenfall(fix: bool, teilmenge: str = "alle") -> dict:
    """Verteilung der Lücke NZ gegen MS. Teilmengen: alle, markov (ρ > 0), unabhängig (ρ = 0)."""
    rows = gegenfall_zeilen(fix)
    if teilmenge == "markov":
        rows = [r for r in rows if r["rho"] > 0]
    elif teilmenge == "unabhaengig":
        rows = [r for r in rows if r["rho"] == 0]
    g = np.array([luecke(r) for r in rows])
    info = np.array([info_luecke(r) for r in rows])
    return dict(n=len(g), median=float(np.median(g)), q90=float(np.percentile(g, 90)), max=float(g.max()), ueber_01=int(np.sum(g > 0.1)), ueber_1=int(np.sum(g > 1.0)),
                ueber_5=int(np.sum(g > 5.0)), gleich=int(np.sum(np.abs(g) < 1e-7)), info_median=float(np.median(info)))


def gegenfall_kontrollen() -> dict:
    """NZ ≥ MS und WS ≤ MS in jeder Instanz (Toleranz 1e-7 relativ)."""
    rows = load()["gegenfall"]
    return dict(nz_ok=all(r["NZ"] >= r["MS"] * (1 - 1e-7) for r in rows), ws_ok=all(r["WS"] <= r["MS"] * (1 + 1e-7) for r in rows), n=len(rows))


def gegenfall_gepaart() -> dict:
    """Gleiche Instanz ohne und mit Fixkosten: in wie vielen Instanzen steigt die Lücke, Median der Differenz (Prozentpunkte)."""
    basis = {r["i"]: luecke(r) for r in gegenfall_zeilen(False)}
    mit = {r["i"]: luecke(r) for r in gegenfall_zeilen(True)}
    d = np.array([mit[i] - basis[i] for i in sorted(basis)])
    return dict(steigt=int(np.sum(d > 1e-7)), sinkt=int(np.sum(d < -1e-7)), n=len(d), median=float(np.median(d)))


def groesste_luecken(fix: bool, n: int = 3) -> list[dict]:
    rows = sorted(gegenfall_zeilen(fix), key=luecke, reverse=True)[:n]
    return [dict(i=r["i"], luecke=luecke(r), F=r["F"], L=r["L"], rho=r["rho"]) for r in rows]
