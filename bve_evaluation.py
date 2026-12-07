"""Einstellungen, Zusammenfassungen und Verdikte der Experimente.

* `Settings`: alle Regler der App (hashbar, damit `st.cache_data` darauf schlüsseln kann).
* Zusammenfassungen (`*_ref`, `*_tabelle`, `live_*_summary`): rechnen aus den eingefrorenen Tabellen (`bve_tables`) bzw. aus den Live-Ergebnissen (`bve_live`) genau die
  Zahlen, die die Verdikte nennen. Jede dieser Zahlen steht in `tests/test_claims.py`.
* `verdict_*`: **reine Funktionen** (Art, Text); sie bekommen nur Zahlen und lesen keine Datei. Die App ruft `st.<Art>(Text)`; `tests/test_verdicts.py` prüft jeden Zweig und jede
  genannte Zahl an von Hand gesetzten Werten.

Zahlen im Text mit Dezimalkomma (`de`); Prozent immer „in Prozent von V*“ (V* = exakter Optimalwert der DP), Ausnahme Experiment 1 (Prozent der MS-Kosten)."""

import math
from dataclasses import dataclass

import numpy as np

import bve_constants as C
import bve_tables as TB
from bve_stats import mean_se

KLEIN = 0.5   # Erststufen-Regret unter dieser Schwelle (Prozent von V*) in allen Formen heißt im Verdikt „kein praktischer Unterschied“


def de(x: float, nd: int = 1) -> str:
    """Zahl mit Dezimalkomma und echtem Minuszeichen; nan als „nicht bestimmbar“."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "nicht bestimmbar"
    return f"{x:.{nd}f}".replace("-", "−").replace(".", ",")


def form_name(k: int) -> str:
    return "k = 1 (Fächer)" if k == 1 else f"k = {k}"


@dataclass(frozen=True)
class Settings:
    inst_nr: int = C.DEFAULT_INST
    form_k: int = C.DEFAULT_FORM
    budget: int = C.DEFAULT_BUDGET
    tree_seed: int = C.DEFAULT_TREE_SEED
    eg_fassung: str = C.DEFAULT_EG_FASSUNG
    eg_inst: int = C.DEFAULT_EG_INST
    sz_T: int = C.DEFAULT_SZ_T
    sz_b: int = C.DEFAULT_SZ_B
    sz_k: int = C.DEFAULT_SZ_K
    fortsetzung: str = C.DEFAULT_FORTSETZUNG
    frisch_pfade: int = C.DEFAULT_FRISCH
    wahl_mass: str = C.DEFAULT_WAHL_MASS
    wahl_n: int = C.DEFAULT_WAHL_N
    nd_n: int = C.DEFAULT_ND_N


# ======================================================================================================================================
# Experiment 1: Eingang (eingefroren)
# ======================================================================================================================================

def eingang_instanz(fix: bool, nr: int) -> dict:
    """Die gewählte Instanz (Nr. 1 bis 72) mit oder ohne Fixkosten: Lücke NZ gegen MS und Informationslücke, beide in Prozent der MS-Kosten."""
    r = next(r for r in TB.gegenfall_zeilen(fix) if r["i"] == nr - 1)
    return dict(luecke=TB.luecke(r), info=TB.info_luecke(r), L=r["L"], rho=r["rho"], F=r["F"])


def eingang_punkte() -> dict:
    """Je Fassung die Liste (Index, Lücke) aller Instanzen für das Streudiagramm."""
    return {fix: [(r["i"], TB.luecke(r)) for r in TB.gegenfall_zeilen(fix)] for fix in (False, True)}


def eingang_tabelle() -> list[dict]:
    """Zeilen der Tabelle: Fassung × Teilmenge (alle, Markov-Nachfrage ρ > 0, stufenweise unabhängig ρ = 0)."""
    rows = []
    for fix in (False, True):
        for tm, name in (("alle", "alle Instanzen"), ("markov", "Markov-Nachfrage (ρ > 0)"), ("unabhaengig", "stufenweise unabhängig (ρ = 0)")):
            rows.append(dict(fix=fix, teil=name, **TB.gegenfall(fix, tm)))
    return rows


def verdict_eingang(fix: bool, inst: dict, stat: dict) -> tuple[str, str]:
    """Verdikt Experiment 1. `inst`: luecke, info der gewählten Instanz; `stat`: Kennzahlen aller Instanzen der Fassung (`TB.gegenfall`)."""
    kind = "warning" if inst["luecke"] > 1.0 else "info"
    text = (f"Auf dieser Instanz kostet die Neuplanung zweistufig (NZ) **{de(inst['luecke'], 2)} %** mehr als die mehrstufige Lösung (MS). "
            f"Über alle {stat['n']} Instanzen {'mit' if fix else 'ohne'} Fixkosten: Median {de(stat['median'], 2)} %, "
            f"in {stat['ueber_1']} Instanzen über 1 %, in {stat['ueber_5']} über 5 %, größte Lücke {de(stat['max'], 1)} %.")
    if inst["luecke"] < 0.1 and inst["info"] >= 1.0:
        text += (f" Die Informationslücke zum Wait-and-see beträgt hier {de(inst['info'], 1)} %, die Lücke zu NZ nur {de(inst['luecke'], 2)} %: "
                 "Wissen vorab wäre viel wert, aber das ist nicht der Wert mehrstufigen Planens gegen Neuplanung.")
    text += " Gilt für T = 4, höchstens 3 Ausprägungen je Stufe und NZ mit allen Pfaden; andere zweistufige Varianten sind nicht gemessen."
    return kind, text


# ======================================================================================================================================
# Experiment 2: Größe (live)
# ======================================================================================================================================

def verdict_groesse(res: dict) -> tuple[str, str]:
    """Verdikt Experiment 2: Knotenzahl, ob in der App gelöst wird, LP-Spalten; die Wanduhr steht nicht im Verdikt."""
    head = f"b = {res['b']}, T = {res['T']}, k = {res['k']}: **{res['nodes']} Knoten**"
    if res["gelost"]:
        return "info", (f"{head}, gelöst als ein LP mit {res['cols']} Spalten. Groß heißt hier nicht schwer: gelöst wird ein einziges lineares Programm; "
                        "ob und wann es mit mehr Zustandsdimensionen schwer wird, ist hier nicht gemessen.")
    return "warning", (f"{head}: über der Grenze von {C.MAX_LP_KNOTEN} Knoten, die App löst diesen Baum nicht und zählt nur. "
                       "Die Zahl folgt der Formel; ob der Baum lösbar ist, ist damit nicht gesagt.")


# ======================================================================================================================================
# Experiment 3: Form (live + eingefroren)
# ======================================================================================================================================

def live_formen_summary(live: dict) -> dict:
    """Je Form: Knoten, Mittel und Standardfehler des Erststufen-Regrets über die gezogenen Bäume, Verzerrung, Mehrkosten (nächster Knoten), Anteil Erstbestellung mehr als
    eine Einheit neben dem Optimum x*."""
    xstar = live["meta"]["xstar"]
    out = {}
    for k, d in live["formen"].items():
        reg, se = mean_se(d["reg1"])
        out[k] = dict(nodes=d["nodes"], reg=reg, se=se, bias=float(np.mean(d["bias"])), oosN=float(np.mean(d["oosN"])), n=len(d["reg1"]),
                      daneben=float(100 * np.mean(np.abs(np.array(d["x0"]) - xstar) > 1.0)))
    return out


def formen_ref(menge: int, bud: int) -> dict | None:
    """Eingefrorene Referenz für die Form-Tabelle: Mittel des Erststufen-Regrets je Form (mit Standardfehler) über die 16 Instanzen, Fächer gegen k = 8 gepaart; None, wenn nicht gemessen."""
    if bud not in TB.budgets(menge) or 1 not in TB.formen(menge) or 8 not in TB.formen(menge):
        return None
    reg = {k: TB.form_zeile(menge, k, bud)["reg1"] for k in TB.formen(menge)}
    g = TB.gepaart(menge, "reg1", 1, 8, bud)
    out = dict(menge=menge, bud=bud, n=g["n"], reg=reg, f1_besser=g["a_besser"], diff=g["mean"], diff_se=g["se"])
    if menge == 1:
        out["streng"] = TB.streng_geordnet(1, bud)
    return out


def verdict_formen(summary: dict, ref: dict | None) -> tuple[str, str]:
    """Verdikt Experiment 3 (Entscheidung jetzt). `summary`: `live_formen_summary`; `ref`: `formen_ref` oder None."""
    s1, s8 = summary[1], summary[8]
    mx = max(v["reg"] for v in summary.values())
    zahl = f"(je {s1['n']} gezogene Bäume; Knoten: Fächer {s1['nodes']}, k = 8 {s8['nodes']})"
    if mx < KLEIN:
        kind = "info"
        text = (f"**Für die Entscheidung jetzt** ist auf dieser Instanz kein praktischer Unterschied zu sehen: der Erststufen-Regret liegt in allen Formen unter {de(KLEIN, 1)} % "
                f"(Fächer {de(s1['reg'], 2)} %, k = 8 {de(s8['reg'], 2)} %) {zahl}.")
    elif s1["reg"] < s8["reg"]:
        kind = "success"
        text = f"**Für die Entscheidung jetzt** ist auf dieser Instanz der Fächer besser: Erststufen-Regret {de(s1['reg'], 2)} % gegen {de(s8['reg'], 2)} % bei k = 8 {zahl}."
    else:
        kind = "warning"
        text = (f"**Für die Entscheidung jetzt** ist auf dieser Instanz der Fächer nicht besser: Erststufen-Regret {de(s1['reg'], 2)} % gegen {de(s8['reg'], 2)} % bei k = 8 {zahl}. "
                "Das ist eine Instanz; die Mittel über die Instanzen stehen darunter.")
    if ref:
        text += (f" Eingefroren, Mittel über die {ref['n']} Instanzen von Menge {ref['menge']} bei {ref['bud']} Knoten: Fächer {de(ref['reg'][1][0], 2)} % gegen {de(ref['reg'][8][0], 2)} % bei k = 8; "
                 f"der Fächer ist in {ref['f1_besser']} von {ref['n']} Instanzen besser.")
        if "streng" in ref:
            text += f" Die Reihenfolge der fünf Formen ist nur in {ref['streng']} von {ref['n']} Instanzen streng aufsteigend."
    text += " Gilt für dieses Vehikel, T = 8, gezogene Bäume."
    return kind, text


# ======================================================================================================================================
# Experiment 4: Fortsetzung (live + eingefroren)
# ======================================================================================================================================

def fortsetzung_tab(bud: int = 600) -> dict:
    """Eingefroren: je Menge (1 und 2) und Maß (reg1, oosN, oosF) je Form (Mittel, SE) über die 16 Instanzen, nur gemessene Zellen."""
    tab = {}
    for m in (1, 2):
        tab[m] = {}
        for key in ("oosN", "oosF", "reg1"):
            ks = [k for k in TB.formen(m) if key in TB.zelle(m, 0, k, bud)]
            tab[m][key] = {k: mean_se(TB.je_instanz(m, k, bud, key)) for k in ks}
    return tab


def fortsetzung_ref(menge: int, bud: int = 600) -> dict:
    """Zahlen für das Verdikt: Mittel Fächer und k = 8 unter beiden Fortsetzungen, gepaarte Zählung (Fächer besser bzw. schlechter)."""
    gN = TB.gepaart(menge, "oosN", 1, 8, bud)
    gF = TB.gepaart(menge, "oosF", 1, 8, bud)
    z = lambda key, k: mean_se(TB.je_instanz(menge, k, bud, key))[0]  # noqa: E731
    return dict(menge=menge, n=gN["n"], N1=z("oosN", 1), N8=z("oosN", 8), F1=z("oosF", 1), F8=z("oosF", 8), N_schlechter=gN["a_schlechter"], F_besser=gF["a_besser"],
                N1_med=TB.median_instanz(menge, 1, "oosN", bud), N8_med=TB.median_instanz(menge, 8, "oosN", bud))


def verdict_fortsetzung(res: dict, ref: dict) -> tuple[str, str]:
    """Verdikt Experiment 4. `res`: Ergebnis von `live_fortsetzung` (fortsetzung, k, mehrkosten, se, n_pfade); `ref`: `fortsetzung_ref`."""
    live = (f"Mit der Fortsetzung **{res['fortsetzung']}** kostet der Baum der Form {form_name(res['k'])} auf dieser Instanz {de(res['mehrkosten'], 2)} % (Standardfehler {de(res['se'], 2)}) "
            f"mehr als die exakte Politik, gepaart auf {res['n_pfade']} Pfaden.")
    umgekehrt = ref["N1"] > ref["N8"] and ref["F1"] < ref["F8"]
    vgl = (f" Eingefroren, Mittel über {ref['n']} Instanzen von Menge {ref['menge']}: nächster Knoten Fächer {de(ref['N1'], 1)} % gegen {de(ref['N8'], 1)} % bei k = 8 "
           f"(Median je Instanz {de(ref['N1_med'], 1)} gegen {de(ref['N8_med'], 1)} %; Fächer schlechter in {ref['N_schlechter']} von {ref['n']}); "
           f"frisch Fächer {de(ref['F1'], 1)} % gegen {de(ref['F8'], 1)} % (Fächer besser in {ref['F_besser']} von {ref['n']}).")
    if umgekehrt:
        vgl += " Die Rangfolge der Formen hängt also von der Fortsetzung ab."
    else:
        vgl += " In dieser Menge kehrt sich die Rangfolge nicht um."
    return ("info" if umgekehrt else "warning"), live + vgl + " Andere Fortsetzungen sind nicht gemessen."


# ======================================================================================================================================
# Experiment 5: Wahl nach kleinstem Baumwert (live + eingefroren)
# ======================================================================================================================================

def live_wahl_summary(live: dict) -> dict:
    """Zahlen aus `live_wahl`: Güte des Baums mit kleinstem z, Mittel, Differenz, Rangkorrelation, Zahl verschiedener Erstbestellungen."""
    g, j = live["guete"], live["j_min"]
    return dict(n=len(g), guete_min=float(g[j]), mean=float(g.mean()), diff=float(g[j] - g.mean()), rho=float(live["rho"]), mass=live["mass"],
                x0_verschieden=len(set(round(float(x), 6) for x in live["x0"])))


def verdict_wahl_live(s: dict) -> tuple[str, str]:
    """Verdikt Experiment 5, live: der Baum mit kleinstem Optimalwert z gegen das Mittel aller gezogenen Bäume."""
    if s["x0_verschieden"] == 1:
        return "info", (f"Alle {s['n']} Bäume bestellen jetzt dasselbe: die Wahl nach z ändert an der Entscheidung nichts (Güte aller Bäume im Mittel {de(s['mean'], 2)} %).")
    rho = f"Rangkorrelation z gegen Güte in dieser Zelle: {de(s['rho'], 2)}." if not math.isnan(s["rho"]) else "Rangkorrelation: nicht bestimmbar (ein Maß ohne Streuung)."
    if s["diff"] > 1e-9:
        kind, wert = "warning", f"{de(s['diff'], 2)} Punkte **schlechter** als"
    elif s["diff"] < -1e-9:
        kind, wert = "success", f"{de(-s['diff'], 2)} Punkte besser als"
    else:
        kind, wert = "info", "gleich gut wie"
    return kind, (f"Der Baum mit dem kleinsten Optimalwert z hat die Güte {de(s['guete_min'], 2)} % ({s['mass']}, in % von V*), das ist {wert} das Mittel aller {s['n']} Bäume ({de(s['mean'], 2)} %). "
                  f"{rho} Das ist eine Zelle; die Tabelle darunter fasst 16 Instanzen je Zelle zusammen.")


def wahl_tabelle() -> list[dict]:
    """Eingefroren (Menge 2, 16 Instanzen, Budget 600): 3 Formen × 3 Maße = 9 Kombinationen."""
    rows = []
    for k in (1, 3, 8):
        for key in ("oosN", "oosF", "reg1"):
            rows.append(dict(k=k, key=key, mass=TB.MASSE[key], **TB.wahl(2, k, key)))
    return rows


def verdict_wahl_tabelle(rows: list[dict]) -> tuple[str, str]:
    """Verdikt der eingefrorenen Tabelle: in wie vielen Kombinationen war die Wahl nach kleinstem z nicht besser als ein beliebiger Baum, in wie vielen schädlich."""
    n = len(rows)
    nicht_besser = [r for r in rows if r["mean"] >= 0]
    besser = [r for r in rows if r["mean"] < 0]
    schaedlich = [r for r in rows if r["urteil"] == "schädlich"]
    nuetzlich = sum(1 for r in rows if r["urteil"] == "nützlich")
    unwirksam = sum(1 for r in rows if r["urteil"] == "unwirksam")
    pos = sum(r["rho_positiv"] for r in rows)
    zellen = sum(r["rho_n"] for r in rows)
    rho_max = max(r["rho_max"] for r in rows)
    text = f"Die Wahl nach kleinstem Optimalwert war in {len(nicht_besser)} von {n} Kombinationen (Form × Maß) im Mittel über {rows[0]['n']} Instanzen nicht besser als ein beliebiger Baum"
    if besser:
        text += (f" (in den übrigen {len(besser)}: {de(min(r['mean'] for r in besser), 2)} bis {de(max(r['mean'] for r in besser), 2)} Punkte, "
                 f"{'nicht unterscheidbar' if all(r['urteil'] == 'unwirksam' for r in besser) else 'siehe Tabelle'})")
    text += f"; in {len(schaedlich)} lag sie über zwei Standardfehler daneben"
    if schaedlich:
        text += f" ({de(min(r['mean'] for r in schaedlich), 2)} bis {de(max(r['mean'] for r in schaedlich), 2)} Punkte schlechter)"
    text += f", in {unwirksam} war der Unterschied nicht von null zu unterscheiden, in {nuetzlich} war die Wahl nützlich (unter −2 Standardfehlern). "
    text += (f"Der Baumwert ist kein Gütezeichen, aber auch nicht immer gegenläufig: in {pos} von {zellen} Zellen ist die Rangkorrelation positiv (bis {de(rho_max, 2)}). "
             "Gilt für gezogene Bäume gleicher Form, T = 8, Menge 2.")
    return ("warning" if schaedlich else "info"), text


# ======================================================================================================================================
# Experiment 6: Nested Distance (live, exakt)
# ======================================================================================================================================

def verdict_nested(res: dict) -> tuple[str, str]:
    """Verdikt Experiment 6 aus `bve_hand.nested_beispiel`: Abstand der Pfadverteilungen gegen Nested Distance, Optimalwerte der beiden Bäume."""
    n = res["n"]
    w, nd, va, vb = float(res["wasserstein"]), float(res["nested"]), float(res["v_a"]), float(res["v_b"])
    kopf = "Die Pfadverteilungen liegen bei diesem n **fast** gleich" if n >= 10 else "Der Abstand der Pfadverteilungen ist bei diesem n noch nicht klein"
    text = (f"{kopf}: Wasserstein-Abstand 1/{n} = {de(w, 3)}. Die Nested Distance beträgt {de(nd, 3)}, "
            f"weil der Baum B in Stufe 1 den Zweig verrät. Optimalwert in A: {de(va, 0)}, in B: {de(vb, 0)}; der Unterschied {de(abs(va - vb), 0)} liegt "
            f"{'über' if abs(va - vb) > w else 'nicht über'} dem Wasserstein-Abstand und {'nicht über' if abs(va - vb) <= nd else 'über'} der Nested Distance.")
    if abs(va - vb) <= w:
        text += " Für n = 1 ist das kein Widerspruch: der Abstand der Pfadverteilungen ist dort schon so groß."
    text += " Konstruiertes Beispiel; wie oft gezogene Bäume so weit auseinanderliegen, ist nicht gemessen."
    return ("success" if abs(va - vb) > w else "info"), text


# ======================================================================================================================================
# Tabellen der README (Markdown; dieselben Funktionen prüft tests/test_claims.py gegen die README, Zeile für Zeile)
# ======================================================================================================================================

def _ms(pair, nd: int = 2) -> str:
    return f"{de(pair[0], nd)} ({de(pair[1], nd)})"


def md_formen(menge: int) -> str:
    """Formentabelle einer Menge: je Budget und Form Knoten, Erststufen-Regret, Mehrkosten (beide Fortsetzungen), Verzerrung, Anteil der Erstbestellungen mehr als eine Einheit daneben (Spanne über die Instanzen)."""
    head = ("| Budget | Form | Knoten | Erststufen-Regret | Mehrkosten nächster Knoten | Mehrkosten frisch | Verzerrung z − V* | Erstbestellung mehr als 1 daneben |\n"
            "|---|---|---|---|---|---|---|---|")
    rows = [head]
    for bud in TB.budgets(menge):
        for k in TB.formen(menge):
            r = TB.form_zeile(menge, k, bud)
            frisch = _ms(r["oosF"]) if "oosF" in r else "–"
            rows.append(f"| {bud} | {form_name(k)} | {de(r['nodes'], 0)} | {_ms(r['reg1'], 2)} | {_ms(r['oosN'], 1)} | {frisch} | {_ms(r['bias'], 1)} | "
                        f"{de(r['daneben'][0], 0)} % [{de(r['daneben'][1], 0)}; {de(r['daneben'][2], 0)}] |")
    return "\n".join(rows)


def md_wahl() -> str:
    """Tabelle der Wahl nach kleinstem Baum-Optimalwert (Menge 2)."""
    rows = ["| Form | Güte gemessen als | Wahl nach kleinstem z minus Mittel (Punkte) | schlechter / besser / gleich | Urteil | Rangkorrelation je Zelle: Mittel, Spanne, positiv |", "|---|---|---|---|---|---|"]
    for r in wahl_tabelle():
        rows.append(f"| {form_name(r['k'])} | {r['mass']} | {de(r['mean'], 2)} (SE {de(r['se'], 2)}) | {r['schlechter']} / {r['besser']} / {r['gleich']} | {r['urteil']} | "
                    f"{de(r['rho_mean'], 2)}, {de(r['rho_min'], 2)} bis {de(r['rho_max'], 2)}, {r['rho_positiv']} von {r['rho_n']} |")
    return "\n".join(rows)


def md_gegenfall() -> str:
    """Tabelle des Gegenfalls: Lücke NZ gegen MS in Prozent der MS-Kosten, je Fassung und Teilmenge."""
    rows = ["| Fassung | Teilmenge | Instanzen | Median | Q90 | Maximum | über 0,1 % | über 1 % | über 5 % | exakt gleich | Informationslücke, Median |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in eingang_tabelle():
        rows.append(f"| {'mit Fixkosten' if r['fix'] else 'ohne Fixkosten'} | {r['teil']} | {r['n']} | {de(r['median'], 2)} % | {de(r['q90'], 2)} % | {de(r['max'], 2)} % | "
                    f"{r['ueber_01']} | {r['ueber_1']} | {r['ueber_5']} | {r['gleich']} | {de(r['info_median'], 1)} % |")
    return "\n".join(rows)


def md_menge3() -> str:
    """Erstbestellung neben dem Optimum bei T = 6 (Menge 3): Anteil der Bäume mit |x₀ − x*| > 1, Mittel über 16 Instanzen und Spanne."""
    rows = ["| Budget | Form | Knoten | Erstbestellung mehr als 1 daneben | Erststufen-Regret |", "|---|---|---|---|---|"]
    for bud in TB.budgets(3):
        for k in TB.formen(3):
            r = TB.form_zeile(3, k, bud)
            rows.append(f"| {bud} | {form_name(k) if k != 6 else 'k = 6 (schmal-tief)'} | {de(r['nodes'], 0)} | {de(r['daneben'][0], 0)} % [{de(r['daneben'][1], 0)}; {de(r['daneben'][2], 0)}] | {_ms(r['reg1'], 2)} % |")
    return "\n".join(rows)
