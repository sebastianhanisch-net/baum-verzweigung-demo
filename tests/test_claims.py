"""Aussagen: jede Zahl der README und der App steht hier, mit ihrer Voraussetzung.

Aufbau: (1) Zahlen der Handbeispiele und des Modells (exakt, in Brüchen), (2) Zahlen der eingefrorenen Messung (aus `data/bve_tables.json` über die Auswertung von
`bve_tables`/`bve_evaluation`, im Satz mit der Voraussetzung), (3) die README und die App nennen diese Zahlen wörtlich (die Texte werden gelesen, nicht nachgebaut).
Alle Prozentwerte der Experimente 3 bis 5 sind Prozent von V* (exakter Optimalwert der DP); Experiment 1 nennt Prozent der Kosten der mehrstufigen Lösung."""

from fractions import Fraction as Fr
from pathlib import Path

import pytest

import bve_constants as C
import bve_evaluation as E
import bve_hand
import bve_tables as TB
from bve_stats import mean_se
from bve_tree import n_nodes, shape_branching

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
de = E.de


# ---- (1) Handbeispiele ----------------------------------------------------------------------------------------------------------------
def test_tiny_stock_fan_bias_is_minus_11_over_46():
    """Winzbestand, T = 2, Nachfrage 0 oder 2 mit je 1/2, c = 1/10, h = 1, b = 3: voller Baum 23/10, Fächer 7/4, Verzerrung −11/46 = −23,9 %, Erststufen-Regret 0."""
    w = bve_hand.winzbestand()
    assert w["v_full"] == Fr(23, 10) and w["v_fan"] == Fr(7, 4)
    assert w["bias"] == Fr(-11, 46) and de(float(100 * w["bias"]), 1) == "−23,9"
    assert w["regret"] == 0


def test_fixed_cost_counterexample_with_two_stages_nz_costs_4_against_3():
    """Fixkosten 1 je Bestellung, T = 2, Nachfrage 0 (3/4) oder 2 (1/4), c = 1/10, h = 1/2, b = 4: MS 3, NZ 4, Optimum des Fächers 203/80; ohne Fixkosten ist die Lücke 0."""
    b = bve_hand.fixkosten_beispiel()
    assert (b["ms"], b["nz"], b["fan"]) == (3, 4, Fr(203, 80)) and b["x_fan"] == [0]
    assert bve_hand.fixkosten_beispiel(Fr(0))["gap"] == 0


@pytest.mark.parametrize("n", [1, 2, 5, 10, 100])
def test_nested_distance_example_values(n):
    """Beispiel A/B: Wasserstein-Abstand 1/n, Nested Distance 1 + 1/n, Optimalwerte 1 (A) und 0 (B); der Unterschied 1 liegt über 1/n für n > 1 und unter 1 + 1/n."""
    r = bve_hand.nested_beispiel(n)
    assert r["wasserstein"] == Fr(1, n) and r["nested"] == 1 + Fr(1, n) and (r["v_a"], r["v_b"]) == (1, 0)
    assert r["schranke_nested"] and r["schranke_wasserstein"] == (n == 1)


# ---- Modell: Knotenzahlen und feste Größen ----------------------------------------------------------------------------------------------
def test_node_counts_of_the_forms_are_not_equal():
    """T = 8: Fächer 593 gegen k = 8 mit 511 Knoten bei Budget 600; 2393 gegen 1714 bei Budget 2400."""
    assert [shape_branching(8, k, 600)[1] for k in (1, 8)] == [593, 511]
    assert [shape_branching(8, k, 2400)[1] for k in (1, 8)] == [2393, 1714]


def test_size_examples():
    assert n_nodes([3] * 8) == 9841 and n_nodes([3] * 3 + [1] * 5) == 175


def test_fixed_design_sizes():
    assert (C.INST_MAX, C.EG_INST_MAX, C.LIVE_TREES, C.LIVE_PATHS_N, C.MAX_LP_KNOTEN) == (32, 72, 10, 300, 12000)
    import bve_measure as M
    assert (M.N_TREES, M.N_PATHS_N, M.N_PATHS_F, M.BUDGET_FRISCH) == (12, 300, 40, 600)


# ---- (2) Eingefrorene Messung: Menge 1 und 2 (T = 8, 16 Instanzen je Menge, 12 Bäume je Zelle, Prozent von V*) ---------------------------------
def _mw(menge, k, bud, key):
    """Mittel über die Instanzen des Mittels über die Bäume (die Zahl der Tabellen)."""
    return TB.form_zeile(menge, k, bud)[key][0]


def _plus(x, nd=2):
    return "+" + de(x, nd)


def test_k1_entscheidung_jetzt():
    """K1 (vor den Läufen festgelegt): Erststufen-Regret und Fortsetzung frisch, Fächer gegen k = 8, in beiden Mengen: Fächer in mindestens 14 von 16 Instanzen besser und die gepaarte
    Differenz unter −2 Standardfehlern. Gilt für T = 8, gezogene Bäume, 600 Knoten, ein Artikel."""
    for menge in (1, 2):
        for key in ("reg1", "oosF"):
            g = TB.gepaart(menge, key)
            assert g["a_besser"] >= 14 and g["mean"] < -2 * g["se"], (menge, key)
    g1, g2, g3 = TB.gepaart(1, "reg1"), TB.gepaart(2, "reg1"), TB.gepaart(1, "reg1", bud=2400)
    zeile = (f"Menge 1: {de(_mw(1, 1, 600, 'reg1'), 2)} % gegen {de(_mw(1, 8, 600, 'reg1'), 2)} %, gepaart {de(g1['mean'], 2)} Punkte (Standardfehler {de(g1['se'], 2)}), Fächer besser in {g1['a_besser']} von {g1['n']} Instanzen; "
             f"Menge 2: {de(_mw(2, 1, 600, 'reg1'), 2)} % gegen {de(_mw(2, 8, 600, 'reg1'), 2)} %, {de(g2['mean'], 2)} ({de(g2['se'], 2)}), {g2['a_besser']} von {g2['n']}. "
             f"Bei 2400 Knoten (Menge 1): {de(_mw(1, 1, 2400, 'reg1'), 2)} % gegen {de(_mw(1, 8, 2400, 'reg1'), 2)} %, {de(g3['mean'], 2)} ({de(g3['se'], 2)}), {g3['a_besser']} von {g3['n']}.")
    assert zeile in README


def test_k1_fortsetzung_frisch():
    """Fortsetzung frisch, 600 Knoten, 40 Pfade mit gemeinsamen Zufallszahlen: Mehrkosten des Fächers gegen k = 8 je Menge."""
    g1, g2 = TB.gepaart(1, "oosF"), TB.gepaart(2, "oosF")
    zeile = (f"Menge 1 {de(_mw(1, 1, 600, 'oosF'), 2)} % gegen {de(_mw(1, 8, 600, 'oosF'), 2)} %, gepaart {de(g1['mean'], 2)} ({de(g1['se'], 2)}), {g1['a_besser']} von {g1['n']}; "
             f"Menge 2 {de(_mw(2, 1, 600, 'oosF'), 2)} % gegen {de(_mw(2, 8, 600, 'oosF'), 2)} %, {de(g2['mean'], 2)} ({de(g2['se'], 2)}), {g2['a_besser']} von {g2['n']}.")
    assert zeile in README


def test_k2_naechster_knoten_kehrt_um():
    """K2: Fortsetzung nächster Knoten (300 Pfade), Fächer gegen k = 8, 600 Knoten: Fächer in mindestens 12 von 16 Instanzen schlechter und die gepaarte Differenz über +2 Standardfehlern, in beiden Mengen.
    Das gilt für diese eine von mehreren möglichen Fortsetzungen."""
    for menge in (1, 2):
        g = TB.gepaart(menge, "oosN")
        assert g["a_schlechter"] >= 12 and g["mean"] > 2 * g["se"], menge
    g1, g2, g3 = TB.gepaart(1, "oosN"), TB.gepaart(2, "oosN"), TB.gepaart(1, "oosN", bud=2400)
    m = lambda menge, k, bud=600: TB.median_instanz(menge, k, "oosN", bud)  # noqa: E731
    zeile = (f"Menge 1 {de(_mw(1, 1, 600, 'oosN'), 1)} % gegen {de(_mw(1, 8, 600, 'oosN'), 1)} %, gepaart {_plus(g1['mean'])} ({de(g1['se'], 2)}), Fächer schlechter in {g1['a_schlechter']} von {g1['n']}, "
             f"Median je Instanz {de(m(1, 1), 1)} gegen {de(m(1, 8), 1)} %; "
             f"Menge 2 {de(_mw(2, 1, 600, 'oosN'), 1)} % gegen {de(_mw(2, 8, 600, 'oosN'), 1)} %, {_plus(g2['mean'])} ({de(g2['se'], 2)}), {g2['a_schlechter']} von {g2['n']}, Median {de(m(2, 1), 1)} gegen {de(m(2, 8), 1)} %. "
             f"Bei 2400 Knoten (Menge 1): {de(_mw(1, 1, 2400, 'oosN'), 1)} % gegen {de(_mw(1, 8, 2400, 'oosN'), 1)} %, {_plus(g3['mean'])} ({de(g3['se'], 2)}), {g3['a_schlechter']} von {g3['n']}.")
    assert zeile in README


def test_knotenzahl_erklaert_vorsprung_nicht():
    """Menge 1: der Fächer mit 593 Knoten schlägt beim Erststufen-Regret k = 8 mit 1714 Knoten; unter nächstem Knoten gewinnt k = 8 mit weniger Knoten, bei beiden Budgets."""
    assert TB.knoten(1, 1, 600) == 593 and TB.knoten(1, 8, 600) == 511 and TB.knoten(1, 1, 2400) == 2393 and TB.knoten(1, 8, 2400) == 1714
    assert _mw(1, 1, 600, "reg1") < _mw(1, 8, 2400, "reg1")
    for bud in (600, 2400):
        assert TB.knoten(1, 8, bud) < TB.knoten(1, 1, bud) and _mw(1, 8, bud, "oosN") < _mw(1, 1, bud, "oosN")
    assert (f"der Fächer mit 593 Knoten (Regret {de(_mw(1, 1, 600, 'reg1'), 2)} %) schlägt k = 8 mit 1714 Knoten ({de(_mw(1, 8, 2400, 'reg1'), 2)} %)") in README


def test_k3_verzerrung_faecher():
    """K3: das Instanzmittel der Verzerrung (z − V*)/V* des Fächers ist in jeder Instanz negativ (Menge 1 bis 3, alle Budgets), und in Menge 1 unterscheidet es sich zwischen 600 und 2400 Knoten um weniger als zwei (größere) Standardfehler."""
    for menge, buds in ((1, (600, 2400)), (2, (600,)), (3, (600, 10000))):
        for bud in buds:
            assert TB.je_instanz(menge, 1, bud, "bias").max() < 0, (menge, bud)
    a, b = TB.form_zeile(1, 1, 600)["bias"], TB.form_zeile(1, 1, 2400)["bias"]
    assert abs(a[0] - b[0]) < 2 * max(a[1], b[1])
    zeile = (f"Fächer {de(a[0], 1)} % (600 Knoten) und {de(b[0], 1)} % (2400) in Menge 1, k = 8: {de(_mw(1, 8, 600, 'bias'), 1)} % und {de(_mw(1, 8, 2400, 'bias'), 1)} %; "
             f"Mittel je Instanz in jeder Instanz negativ (größter {de(TB.je_instanz(1, 1, 600, 'bias').max(), 1)} % bzw. {de(TB.je_instanz(1, 1, 2400, 'bias').max(), 1)} %); "
             f"der Unterschied zwischen 600 und 2400 Knoten ({de(abs(a[0] - b[0]), 1)} Punkte) liegt unter zwei Standardfehlern ({de(2 * max(a[1], b[1]), 1)})")
    assert zeile in README
    # gepaart je Instanz (2400 minus 600): die richtige Größe für die Frage, ob die Verzerrung mit der Knotenzahl schrumpft
    gm, gse = mean_se(TB.je_instanz(1, 1, 2400, "bias") - TB.je_instanz(1, 1, 600, "bias"))
    assert abs(gm) < 2 * gse
    assert f"gepaart je Instanz (2400 minus 600 Knoten) {de(gm, 2)} Punkte (Standardfehler {de(gse, 2)}): kein Hinweis, dass die Verzerrung hier mit der Knotenzahl schrumpft" in README


def test_faecher_trees_below_vstar_and_the_exceptions_at_k8():
    """Alle 960 gezogenen Fächer-Bäume (Mengen 1 bis 3, alle Budgets, 12 je Instanz) liegen unter V*; bei k = 8 (Menge 1, 600 Knoten) liegen 31 von 192 Bäumen darüber."""
    fan = [z for m, buds in ((1, (600, 2400)), (2, (600,)), (3, (600, 10000))) for bud in buds for rec in TB.instanzen(m) for z in TB.zelle(m, rec["i"], 1, bud)["bias"]]
    assert len(fan) == 960 and max(fan) < 0
    k8 = [z for rec in TB.instanzen(1) for z in TB.zelle(1, rec["i"], 8, 600)["bias"]]
    assert (sum(z > 0 for z in k8), len(k8)) == (31, 192)
    assert "in allen 960 gezogenen Fächer-Bäumen dieser Messungen war es auch so" in README and "Menge 1, 600 Knoten: 31 von 192" in README
    assert "in allen 960 gezogenen Fächer-Bäumen der Messung war es so" in (ROOT / "app.py").read_text(encoding="utf-8")


def test_preset_help_for_instance_13_and_the_other_independent_instances():
    """Instanz 13: Erststufen-Regret in allen gemessenen Formen unter 0,01 % (600 Knoten); Instanz 30 (Menge 2, ρ = 0): 1,6 % bei k = 8."""
    for k in TB.formen(1):
        assert TB.je_instanz(1, k, 600, "reg1")[12] < 0.01
    assert de(TB.je_instanz(2, 8, 600, "reg1")[13], 1) == "1,6"
    assert "Instanz 30: 1,6 % bei k = 8" in C.PRESET_HELP["Kontrolle ohne Persistenz (ρ = 0)"]


def test_the_terminal_backlog_penalty_is_four_times_b_and_named_in_readme_and_app():
    """Endstrafe: in der letzten Stufe kostet ein Rückstand das Vierfache (bve_scenario: bterm_f = 4)."""
    from bve_scenario import family_instance
    inst = family_instance(1, 0)
    assert inst.b[-1] == 4 * inst.b[0] and (inst.b[:-1] == inst.b[0]).all()
    assert "in der letzten Stufe kostet ein Rückstand das Vierfache, Endstrafe" in README
    assert "in der letzten Stufe das Vierfache" in (ROOT / "app.py").read_text(encoding="utf-8")


def test_reihenfolge_nicht_streng():
    """Menge 1, Erststufen-Regret über die Formen 1, 2, 3, 4, 8: je Instanz streng aufsteigend in nur 7 (600 Knoten) bzw. 9 von 16 Instanzen (2400); die Mittel sind geordnet."""
    assert (TB.streng_geordnet(1, 600), TB.streng_geordnet(1, 2400)) == (7, 9)
    for bud in (600, 2400):
        mittel = [_mw(1, k, bud, "reg1") for k in (1, 2, 3, 4, 8)]
        assert mittel == sorted(mittel)
    assert "streng aufsteigend nur in 7 von 16 Instanzen (600 Knoten) und 9 von 16 (2400)" in README


def test_k4_wahl_nach_kleinstem_z():
    """K4 (Menge 2, Formen 1, 3, 8, drei Maße, 600 Knoten): Wahl nach kleinstem z gegen das Mittel der 12 Bäume, Urteil nach ±2 Standardfehlern. Gemessen: 8 von 9 Kombinationen nicht besser (Differenz ≥ 0),
    2 schädlich (+0,05 und +3,29 Punkte), 0 nützlich; Rangkorrelation je Zelle im Mittel negativ in 8 von 9 Kombinationen (bis −0,36), positiv in 42 von 136 Zellen (bis 0,61)."""
    rows = E.wahl_tabelle()
    assert len(rows) == 9
    assert sum(r["mean"] >= 0 for r in rows) == 8
    sch = [r for r in rows if r["urteil"] == "schädlich"]
    assert sorted(de(r["mean"], 2) for r in sch) == ["0,05", "3,29"]
    assert not [r for r in rows if r["urteil"] == "nützlich"]
    assert sum(r["rho_mean"] < 0 for r in rows) == 8 and de(min(r["rho_mean"] for r in rows), 2) == "−0,36"
    assert (sum(r["rho_positiv"] for r in rows), sum(r["rho_n"] for r in rows), de(max(r["rho_max"] for r in rows), 2)) == (42, 136, "0,61")
    assert ("Im Mittel über 16 Instanzen in 8 von 9 nicht besser als ein beliebiger Baum, in 2 über zwei Standardfehler schlechter (+0,05 und +3,29 Punkte), in 0 nützlich; "
            "Rangkorrelation je Zelle: Mittel in 8 von 9 Kombinationen negativ (bis −0,36), aber in 42 von 136 Zellen positiv (bis 0,61)") in README


def test_k5_erstbestellung_daneben():
    """K5: Anteil der Bäume mit |x₀ − x*| > 1 Einheit. k = 8, 600 Knoten: 47 % (Menge 1, Spanne 0 bis 83), 61 % (Menge 2, 33 bis 100), Fächer 4 % und 10 %; T = 6, k = 6, 8531 Knoten (Menge 3): 39 % (0 bis 75),
    innerhalb des vorab festgelegten Bereichs 25 bis 40 %."""
    d = lambda menge, k, bud=600: TB.form_zeile(menge, k, bud)["daneben"]  # noqa: E731
    assert [de(x, 0) for x in d(1, 8)] == ["47", "0", "83"] and [de(x, 0) for x in d(2, 8)] == ["61", "33", "100"]
    assert [de(d(1, 1)[0], 0), de(d(2, 1)[0], 0)] == ["4", "10"]
    assert TB.knoten(3, 6, 10000) == 8531 and 25 <= d(3, 6, 10000)[0] <= 40 and [de(x, 0) for x in d(3, 6, 10000)] == ["39", "0", "75"]
    assert ("k = 8 bei 600 Knoten: 47 % der Bäume in Menge 1 (Spanne über die Instanzen 0 bis 83 %), 61 % in Menge 2 (33 bis 100 %); Fächer 4 % bzw. 10 %. "
            "T = 6, k = 6, 8531 Knoten: 39 % (0 bis 75 %).") in README


def test_readme_tables_equal_the_computed_tables_line_by_line():
    for tabelle in (E.md_formen(1), E.md_formen(2), E.md_wahl(), E.md_menge3()):
        for zeile in tabelle.splitlines():
            assert zeile in README, zeile


def test_corrections_section_numbers():
    """Zahlen im Abschnitt „Befunde und Korrekturen“: Beträge unter nächstem Knoten (9,0 und 22,7 % statt 11,1 und 21,5; 4,9 und 8,3 statt 6,5 und 8,7), Mediane, 7 und 9 statt 4 und 7, 39 % statt 34 %."""
    assert (de(_mw(1, 1, 600, "oosN"), 1), de(_mw(2, 1, 600, "oosN"), 1), de(_mw(1, 8, 600, "oosN"), 1), de(_mw(2, 8, 600, "oosN"), 1)) == ("9,0", "22,7", "4,9", "8,3")
    assert "Fächer 9,0 % (Menge 1) und 22,7 % (Menge 2) statt 11,1 % und 21,5 %; k = 8: 4,9 % und 8,3 % statt 6,5 % und 8,7 %" in README
    assert "(4,0 % gegen 3,9 %)" in README and "nannte 4 und 7" in README and "**39 %** (Spanne 0 bis 75) statt 34 %" in README


# ---- Modell: Bereiche der Instanzen (Vehikeltabelle der README) -----------------------------------------------------------------------------------
def test_vehicle_ranges_of_the_table():
    from bve_nz import bestand_instance
    from bve_scenario import family_instance
    ins = [family_instance(m, i) for m in (1, 2, 3) for i in range(16)] + [bestand_instance(i, f) for i in range(72) for f in (False, True)]
    assert (min(x.U for x in ins), max(x.U for x in ins)) == (7, 22)
    assert (round(min(x.P["kappa"] for x in ins), 2), round(max(x.P["kappa"] for x in ins), 2)) == (1.17, 2.49)
    fam = ins[:48]
    assert (round(min(x.P["cv"] for x in fam), 2), round(max(x.P["cv"] for x in fam), 2)) == (0.25, 0.45)
    assert (round(min(x.P["cv"] for x in ins[48:]), 2), round(max(x.P["cv"] for x in ins[48:]), 2)) == (0.2, 0.45)
    assert (min(x.P["mu_base"] for x in ins), max(x.P["mu_base"] for x in ins)) == (5, 9)
    assert (round(min(x.P["h"] for x in ins), 2), round(max(x.P["h"] for x in ins), 1)) == (0.06, 0.4)
    assert (round(min(x.P["b"] for x in ins), 1), round(max(x.P["b"] for x in ins), 1)) == (0.5, 3.0)
    assert round(max(x.P["price_amp"] for x in ins), 2) == 0.25 and min(x.P["price_amp"] for x in ins) == 0
    assert sorted({x.L for x in ins}) == [0, 1] and sorted({x.T for x in ins}) == [4, 6, 8]
    assert sorted({round(x.rho, 2) for x in fam}) == [0.0, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85]
    assert [x.rho == 0 for x in ins[:16]].count(True) == 4 and [x.rho == 0 for x in ins[48:48 + 24:2]].count(True) == 5
    assert sorted({round(x.F / x.P["mu_base"], 1) for x in ins[48:] if x.F > 0}) == [0.4, 0.5, 0.6, 0.7, 0.8]
    for zeile in ("| Q | Bestellgrenze je Stufe, ⌈κ · mittlere Nachfrage⌉, ganzzahlig | 7 bis 22 |", "| κ | Spielraum der Grenze | 1,17 bis 2,49 |", "h 0,06 bis 0,40; b 0,5 bis 3,0"):
        assert zeile in README


# ---- Experiment 1: Gegenfall (T = 4, höchstens 3 Ausprägungen, NZ mit allen Pfaden; 72 Instanzen ohne und mit Fixkosten, Prozent der MS-Kosten) ----------------------------
def test_k6_gegenfall():
    """K6: Kontrollen NZ ≥ MS und WS ≤ MS in allen 144 Zeilen; mäßiger Gegenfall (Median mit Fixkosten unter 1 %, Maximum unter 15 %); Fixkosten vergrößern die Lücke (Anteil über 1 % mindestens doppelt so groß,
    gepaart steigt sie in mehr als der Hälfte der Instanzen). Gemessen: ohne Fixkosten Median 0 %, 2 von 72 über 1 %, Maximum 1,66 %; mit Fixkosten Median 0,21 %, 20 über 1 %, 4 über 5 %, Maximum 9,23 %."""
    k = TB.gegenfall_kontrollen()
    assert k["nz_ok"] and k["ws_ok"] and k["n"] == 144
    b, f = TB.gegenfall(False), TB.gegenfall(True)
    fm, fu = TB.gegenfall(True, "markov"), TB.gegenfall(True, "unabhaengig")
    gp = TB.gegenfall_gepaart()
    assert f["median"] < 1 and f["max"] < 15
    assert f["ueber_1"] >= 2 * b["ueber_1"] and gp["steigt"] > gp["n"] / 2
    assert (b["n"], f["n"], fm["n"], fu["n"]) == (72, 72, 42, 30)
    satz = (f"Ohne Fixkosten: Median {de(b['median'], 2)} %, in {b['ueber_1']} von {b['n']} Instanzen über 1 %, Maximum {de(b['max'], 2)} %. "
            f"Mit Fixkosten je Bestellung: Median {de(f['median'], 2)} %, in {f['ueber_1']} von {f['n']} über 1 %, in {f['ueber_5']} über 5 %, Maximum {de(f['max'], 2)} % "
            f"(Markov-Nachfrage: Median {de(fm['median'], 2)} %, {fm['ueber_1']} von {fm['n']} über 1 %; ρ = 0: Median {de(fu['median'], 2)} %, {fu['ueber_1']} von {fu['n']}). "
            f"Gepaart (gleiche Instanz) steigt die Lücke mit Fixkosten in {gp['steigt']} von {gp['n']} Instanzen und sinkt in {gp['sinkt']}. "
            f"Die Informationslücke zu Wait-and-see (Median {de(b['info_median'], 1)} % ohne, {de(f['info_median'], 1)} % mit Fixkosten)")
    assert satz in README
    assert f"(Anteil über 1 %: {f['ueber_1']} gegen {b['ueber_1']} von 72; gepaart steigt sie in {gp['steigt']} von {gp['n']} Instanzen)" in README
    assert f"Die Informationslücke der Basis liegt im Median bei {de(b['info_median'], 1)} %" in README


def test_gap_table_is_in_the_readme_line_by_line():
    for zeile in E.md_gegenfall().splitlines():
        assert zeile in README, zeile


def test_largest_gap_instance_and_the_default_instance_of_experiment_1():
    """Größte Lücke mit Fixkosten: Instanz 23 (L = 1, ρ = 0,8, F = 4,8) mit 9,23 %; die Voreinstellung (Instanz 1) hat keine Lücke zu NZ über 1 %."""
    g = TB.groesste_luecken(True, 1)[0]
    assert (g["i"] + 1, g["L"], g["rho"], g["F"], de(g["luecke"], 2)) == (23, 1, 0.8, 4.8, "9,23")
    assert E.eingang_instanz(True, 1)["luecke"] < 1.0


def test_information_gap_is_not_the_value_of_multistage_in_the_base_version():
    """Ohne Fixkosten: Informationslücke im Median 10,1 %, Lücke zu NZ im Median 0 und in 50 von 72 Instanzen exakt gleich."""
    b = TB.gegenfall(False)
    assert de(b["info_median"], 1) == "10,1" and b["median"] == 0 and b["gleich"] == 50
