"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Schwelle, jeder Zweig und jede im Text genannte Zahl.

Ein Verdikt ist eine reine Funktion (Art, Text); sie bekommt Zahlen, keine Dateien und keine Seeds. Die Tests unten setzen die Zahlen selbst und prüfen den Text."""

import math
from fractions import Fraction as Fr

import bve_constants as C
import bve_evaluation as ev


def test_de_formats_with_comma_and_real_minus():
    assert ev.de(1.234, 2) == "1,23"
    assert ev.de(-0.5, 1) == "−0,5"
    assert ev.de(float("nan")) == "nicht bestimmbar"


# ---- Experiment 1 ------------------------------------------------------------------------------------------------------------------
STAT = dict(n=72, median=0.2, max=9.2, ueber_1=20, ueber_5=4)


def test_eingang_names_instance_gap_and_all_counts():
    kind, text = ev.verdict_eingang(True, dict(luecke=3.456, info=10.0), STAT)
    assert kind == "warning"
    assert "**3,46 %**" in text and "Über alle 72 Instanzen mit Fixkosten" in text and "Median 0,20 %" in text
    assert "in 20 Instanzen über 1 %, in 4 über 5 %, größte Lücke 9,2 %" in text
    assert "T = 4" in text and "nicht gemessen" in text


def test_eingang_threshold_is_one_percent_exclusive():
    assert ev.verdict_eingang(True, dict(luecke=1.0, info=0.0), STAT)[0] == "info"
    assert ev.verdict_eingang(True, dict(luecke=1.01, info=0.0), STAT)[0] == "warning"


def test_eingang_without_fixed_costs_says_so():
    assert "ohne Fixkosten" in ev.verdict_eingang(False, dict(luecke=0.0, info=0.0), STAT)[1]


def test_eingang_large_information_gap_is_not_the_value_of_multistage():
    _, text = ev.verdict_eingang(False, dict(luecke=0.0, info=10.7), STAT)
    assert "10,7 %" in text and "0,00 %" in text and "nicht der Wert mehrstufigen Planens" in text
    assert "nicht der Wert" not in ev.verdict_eingang(False, dict(luecke=0.5, info=10.7), STAT)[1]   # Lücke ab 0,1 %: der Zusatz entfällt
    assert "nicht der Wert" not in ev.verdict_eingang(False, dict(luecke=0.0, info=0.5), STAT)[1]     # kleine Informationslücke: nichts zu erklären


# ---- Experiment 2 ------------------------------------------------------------------------------------------------------------------
def test_groesse_solved_and_counted_branches():
    kind, text = ev.verdict_groesse(dict(b=3, T=8, k=8, nodes=9841, gelost=True, cols=19000))
    assert kind == "info" and "b = 3, T = 8, k = 8: **9841 Knoten**" in text and "19000 Spalten" in text and "nicht schwer" in text
    kind, text = ev.verdict_groesse(dict(b=4, T=8, k=8, nodes=87381, gelost=False, cols=None))
    assert kind == "warning" and "87381" in text and f"{C.MAX_LP_KNOTEN} Knoten" in text and "nur" in text


# ---- Experiment 3 ------------------------------------------------------------------------------------------------------------------
def _summary(r1, r8, mid=(0.6, 0.9, 1.0), n1=593, n8=511, n=10):
    mk = lambda reg, nodes: dict(reg=reg, nodes=nodes, n=n, se=0.0, bias=0.0, oosN=0.0, daneben=0.0)  # noqa: E731
    return {1: mk(r1, n1), 2: mk(mid[0], 560), 3: mk(mid[1], 540), 4: mk(mid[2], 530), 8: mk(r8, n8)}


REF = dict(menge=1, bud=600, n=16, reg={1: (0.08, 0.02), 8: (1.31, 0.32)}, f1_besser=16, diff=-1.2, diff_se=0.3, streng=4)


def test_formen_fan_better_branch_names_both_values_and_nodes():
    kind, text = ev.verdict_formen(_summary(0.1, 1.5), None)
    assert kind == "success"
    assert "**Für die Entscheidung jetzt**" in text and "0,10 % gegen 1,50 % bei k = 8" in text
    assert "Fächer 593, k = 8 511" in text and "je 10 gezogene Bäume" in text and "T = 8" in text


def test_formen_fan_not_better_is_a_warning():
    kind, text = ev.verdict_formen(_summary(2.0, 1.5), None)
    assert kind == "warning" and "nicht besser" in text and "2,00 % gegen 1,50 %" in text


def test_formen_all_small_means_no_practical_difference():
    kind, text = ev.verdict_formen(_summary(0.02, 0.3, mid=(0.1, 0.2, 0.2)), None)     # alle Formen unter KLEIN, auch wenn der Fächer vorn liegt
    assert kind == "info" and "kein praktischer Unterschied" in text and f"unter {ev.de(ev.KLEIN, 1)} %" in text
    assert "Fächer 0,02 %, k = 8 0,30 %" in text


def test_formen_no_difference_threshold_uses_the_largest_form():
    s = _summary(0.02, 0.3, mid=(0.1, 0.2, 0.2))
    s[3]["reg"] = ev.KLEIN                                   # genau auf der Schwelle: kein „kein Unterschied“ mehr
    assert ev.verdict_formen(s, None)[0] == "success"


def test_formen_reference_numbers_and_strict_order_count():
    _, text = ev.verdict_formen(_summary(0.1, 1.5), REF)
    assert "Mittel über die 16 Instanzen von Menge 1 bei 600 Knoten: Fächer 0,08 % gegen 1,31 % bei k = 8" in text
    assert "in 16 von 16 Instanzen besser" in text and "nur in 4 von 16 Instanzen streng aufsteigend" in text
    ref2 = {k: v for k, v in REF.items() if k != "streng"}
    assert "streng" not in ev.verdict_formen(_summary(0.1, 1.5), ref2)[1]


# ---- Experiment 4 ------------------------------------------------------------------------------------------------------------------
RES = dict(fortsetzung="nächster Knoten", k=1, mehrkosten=11.234, se=2.0, n_pfade=300)
REF4 = dict(menge=1, n=16, N1=11.1, N8=6.5, F1=0.3, F8=3.2, N_schlechter=14, F_besser=16, N1_med=7.6, N8_med=5.5)


def test_fortsetzung_reversal_branch():
    kind, text = ev.verdict_fortsetzung(RES, REF4)
    assert kind == "info"
    assert "**nächster Knoten**" in text and "k = 1 (Fächer)" in text and "11,23 %" in text and "Standardfehler 2,00" in text and "300 Pfaden" in text
    assert "nächster Knoten Fächer 11,1 % gegen 6,5 % bei k = 8 (Median je Instanz 7,6 gegen 5,5 %; Fächer schlechter in 14 von 16)" in text
    assert "frisch Fächer 0,3 % gegen 3,2 % (Fächer besser in 16 von 16)" in text
    assert "hängt also von der Fortsetzung ab" in text and "Andere Fortsetzungen sind nicht gemessen" in text


def test_fortsetzung_no_reversal_branch_does_not_claim_it():
    for ref in (dict(REF4, N1=5.0), dict(REF4, F1=4.0)):          # eine der beiden Bedingungen verletzt
        kind, text = ev.verdict_fortsetzung(RES, ref)
        assert kind == "warning" and "kehrt sich die Rangfolge nicht um" in text and "hängt also" not in text


# ---- Experiment 5 ------------------------------------------------------------------------------------------------------------------
def _w(**kw):
    return dict(dict(n=12, guete_min=3.0, mean=2.0, diff=1.0, rho=-0.4, mass="Erststufen-Regret", x0_verschieden=4), **kw)


def test_wahl_live_worse_better_equal():
    kind, text = ev.verdict_wahl_live(_w())
    assert kind == "warning" and "1,00 Punkte **schlechter** als" in text and "3,00 %" in text and "2,00 %" in text and "−0,40" in text and "aller 12 Bäume" in text
    kind, text = ev.verdict_wahl_live(_w(diff=-0.5, guete_min=1.5))
    assert kind == "success" and "0,50 Punkte besser als" in text
    kind, text = ev.verdict_wahl_live(_w(diff=0.0, guete_min=2.0))
    assert kind == "info" and "gleich gut wie" in text


def test_wahl_live_all_trees_order_the_same_means_no_effect():
    kind, text = ev.verdict_wahl_live(_w(x0_verschieden=1))
    assert kind == "info" and "bestellen jetzt dasselbe" in text and "ändert an der Entscheidung nichts" in text and "schlechter" not in text


def test_wahl_live_rank_correlation_without_variance_is_not_determinable():
    assert "nicht bestimmbar" in ev.verdict_wahl_live(_w(rho=float("nan")))[1]


def _row(mean, urteil, pos=1, n=16, rmax=0.5):
    return dict(mean=mean, urteil=urteil, rho_positiv=pos, rho_n=n, rho_max=rmax, n=16)


def test_wahl_tabelle_counts_and_range():
    rows = [_row(0.7, "unwirksam"), _row(1.1, "schädlich"), _row(5.1, "schädlich"), _row(0.0, "unwirksam", rmax=0.85), _row(-3.0, "nützlich")]
    kind, text = ev.verdict_wahl_tabelle(rows)
    assert kind == "warning"
    assert "in 4 von 5 Kombinationen (Form × Maß) im Mittel über 16 Instanzen nicht besser" in text        # mean >= 0: vier von fünf
    assert "(in den übrigen 1: −3,00 bis −3,00 Punkte, siehe Tabelle)" in text                           # die nützliche Kombination ist nicht „nicht unterscheidbar“
    assert "in 2 lag sie über zwei Standardfehler daneben (1,10 bis 5,10 Punkte schlechter)" in text
    assert "in 2 war der Unterschied nicht von null zu unterscheiden, in 1 war die Wahl nützlich" in text
    assert "in 5 von 80 Zellen ist die Rangkorrelation positiv (bis 0,85)" in text


def test_wahl_tabelle_names_the_better_combination_as_not_distinguishable():
    rows = [_row(-0.04, "unwirksam"), _row(0.59, "unwirksam"), _row(3.29, "schädlich")]
    _, text = ev.verdict_wahl_tabelle(rows)
    assert "in 2 von 3 Kombinationen" in text and "(in den übrigen 1: −0,04 bis −0,04 Punkte, nicht unterscheidbar)" in text
    assert "in 1 lag sie über zwei Standardfehler daneben (3,29 bis 3,29 Punkte schlechter)" in text


def test_wahl_tabelle_without_harmful_case_is_info_and_names_no_range():
    kind, text = ev.verdict_wahl_tabelle([_row(0.1, "unwirksam"), _row(0.2, "unwirksam")])
    assert kind == "info" and "in 0 lag sie über zwei Standardfehler daneben," in text and "Punkte schlechter" not in text and "übrigen" not in text


# ---- Experiment 6 ------------------------------------------------------------------------------------------------------------------
def _nested(n):
    e = Fr(1, n)
    return dict(n=n, wasserstein=e, nested=1 + e, v_a=Fr(1), v_b=Fr(0))


def test_nested_for_n_100():
    kind, text = ev.verdict_nested(_nested(100))
    assert kind == "success"
    assert "Wasserstein-Abstand 1/100 = 0,010" in text and "Nested Distance beträgt 1,010" in text and "Optimalwert in A: 1, in B: 0" in text
    assert "über dem Wasserstein-Abstand und nicht über der Nested Distance" in text and "nicht gemessen" in text and "kein Widerspruch" not in text
    assert "bei diesem n **fast** gleich" in text


def test_nested_says_fast_gleich_only_for_large_n():
    assert "fast" not in ev.verdict_nested(_nested(1))[1] and "fast" not in ev.verdict_nested(_nested(2))[1]
    assert "noch nicht klein" in ev.verdict_nested(_nested(2))[1]
    assert "**fast** gleich" in ev.verdict_nested(_nested(10))[1]


def test_nested_for_n_1_is_no_contradiction():
    kind, text = ev.verdict_nested(_nested(1))
    assert kind == "info" and "nicht über dem Wasserstein-Abstand" in text and "kein Widerspruch" in text and "Wasserstein-Abstand 1/1 = 1,000" in text


def test_formatting_helpers_do_not_produce_nan_text():
    assert not math.isnan(ev.KLEIN)
