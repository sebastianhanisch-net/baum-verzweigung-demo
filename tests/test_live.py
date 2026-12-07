"""Live-Rechnungen der App (`bve_live`): Eigenschaften, keine Schwellen auf Messzahlen. Kleine Läufe (2 bis 4 Bäume), damit der Test in Sekunden endet."""

import math

import numpy as np
import pytest

import bve_constants as C
import bve_live as LV
from bve_tree import n_nodes, shape_branching


@pytest.fixture(scope="module")
def formen_klein():
    return LV.live_formen(1, 600, 0, n_trees=2)


def test_live_formen_returns_every_form_with_the_drawn_trees(formen_klein):
    assert tuple(formen_klein["formen"]) == C.FORMEN
    for k, d in formen_klein["formen"].items():
        assert len(d["z"]) == len(d["reg1"]) == len(d["x0"]) == len(d["oosN"]) == 2
        assert d["nodes"] == shape_branching(8, k, 600)[1]


def test_first_stage_regret_is_never_negative_and_the_fan_value_lies_below_the_truth(formen_klein):
    for d in formen_klein["formen"].values():
        assert min(d["reg1"]) >= -1e-9
    assert max(formen_klein["formen"][1]["bias"]) < 0          # Informationsrelaxation: der Fächer-Optimalwert liegt unter V*


def test_live_formen_is_deterministic_and_the_seed_changes_the_trees(formen_klein):
    again = LV.live_formen(1, 600, 0, n_trees=2)
    other = LV.live_formen(1, 600, 1, n_trees=2)
    assert again["formen"][3]["z"] == formen_klein["formen"][3]["z"]
    assert other["formen"][3]["z"] != formen_klein["formen"][3]["z"]


def test_live_fortsetzung_next_node_uses_300_paths_and_one_lp():
    r = LV.live_fortsetzung(1, 8, 600, 0, "nächster Knoten", 6)
    assert r["n_pfade"] == C.LIVE_PATHS_N and r["lps"] == 1 and r["k"] == 8
    assert math.isfinite(r["mehrkosten"]) and math.isfinite(r["se"]) and 0 <= r["x0"] <= LV.instanz_und_dp(1)[0].U


def test_live_fortsetzung_fresh_counts_paths_and_lps():
    r = LV.live_fortsetzung(1, 1, 600, 0, "frisch", 2)
    inst, _ = LV.instanz_und_dp(1)
    assert r["n_pfade"] == 2 and r["lps"] == 1 + 2 * (inst.T - 1) and math.isfinite(r["mehrkosten"])


def test_live_wahl_marks_the_tree_with_the_smallest_value():
    r = LV.live_wahl(1, 3, 600, 0, "Erststufen-Regret", 4)
    assert len(r["z"]) == len(r["guete"]) == len(r["x0"]) == 4
    assert r["j_min"] == int(np.argmin(r["z"])) and r["diff"] == pytest.approx(r["guete"][r["j_min"]] - r["guete"].mean())
    assert min(r["guete"]) >= -1e-9


def test_live_size_matches_formula_and_counted_tree():
    r = LV.live_groesse(8, 3, 3)
    assert r["gelost"] and r["nodes"] == n_nodes([3, 3, 3, 1, 1, 1, 1, 1]) == r["tree_nodes"] and r["cols"] > 0


def test_fan_with_equal_node_budget_and_form_node_counts():
    assert LV.faecher_gleiche_knoten(600, 8) == (74, 593)
    assert LV.faecher_gleiche_knoten(5, 8) == (1, 9)                   # mindestens ein Pfad
    kn = LV.form_knoten(8, 600)
    assert set(kn) == set(C.FORMEN) and all(v <= 600 for v in kn.values()) and len(set(kn.values())) > 1
