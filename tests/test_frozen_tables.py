"""Eingefrorene Tabellen (`data/bve_tables.json`): Aufbau, innere Widerspruchsfreiheit und Nachrechnen einzelner Zellen mit demselben Erzeuger (Band 1e-6).

Die vollständige Prüfung ist `tools/bve_make_tables.py --check` (rechnet alles neu, einige Stunden); hier werden Stichproben nachgerechnet und die Struktur geprüft.
Kein Test hängt an einer Laufzeit."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import bve_measure as M
import bve_nz as NZ
import bve_tables as TB
from bve_scenario import N_FAMILIE, family_instance
from bve_tree import shape_branching

ROOT = Path(__file__).resolve().parent.parent


def _tool():
    spec = importlib.util.spec_from_file_location("bve_make_tables_tool", ROOT / "tools" / "bve_make_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_file_has_the_four_parts_with_the_planned_sizes():
    d = TB.load()
    assert set(d) == {"menge1", "menge2", "menge3", "gegenfall"}
    assert [len(d[f"menge{m}"]["inst"]) for m in (1, 2, 3)] == [N_FAMILIE] * 3
    assert [len(d[f"menge{m}"]["cells"]) for m in (1, 2, 3)] == [N_FAMILIE * 5 * 2, N_FAMILIE * 3, N_FAMILIE * 3 * 2]
    assert len(d["gegenfall"]) == 2 * NZ.N_BESTAND
    assert [d[f"menge{m}"]["T"] for m in (1, 2, 3)] == [8, 8, 6]


def test_every_cell_has_twelve_trees_and_consistent_node_counts():
    for m in (1, 2, 3):
        T = TB.load()[f"menge{m}"]["T"]
        for c in TB.zellen(m):
            assert all(len(c[key]) == M.N_TREES for key in ("z", "x0", "reg1", "bias", "oosN")), (m, c["i"], c["k"], c["bud"])
            assert c["nodes"] == shape_branching(T, c["k"], c["bud"])[1]
            assert min(c["reg1"]) >= -1e-9 and all(np.isfinite(c["z"]))


def test_fresh_continuation_exists_exactly_for_the_planned_cells():
    for c in TB.zellen(1):
        assert ("oosF" in c) == (c["k"] in (1, 3, 8) and c["bud"] == 600), c
    assert all("oosF" in c for c in TB.zellen(2))
    assert not any("oosF" in c for c in TB.zellen(3))


def test_optimal_value_of_the_fan_lies_below_the_true_value_in_every_instance():
    """Eigenschaft (Informationsrelaxation): der Mittelwert über die 12 Fächer-Bäume ist in jeder Instanz kleiner als V*."""
    for m, buds in ((1, (600, 2400)), (2, (600,)), (3, (600, 10000))):
        for bud in buds:
            assert TB.je_instanz(m, 1, bud, "bias").max() < 0, (m, bud)


def test_the_independent_demand_instances_are_the_last_four_of_each_set():
    for m in (1, 2, 3):
        rho = [family_instance(m, i).rho for i in range(N_FAMILIE)]
        assert rho[12:] == [0.0] * 4 and min(rho[:12]) > 0


def test_instance_meta_in_the_file_matches_the_generator():
    for m in (1, 2, 3):
        for rec in TB.instanzen(m):
            inst = family_instance(m, rec["i"])
            assert rec["T"] == inst.T and rec["L"] == inst.L and rec["rho"] == pytest.approx(inst.rho) and rec["U"] == inst.U


def test_gap_controls_hold_in_every_instance():
    k = TB.gegenfall_kontrollen()
    assert k["nz_ok"] and k["ws_ok"] and k["n"] == 144


def test_gap_instances_pair_without_and_with_fixed_costs():
    basis, mit = TB.gegenfall_zeilen(False), TB.gegenfall_zeilen(True)
    assert [r["i"] for r in basis] == [r["i"] for r in mit] == list(range(NZ.N_BESTAND))
    assert all(r["F"] == 0 for r in basis) and all(r["F"] > 0 for r in mit)
    assert [(r["L"], r["rho"]) for r in basis] == [(r["L"], r["rho"]) for r in mit]


def test_recomputing_cells_reproduces_the_file():
    """Nachgerechnet: Instanz 0 der Menge 1 (Form 8 mit frischer Fortsetzung, Form 1 bei 2400) und Instanz 12 (ρ = 0), Band 1e-6."""
    tool = _tool()
    for menge, i, k, bud, fresh in ((1, 0, 8, 600, True), (1, 0, 1, 2400, False), (1, 12, 3, 600, True)):
        neu = M.measure_cell(menge, i, k, bud, fresh=fresh)
        assert tool.abweichung(neu, TB.zelle(menge, i, k, bud), f"/zelle{menge}.{i}.{k}.{bud}") == []


def test_recomputing_gap_rows_reproduces_the_file():
    tool = _tool()
    for i, fix in ((0, False), (0, True), (13, True)):
        neu = {k: (round(v, 9) if isinstance(v, float) else v) for k, v in NZ.gap_record(i, fix).items()}
        alt = next(r for r in TB.gegenfall_zeilen(fix) if r["i"] == i)
        assert tool.abweichung(neu, alt) == []


def test_comparison_helper_of_the_generator_detects_a_difference_and_tolerates_rounding():
    tool = _tool()
    a = {"x": [1.0, 2.0], "y": {"z": 3.0}}
    assert tool.abweichung(a, {"x": [1.0, 2.0 + 1e-9], "y": {"z": 3.0}}) == []
    assert len(tool.abweichung(a, {"x": [1.0, 2.1], "y": {"z": 3.0}})) == 1
    assert tool.abweichung(a, {"x": [1.0], "y": {"z": 3.0}})
    assert tool.abweichung(a, {"x": [1.0, 2.0]})
