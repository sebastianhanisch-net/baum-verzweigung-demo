"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, jedes Preset ändert etwas, die Fälle der Presets sind die gemeinten."""

import pytest

import bve_constants as C
import bve_evaluation as ev
import bve_live as LV
import bve_presets as P
import bve_tables as TB


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds_and_options():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            assert P.clamp(state_key, preset[key]) == preset[key], (name, key)


def test_default_preset_is_first_and_equals_the_default_settings():
    first = next(iter(C.PRESETS))
    assert first == "Standardfall (Voreinstellung)"
    values = {state_key: C.PRESETS[first][key] for key, state_key in P.PRESET_KEYS.items()}
    assert ev.Settings(**values) == ev.Settings()


def test_every_other_preset_differs_from_the_default_in_at_least_one_regler():
    standard = C.PRESETS["Standardfall (Voreinstellung)"]
    for name, preset in C.PRESETS.items():
        if name != "Standardfall (Voreinstellung)":
            assert preset != standard, name


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_clamp_rejects_values_outside_options_and_bounds():
    assert P.clamp("form_k", 5) == C.DEFAULT_FORM          # 5 ist keine Form
    assert P.clamp("budget", 700) == C.DEFAULT_BUDGET
    assert P.clamp("inst_nr", 99) == C.INST_MAX and P.clamp("inst_nr", 0) == C.INST_MIN
    assert P.clamp("fortsetzung", "unbekannt") == C.DEFAULT_FORTSETZUNG


def test_control_preset_uses_an_instance_with_independent_demand():
    nr = C.PRESETS["Kontrolle ohne Persistenz (ρ = 0)"]["inst"]
    menge, i = LV.instanz_von_nr(nr)
    assert LV.instanz_und_dp(nr)[0].rho == 0.0 and i >= 12 and menge == 1


def test_largest_gap_preset_points_to_the_instance_with_the_largest_gap():
    rows = TB.gegenfall_zeilen(True)
    best = max(rows, key=TB.luecke)
    assert C.GROESSTE_LUECKE_INST == best["i"] + 1
    assert C.PRESETS["Fixkosten: größte Lücke zu NZ"]["egi"] == C.GROESSTE_LUECKE_INST


def test_large_tree_preset_is_still_solved_not_only_counted():
    p = C.PRESETS["Großer Baum (b = 3, T = 8, k = 8)"]
    from bve_tree import n_nodes
    assert n_nodes([p["szb"]] * p["szk"] + [1] * (p["szt"] - p["szk"])) == 9841 <= C.MAX_LP_KNOTEN


@pytest.mark.parametrize("nr", [1, 16, 17, 32])
def test_instance_numbers_map_to_the_two_sets(nr):
    menge, i = LV.instanz_von_nr(nr)
    assert (menge, i) == ((1, nr - 1) if nr <= 16 else (2, nr - 17))
