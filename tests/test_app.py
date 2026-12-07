"""End-to-end Smoke-Test via Streamlits AppTest: lädt app.py mit den Standardeinstellungen, klickt jeden Preset-Button, setzt jeden Regler an seine Grenzen und
prüft, dass kein Python-Fehler auftritt (insbesondere `StreamlitDuplicateElementId` bei mehreren `st.plotly_chart` ohne `key=` und `StreamlitAPIException` bei
Reglern mit berechneten Grenzen). Dazu: die sechs Experimente und die Pflichtabschnitte stehen auf der Seite, Expander werden nach Titel gesucht (nie nach Index).

Die Live-Rechnungen sind zwischengespeichert (`st.cache_data`); der erste Lauf rechnet, die folgenden mit gleichen Eingaben nicht."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import bve_constants as C
import bve_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))   # unter Last (parallele Läufe) reichen 180 s nicht immer
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(key)


def _expander(at, anfang):
    treffer = [e for e in at.expander if e.label.startswith(anfang)]
    assert len(treffer) == 1, (anfang, [e.label for e in at.expander])
    return treffer[0]


def test_app_loads_without_exception_and_shows_every_section():
    at = _app()
    unter = [s.value for s in at.subheader]
    for teil in ("Experiment 1", "Experiment 2", "Experiment 3", "Experiment 4", "Experiment 5", "Wo die Annahmen enden", "Annahmen, Grenzen und bekannte Probleme"):
        assert any(teil in u for u in unter), teil
    _expander(at, "🔬 Experiment 6")
    assert at.expander[-1].label == "📐 Mathematische Formulierung"            # der letzte Expander
    assert _expander(at, "So funktioniert").proto.expanded


def test_page_states_invented_data_and_no_advice():
    at = _app()
    text = " ".join(i.value for i in at.info)
    assert "Erfundene Daten" in text and "keine Handlungsempfehlung" in text


def test_every_verdict_is_shown_in_the_standard_view():
    at = _app()
    boxen = [b.value for kind in (at.success, at.info, at.warning) for b in kind]
    for stichwort in ("Neuplanung zweistufig (NZ)", "Knoten**", "Für die Entscheidung jetzt", "Fortsetzung", "Optimalwert z", "Kombinationen", "Pfadverteilungen"):
        assert any(stichwort in b for b in boxen), stichwort


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_every_preset_click_does_not_raise(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, (name, [str(e) for e in at.exception])


@pytest.mark.parametrize("state_key", ["inst_nr", "tree_seed", "eg_inst", "sz_T", "sz_b", "sz_k", "frisch_pfade", "wahl_n", "nd_n"])
def test_numeric_controls_at_min_and_max_do_not_raise(state_key):
    spec = P.SETTING_SPECS[state_key]
    for wert in (spec.lo, spec.hi):
        at = _app()
        _regler(at, state_key).set_value(wert).run()
        assert not at.exception, (state_key, wert, [str(e) for e in at.exception])


@pytest.mark.parametrize("state_key", ["form_k", "budget", "eg_fassung", "fortsetzung", "wahl_mass"])
def test_option_controls_at_every_option_do_not_raise(state_key):
    for wert in P.SETTING_SPECS[state_key].options:
        at = _app()
        _regler(at, state_key).set_value(wert).run()
        assert not at.exception, (state_key, wert, [str(e) for e in at.exception])


def test_new_trees_button_sets_the_seed_and_does_not_raise(monkeypatch):
    monkeypatch.setattr("random.randint", lambda a, b: 4242)              # der Zufallsaufruf von randomize_seed
    at = _app()
    assert at.sidebar.number_input(key="tree_seed").value == C.DEFAULT_TREE_SEED
    knopf = [b for b in at.sidebar.button if b.label.startswith("🎲")]
    assert len(knopf) == 1
    knopf[0].click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.sidebar.number_input(key="tree_seed").value == 4242
