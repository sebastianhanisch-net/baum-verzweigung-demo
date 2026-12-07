"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Regler mit festen Optionen (Formen, Budgets, Fortsetzung, Fassung, Maß) führen ihre erlaubten Werte in `options`; der Permalink nimmt nur solche Werte an."""

import random
from dataclasses import dataclass

import streamlit as st

import bve_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: object = None
    hi: object = None
    options: tuple | None = None


def _opts(options):
    return dict(lo=options[0], hi=options[-1], options=tuple(options))


SETTING_SPECS = {
    "inst_nr": SettingSpec("inst", int, C.DEFAULT_INST, C.INST_MIN, C.INST_MAX),
    "form_k": SettingSpec("k", int, C.DEFAULT_FORM, **_opts(C.FORMEN)),
    "budget": SettingSpec("bud", int, C.DEFAULT_BUDGET, **_opts(C.BUDGETS)),
    "tree_seed": SettingSpec("seed", int, C.DEFAULT_TREE_SEED, C.TREE_SEED_MIN, C.TREE_SEED_MAX),
    "eg_fassung": SettingSpec("eg", str, C.DEFAULT_EG_FASSUNG, **_opts(C.EG_OPTIONEN)),
    "eg_inst": SettingSpec("egi", int, C.DEFAULT_EG_INST, C.EG_INST_MIN, C.EG_INST_MAX),
    "sz_T": SettingSpec("szt", int, C.DEFAULT_SZ_T, C.SZ_T_MIN, C.SZ_T_MAX),
    "sz_b": SettingSpec("szb", int, C.DEFAULT_SZ_B, C.SZ_B_MIN, C.SZ_B_MAX),
    "sz_k": SettingSpec("szk", int, C.DEFAULT_SZ_K, C.SZ_K_MIN, C.SZ_K_MAX),
    "fortsetzung": SettingSpec("fs", str, C.DEFAULT_FORTSETZUNG, **_opts(C.FORTSETZUNGEN)),
    "frisch_pfade": SettingSpec("fp", int, C.DEFAULT_FRISCH, C.FRISCH_MIN, C.FRISCH_MAX),
    "wahl_mass": SettingSpec("wm", str, C.DEFAULT_WAHL_MASS, **_opts(C.WAHL_MASSE)),
    "wahl_n": SettingSpec("wn", int, C.DEFAULT_WAHL_N, C.WAHL_N_MIN, C.WAHL_N_MAX),
    "nd_n": SettingSpec("nd", int, C.DEFAULT_ND_N, C.ND_N_MIN, C.ND_N_MAX),
}
PRESET_KEYS = {"inst": "inst_nr", "k": "form_k", "bud": "budget", "seed": "tree_seed", "eg": "eg_fassung", "egi": "eg_inst", "szt": "sz_T", "szb": "sz_b", "szk": "sz_k",
               "fs": "fortsetzung", "fp": "frisch_pfade", "wm": "wahl_mass", "wn": "wahl_n", "nd": "nd_n"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def clamp(state_key, value):
    """Wert zulässig machen: bei festen Optionen nur ein Wert aus der Liste (sonst der Standard), bei Zahlen auf die Grenzen begrenzt."""
    spec = SETTING_SPECS[state_key]
    if spec.options is not None:
        return value if value in spec.options else spec.default
    return min(max(value, spec.lo), spec.hi)


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            st.session_state[state_key] = clamp(state_key, value)
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        if key in C.PRESETS[name]:
            st.session_state[state_key] = C.PRESETS[name][key]


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen Standardwert) mit dem Session State.
    Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS, dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["tree_seed"] = random.randint(C.TREE_SEED_MIN, C.TREE_SEED_MAX)
