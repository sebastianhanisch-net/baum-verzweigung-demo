"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets.

Rechenbudget (DEMO-PLAYBOOK 1c), Komplexität am Regler-Maximum:
* Experiment 3 (Formen): 5 Formen × 10 Bäume = 50 LPs mit höchstens 2400 Knoten; die Spalten wachsen linear in der Knotenzahl.
* Experiment 4 (Fortsetzungen): ein LP und 300 Pfade für „nächster Knoten“; „frisch“: bis 10 Pfade × 7 Stufen = 70 LPs mit 600 Knoten.
* Experiment 5 (Wahl nach kleinstem Optimalwert): bis 12 Bäume, je ein LP.
* Experiment 2 (Größe): ein LP, aber nur bis `MAX_LP_KNOTEN` Knoten; darüber wird nur gezählt (die Knotenzahl wächst mit b^k)."""

# --- Regler: Instanz, Form, Budget, Zufalls-Seed der Bäume (Experimente 3 bis 5) -----------------------------------------------------------
INST_MIN, INST_MAX, DEFAULT_INST = 1, 32, 1          # 1 bis 16: Menge 1 (Seeds 100 bis 115), 17 bis 32: Menge 2 (Seeds 900 bis 915); Instanzen 13 bis 16 und 29 bis 32 haben ρ = 0
FORMEN = (1, 2, 3, 4, 8)
DEFAULT_FORM = 1
BUDGETS = (600, 2400)
DEFAULT_BUDGET = 600
TREE_SEED_MIN, TREE_SEED_MAX, DEFAULT_TREE_SEED = 0, 9999, 0
LIVE_TREES = 10                                      # Bäume je Form im Live-Lauf von Experiment 3
LIVE_PATHS_N = 300                                   # Pfade für „nächster Knoten“ (live wie eingefroren)
# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------
EG_OPTIONEN = ("Ohne Fixkosten", "Mit Fixkosten")
DEFAULT_EG_FASSUNG = EG_OPTIONEN[1]
EG_INST_MIN, EG_INST_MAX, DEFAULT_EG_INST = 1, 72, 1
# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------
SZ_T_MIN, SZ_T_MAX, DEFAULT_SZ_T = 2, 8, 8
SZ_B_MIN, SZ_B_MAX, DEFAULT_SZ_B = 2, 4, 3
SZ_K_MIN, SZ_K_MAX, DEFAULT_SZ_K = 1, 8, 3
MAX_LP_KNOTEN = 12000                                # größerer Baum: nur zählen, nicht lösen
# --- Experiment 4 ---------------------------------------------------------------------------------------------------------------------------
FORTSETZUNGEN = ("nächster Knoten", "frisch")
DEFAULT_FORTSETZUNG = FORTSETZUNGEN[0]
FRISCH_MIN, FRISCH_MAX, DEFAULT_FRISCH = 2, 10, 6
# --- Experiment 5 ---------------------------------------------------------------------------------------------------------------------------
WAHL_MASSE = ("Fortsetzung nächster Knoten", "Erststufen-Regret")
DEFAULT_WAHL_MASS = WAHL_MASSE[0]
WAHL_N_MIN, WAHL_N_MAX, DEFAULT_WAHL_N = 4, 12, 12
# --- Experiment 6 ---------------------------------------------------------------------------------------------------------------------------
ND_N_MIN, ND_N_MAX, DEFAULT_ND_N = 1, 100, 10

# --- Farben (je Form fest, damit eine Form in allen Diagrammen dieselbe Farbe hat) --------------------------------------------------------
FORM_FARBEN = {1: "#2F6B65", 2: "#6a9f58", 3: "#c9a227", 4: "#d98c3f", 8: "#b5483a"}
COLOR_LINE = "#4c78a8"
COLOR_GRAU = "rgba(150,150,150,0.65)"

# --- Presets: jedes setzt alle Regler (Schlüssel wie bve_presets.PRESET_KEYS), das erste ist die Voreinstellung ------------------------------
_STANDARD = dict(inst=DEFAULT_INST, k=DEFAULT_FORM, bud=DEFAULT_BUDGET, seed=DEFAULT_TREE_SEED, eg=DEFAULT_EG_FASSUNG, egi=DEFAULT_EG_INST, szt=DEFAULT_SZ_T, szb=DEFAULT_SZ_B,
                 szk=DEFAULT_SZ_K, fs=DEFAULT_FORTSETZUNG, fp=DEFAULT_FRISCH, wm=DEFAULT_WAHL_MASS, wn=DEFAULT_WAHL_N, nd=DEFAULT_ND_N)
GROESSTE_LUECKE_INST = 23  # Nr. der Instanz mit der größten Lücke NZ gegen MS bei Fixkosten (aus der eingefrorenen Tabelle; tests/test_presets.py prüft das)
PRESETS: dict[str, dict] = {
    "Standardfall (Voreinstellung)": dict(_STANDARD),
    "Schmal und tief (k = 8), 2400 Knoten": dict(_STANDARD, k=8, bud=2400),
    "Frischer Baum je Stufe": dict(_STANDARD, fs="frisch"),
    "Kontrolle ohne Persistenz (ρ = 0)": dict(_STANDARD, inst=13, k=8),
    "Großer Baum (b = 3, T = 8, k = 8)": dict(_STANDARD, szk=8),
    "Fixkosten: größte Lücke zu NZ": dict(_STANDARD, egi=GROESSTE_LUECKE_INST),
    "Nested Distance mit n = 100": dict(_STANDARD, nd=100),
}
PRESET_HELP: dict[str, str] = {
    "Standardfall (Voreinstellung)": "Instanz 1, Fächer, 600 Knoten, Fortsetzung nächster Knoten; Eingang mit Fixkosten.",
    "Schmal und tief (k = 8), 2400 Knoten": "Dieselbe Instanz mit der schmal-tiefen Form k = 8 und 2400 Knoten.",
    "Frischer Baum je Stufe": "Experiment 4 mit der Fortsetzung frisch: in jeder Stufe ein neuer Baum.",
    "Kontrolle ohne Persistenz (ρ = 0)": "Instanz 13 hat stufenweise unabhängige Nachfrage: der Erststufen-Regret ist hier in allen gemessenen Formen nahe null (eingefroren, 600 Knoten); bei anderen Instanzen ohne Persistenz nicht immer (Instanz 30: 1,6 % bei k = 8).",
    "Großer Baum (b = 3, T = 8, k = 8)": "Experiment 2 mit dem größten Baum der Regler: wird noch als ein LP gelöst, nicht nur gezählt.",
    "Fixkosten: größte Lücke zu NZ": "Experiment 1: die Instanz mit der größten Lücke der Neuplanung zweistufig gegen die mehrstufige Lösung.",
    "Nested Distance mit n = 100": "Experiment 6: die Pfadverteilungen sind fast gleich, die Bäume nicht.",
}
