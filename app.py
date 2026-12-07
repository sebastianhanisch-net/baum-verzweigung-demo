"""Welcher Baum? Verzweigung, Fortsetzung und Verzerrung - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Stück 1 der Erweiterung „Mehrere Stufen“ der Linie „Unsicherheit: von EVPI bis rollierend“: bei fester Knotenzahl breit-flach oder schmal-tief verzweigen,
zwei Fortsetzungen für neue Pfade, der Baum-Optimalwert als Gütezeichen, Nested Distance. Aufbau nach DEMO-PLAYBOOK.md (§2).

Lauffähig mit: streamlit run app.py
"""

import pandas as pd
import streamlit as st

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import bve_constants as C
import bve_evaluation as E
import bve_hand
import bve_live as LV
import bve_visualization as V
from bve_layout import dunkles_design, kopf_css
from bve_presets import bounds, init_session_state_defaults, load_permalink_settings, randomize_seed, sidebar_presets, sync_query_params

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Welcher Baum? Verzweigung, Fortsetzung und Verzerrung – Sebastian Hanisch", layout="wide")
de = E.de


@st.cache_data(show_spinner=False)
def _formen(nr, bud, seed):
    return LV.live_formen(nr, bud, seed)


@st.cache_data(show_spinner=False)
def _fortsetzung(nr, k, bud, seed, fs, pfade):
    return LV.live_fortsetzung(nr, k, bud, seed, fs, pfade)


@st.cache_data(show_spinner=False)
def _wahl(nr, k, bud, seed, mass, n):
    return LV.live_wahl(nr, k, bud, seed, mass, n)


@st.cache_data(show_spinner=False)
def _groesse(T, b, k):
    return LV.live_groesse(T, b, k)


@st.cache_data(show_spinner=False)
def _eingefroren():
    """Alles, was nur aus `data/bve_tables.json` folgt (ein Aufruf, dann im Zwischenspeicher)."""
    return dict(eingang=E.eingang_punkte(), eingang_tab=E.eingang_tabelle(), fort_tab=E.fortsetzung_tab(), wahl_tab=E.wahl_tabelle())


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in bve_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🌳 Welcher Baum? Verzweigung, Fortsetzung und Verzerrung")
st.markdown(
    """
Eine **mehrstufige stochastische Optimierung** rechnet auf einem **Szenariobaum**: nach jeder Stufe verzweigt die Nachfrage. Bei fester Knotenzahl bleibt die Frage, **wo** man verzweigt:
**breit und flach** (der **Fächer**, k = 1: viele Äste gleich zu Beginn, jede spätere Entscheidung kennt den ganzen Pfad) oder **schmal und tief** (k = 8: jede der acht Stufen verzweigt, aber nur wenig;
spätere Entscheidungen kennen nur das bisher Beobachtete). Diese Demo misst in einem Bestandsmodell, was die Form für **die Entscheidung jetzt**, für die **Anwendung auf neue Pfade (Fortsetzung)**
und für den **Optimalwert des Baums** bedeutet. Die Antwort ist **zweiseitig**: sie hängt davon ab, was man vom Baum verlangt.

Weiter unten: sechs Experimente, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**. Eine Erklärung ohne Formeln steht im Expander **💬 In einfachen Worten**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/baum-verzweigung-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Wer in mehreren Stufen plant, rechnet auf einem **Szenariobaum**: einem Verzweigungsbild möglicher Nachfrageverläufe, dessen Knotenzahl fest vorgegeben ist. Die Frage ist, wo man verzweigt: **breit und flach** (der Fächer verzweigt nur am Anfang, danach kennt jede Entscheidung den ganzen Strang) oder **schmal und tief** (in jeder Stufe ein wenig, jede Entscheidung kennt nur das Bisherige). Die Demo misst gegen die exakte Lösung, was die Form für die erste Entscheidung, für die Anwendung des Baums auf neue Pfade (die **Fortsetzung**) und für den Optimalwert des Baums bedeutet. Die Antwort ist zweiseitig: Bei der ersten Entscheidung liegt der Fächer vorn, bei einer der beiden Fortsetzungen nicht, und der Optimalwert des Baums taugt hier nicht, um einen Baum auszuwählen. Es ist ein stark vereinfachtes Modell mit erfundenen Daten.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/baum-verzweigung-erklaert.html)
        """
    )
# erklaerseite:einfach:end
st.info(
    "**Erfundene Daten, Anwendungsbeispiel, keine Handlungsempfehlung.** Alle Instanzen sind zufällig erzeugt (ein Artikel mit Rückstand, Lieferverzug 0 oder 1, Nachfrage als diskretisierter AR(1)-Prozess). "
    "Jede Messung gilt nur für dieses Vehikel und die genannten Voraussetzungen; was eine Zahl bedeutet, steht in ihrem Verdikt."
)

with st.expander("So funktioniert Welcher Baum? Verzweigung, Fortsetzung und Verzerrung", expanded=True):
    st.markdown(
        """
1. **Das Modell:** je Stufe bestellen (höchstens Q Einheiten), Nachfrage beobachten, lagern (Kosten h) oder als Rückstand mitführen (Kosten b, in der letzten Stufe das Vierfache). **Wahrheit** ist die exakte dynamische Optimierung (DP) auf dem ganzzahligen Gitter.
2. **Der Baum:** je Knoten werden b Kinder bedingt auf die letzte Nachfrage gezogen (gleiches Gewicht 1/b). **Form k:** b Kinder in den ersten k Stufen, danach genau 1. Bei gleichem Budget haben die Formen **nicht** gleich viele Knoten; die Tabellen zeigen die Zahl.
3. **Gelöst** wird der ganze Baum als ein lineares Programm (Erweiterte Form). Ergebnis: der **Optimalwert z des Baums** und die **Entscheidung der ersten Stufe**.
4. **Drei Prüfungen:** (a) der **Erststufen-Regret**: wie viel kostet die Entscheidung jetzt gegenüber dem wahren Optimum, (b) die **Mehrkosten** der ganzen Baumpolitik auf neuen Pfaden, je nach **Fortsetzung**, (c) die **Verzerrung** z gegen den wahren Wert.

| Begriff | Bedeutung |
|---|---|
| **Erststufen-Regret** | (Q(x₀) − V*)/V*: Kosten der Erstbestellung x₀ des Baums, danach exakt weiter, gegen den wahren Optimalwert V*. Braucht keine Fortsetzung. |
| **Fortsetzung nächster Knoten** | Ein Baum entscheidet nur an seinen Knoten. Für einen neuen Pfad gilt in jeder Stufe das Bestellniveau des Baumknotens gleicher Tiefe mit der ähnlichsten letzten Nachfrage. Eine von mehreren möglichen Fortsetzungen. |
| **Fortsetzung frisch** | In jeder Stufe wird ein neuer Baum gleicher Form gezogen; nur die Entscheidung der aktuellen Stufe zählt. |
| **Neuplanung zweistufig (NZ)** | In jedem Zustand ein zweistufiges Problem mit allen Pfaden lösen (jetzt entscheiden, danach alles wissen), nur die Entscheidung jetzt umsetzen. Gegner der mehrstufigen Lösung (MS) in Experiment 1. |
| **Wait-and-see (WS)** | Kosten bei Kenntnis des ganzen Pfades vor der ersten Entscheidung; untere Schranke von MS. |
| **Nested Distance** | Abstand zweier Bäume, der auch die Informationsstruktur (wer wann was weiß) misst, nicht nur die Pfadverteilung. |
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Experimente 3 bis 5: Instanz und Baum**")
    inst_nr = st.slider("Instanz", *bounds("inst_nr"), key="inst_nr", help="1 bis 16: Menge 1 (T = 8), 17 bis 32: Menge 2 (T = 8). Instanzen 13 bis 16 und 29 bis 32 haben stufenweise unabhängige Nachfrage (ρ = 0).")
    form_k = st.select_slider("Form k (Verzweigung in den ersten k Stufen)", options=C.FORMEN, key="form_k", help="k = 1 ist der Fächer, k = 8 schmal und tief (Experimente 4 und 5; Experiment 3 zeigt alle Formen).")
    budget = st.select_slider("Knotenbudget", options=C.BUDGETS, key="budget", help="Höchstzahl der Knoten je Baum; die Formen erreichen sie nicht genau.")
    tree_seed = st.number_input("Zufalls-Seed der Bäume", *bounds("tree_seed"), key="tree_seed", step=1, help="Steuert die gezogenen Bäume der Live-Experimente.")
    st.button("🎲 Neue Bäume ziehen", width="stretch", on_click=randomize_seed)
    st.markdown("**Experiment 1: Eingang**")
    eg_fassung = st.radio("Fassung", C.EG_OPTIONEN, key="eg_fassung", help="Ohne oder mit Fixkosten je Bestellung (eingefrorene Instanzen, T = 4).")
    eg_inst = st.slider("Instanz (Eingang)", *bounds("eg_inst"), key="eg_inst", help="72 Instanzen mit T = 4 und höchstens 3 Ausprägungen der Nachfrage je Stufe.")
    st.markdown("**Experiment 2: Größe des Baums**")
    sz_T = st.slider("Stufen T", *bounds("sz_T"), key="sz_T")
    sz_b = st.slider("Kinder je Knoten b", *bounds("sz_b"), key="sz_b")
    sz_k = st.slider("Verzweigende Stufen k", *bounds("sz_k"), key="sz_k", help="Mehr als T wird auf T begrenzt.")
    st.markdown("**Experiment 4: Fortsetzung**")
    fortsetzung = st.radio("Fortsetzung", C.FORTSETZUNGEN, key="fortsetzung", help="Wie die Entscheidungen des Baums auf neue Pfade übertragen werden.")
    frisch_pfade = st.slider("Pfade bei frischem Baum", *bounds("frisch_pfade"), key="frisch_pfade", help="Nur bei Fortsetzung frisch: je Pfad und Stufe wird ein neuer Baum gelöst.")
    st.markdown("**Experiment 5: Wahl nach dem Optimalwert**")
    wahl_mass = st.radio("Güte gemessen als", C.WAHL_MASSE, key="wahl_mass")
    wahl_n = st.slider("Zahl der Bäume", *bounds("wahl_n"), key="wahl_n")
    st.markdown("**Experiment 6: Nested Distance**")
    nd_n = st.slider("n (Abstand der Pfadverteilungen 1/n)", *bounds("nd_n"), key="nd_n")

S = E.Settings(int(inst_nr), int(form_k), int(budget), int(tree_seed), eg_fassung, int(eg_inst), int(sz_T), int(sz_b), int(sz_k), fortsetzung, int(frisch_pfade), wahl_mass, int(wahl_n), int(nd_n))
sync_query_params({"inst_nr": S.inst_nr, "form_k": S.form_k, "budget": S.budget, "tree_seed": S.tree_seed, "eg_fassung": S.eg_fassung, "eg_inst": S.eg_inst, "sz_T": S.sz_T, "sz_b": S.sz_b,
                   "sz_k": S.sz_k, "fortsetzung": S.fortsetzung, "frisch_pfade": S.frisch_pfade, "wahl_mass": S.wahl_mass, "wahl_n": S.wahl_n, "nd_n": S.nd_n})
frozen = _eingefroren()
menge, _idx = LV.instanz_von_nr(S.inst_nr)
inst, dp = LV.instanz_und_dp(S.inst_nr)
st.caption(
    f"Gewählte Instanz {S.inst_nr} (Menge {menge}, T = {inst.T}): Lieferverzug L = {inst.L}, Persistenz ρ = {de(inst.rho, 2)}, Streuung δ = {de(inst.P['cv'], 2)}, Bestellgrenze Q = {inst.U}. "
    f"Wahrer Optimalwert V* = {de(dp.V0, 1)} (Kosteneinheiten), Erstbestellung im Optimum x* = {dp.x0}."
)

st.markdown("---")

# --- Experiment 1 -------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Wann lohnt Mehrstufigkeit gegen Neuplanung zweistufig?")
st.caption(
    "**Eingefroren** (`data/bve_tables.json`, erzeugt von `tools/bve_make_tables.py`; keine Live-Rechnung). Die Frage kommt vor der Baumform: Wer mehrstufig rechnet, will wissen, was das gegenüber "
    "der Neuplanung zweistufig (NZ, alle Pfade, volles Wissen nach der ersten Stufe) bringt. Exakt über den vollen Baum bewertet; T = 4, höchstens 3 Ausprägungen je Stufe."
)
fix = S.eg_fassung == "Mit Fixkosten"
st.plotly_chart(V.build_eingang(frozen["eingang"], (fix, S.eg_inst)), width="stretch", key="chart_eingang")
tab1 = pd.DataFrame(
    [{"Fassung": "mit Fixkosten" if r["fix"] else "ohne Fixkosten", "Teilmenge": r["teil"], "Instanzen": r["n"], "Median (%)": de(r["median"], 2), "Q90 (%)": de(r["q90"], 2),
      "über 1 %": r["ueber_1"], "über 5 %": r["ueber_5"], "Maximum (%)": de(r["max"], 1), "exakt gleich": r["gleich"], "Informationslücke, Median (%)": de(r["info_median"], 1)}
     for r in frozen["eingang_tab"]]
)
st.dataframe(tab1, hide_index=True, width="stretch")
einst = E.eingang_instanz(fix, S.eg_inst)
st.caption(f"Gewählte Instanz {S.eg_inst}: Lieferverzug L = {einst['L']}, Persistenz ρ = {de(einst['rho'], 2)}, Fixkosten je Bestellung F = {de(einst['F'], 1)}.")
kind, text = E.verdict_eingang(fix, einst, next(r for r in frozen["eingang_tab"] if r["fix"] == fix and r["teil"] == "alle Instanzen"))
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 2 -------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Wie groß wird der Baum?")
st.caption("**Live.** Knotenzahl nach der Formel 1 + b + b² + … (Form k: Verzweigung nur in den ersten k Stufen), gegen eine Zählung am gezogenen Baum; bis zur Obergrenze wird der Baum als ein LP gelöst.")
gr = _groesse(S.sz_T, S.sz_b, S.sz_k)
c1, c2, c3 = st.columns(3)
c1.metric("Knoten (Formel)", f"{gr['nodes']}")
c2.metric("LP-Spalten", "nur gezählt" if not gr["gelost"] else f"{gr['cols']}")
c3.metric("Gezogener Baum: Knoten", "nur gezählt" if not gr["gelost"] else f"{gr['tree_nodes']}")
st.plotly_chart(V.build_groesse(S.sz_T, S.sz_b, S.sz_k), width="stretch", key="chart_groesse")
kind, text = E.verdict_groesse(gr)
getattr(st, kind)(text)
if gr["gelost"]:
    st.caption(f"Wanduhr dieses Laufs: {de(gr['seconds'], 3)} s für das LP ({gr['iterations']} Simplex-Iterationen); die Zeit hängt vom Rechner ab und steht in keinem Test.")

st.markdown("---")

# --- Experiment 3 -------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Gleiche Knotenzahl, andere Form")
st.caption(
    f"**Live:** je Form {C.LIVE_TREES} gezogene Bäume der gewählten Instanz ({len(C.FORMEN)} Formen, also {C.LIVE_TREES * len(C.FORMEN)} lineare Programme); **eingefroren:** Mittel über die 16 Instanzen der Menge "
    "(erzeugt von `tools/bve_make_tables.py`). Die Knotenzahlen der Formen sind bei gleichem Budget **nicht gleich**; sie stehen in der Tabelle."
)
with st.spinner(f"Ziehe und löse {C.LIVE_TREES * len(C.FORMEN)} Bäume (einige Sekunden) …"):
    lf = _formen(S.inst_nr, S.budget, S.tree_seed)
summ = E.live_formen_summary(lf)
ref = E.formen_ref(menge, S.budget)
m1, m2, m3 = st.columns(3)
m1.metric("Erststufen-Regret, Fächer", f"{de(summ[1]['reg'], 2)} %", delta=f"{de(summ[1]['reg'] - summ[8]['reg'], 2)} gegen k = 8", delta_color="inverse")
m2.metric("Erststufen-Regret, k = 8", f"{de(summ[8]['reg'], 2)} %", delta="Referenz", delta_color="off")
m3.metric("Knoten: Fächer gegen k = 8", f"{summ[1]['nodes']} gegen {summ[8]['nodes']}", delta="ungleich", delta_color="off")
st.plotly_chart(V.build_formen(lf, ref["reg"] if ref else None, f"Erststufen-Regret je Form, Instanz {S.inst_nr}, höchstens {S.budget} Knoten"), width="stretch", key="chart_formen")
st.dataframe(
    pd.DataFrame([{"Form": E.form_name(k), "Knoten": v["nodes"], "Erststufen-Regret (%)": de(v["reg"], 2), "Standardfehler": de(v["se"], 2), "Verzerrung z − V* (%)": de(v["bias"], 1),
                   "Mehrkosten nächster Knoten (%)": de(v["oosN"], 1), "Erstbestellung mehr als 1 daneben (%)": de(v["daneben"], 0)} for k, v in summ.items()]),
    hide_index=True, width="stretch")
kind, text = E.verdict_formen(summ, ref)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 4 -------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Welche Fortsetzung?")
st.caption(
    "**Live:** ein gezogener Baum der gewählten Form, bewertet unter der gewählten Fortsetzung gegen die exakte Politik auf denselben Pfaden (gepaart). "
    "**Eingefroren:** Mittel über die 16 Instanzen der Mengen 1 und 2 (600 Knoten). Ohne Fortsetzung ist „Güte auf neuen Pfaden“ nicht definiert; es gibt mehrere, gemessen sind **zwei**."
)
with st.spinner("Bewerte den Baum auf neuen Pfaden …"):
    fr = _fortsetzung(S.inst_nr, S.form_k, S.budget, S.tree_seed, S.fortsetzung, S.frisch_pfade)
f1, f2, f3 = st.columns(3)
f1.metric("Mehrkosten gegen die exakte Politik", f"{de(fr['mehrkosten'], 2)} %", delta=f"Standardfehler {de(fr['se'], 2)}", delta_color="off")
f2.metric("Erstbestellung des Baums", f"{fr['x0']:.0f}", delta=f"Optimum x* = {fr['xstar']}", delta_color="off")
f3.metric("Pfade, Linearprogramme", f"{fr['n_pfade']}, {fr['lps']}", delta=f"Baum mit {fr['nodes']} Knoten", delta_color="off")
st.plotly_chart(V.build_fortsetzung(frozen["fort_tab"], "Mehrkosten je Form und Fortsetzung (Mittel über 16 Instanzen, Standardfehler)"), width="stretch", key="chart_fortsetzung")
kind, text = E.verdict_fortsetzung(fr, E.fortsetzung_ref(menge))
getattr(st, kind)(text)
st.caption(f"Wanduhr dieses Laufs: {de(fr['seconds'], 2)} s; sie steht in keinem Test.")

st.markdown("---")

# --- Experiment 5 -------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 5: Falle – der Optimalwert des Baums als Gütezeichen")
st.caption(
    f"**Live:** {S.wahl_n} gezogene Bäume gleicher Form (Form {E.form_name(S.form_k)}, Instanz {S.inst_nr}); der Baum mit dem kleinsten Optimalwert z wird gegen das Mittel aller Bäume gestellt. "
    "**Eingefroren:** je Form und Maß Mittel über die 16 Instanzen der Menge 2."
)
with st.spinner(f"Ziehe und löse {S.wahl_n} Bäume …"):
    wl = _wahl(S.inst_nr, S.form_k, S.budget, S.tree_seed, S.wahl_mass, S.wahl_n)
st.plotly_chart(V.build_wahl(wl, f"Optimalwert z gegen Güte, {S.wahl_n} Bäume der Form {E.form_name(S.form_k)}"), width="stretch", key="chart_wahl")
kind, text = E.verdict_wahl_live(E.live_wahl_summary(wl))
getattr(st, kind)(text)
wt = frozen["wahl_tab"]
st.dataframe(
    pd.DataFrame([{"Form": E.form_name(r["k"]), "Güte gemessen als": r["mass"], "Wahl nach kleinstem z minus Mittel (Punkte)": f"{de(r['mean'], 2)} (SE {de(r['se'], 2)})",
                   "schlechter in": f"{r['schlechter']} von {r['n']}", "Urteil": r["urteil"],
                   "Rangkorrelation je Zelle: Mittel, Spanne": f"{de(r['rho_mean'], 2)}, {de(r['rho_min'], 2)} bis {de(r['rho_max'], 2)}"} for r in wt]),
    hide_index=True, width="stretch")
kind, text = E.verdict_wahl_tabelle(wt)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 6 -------------------------------------------------------------------------------------------------------------------------

with st.expander("🔬 Experiment 6: Der Baum weiß mehr als die Pfadverteilung (Nested Distance)"):
    st.caption("**Live, exakt in Brüchen.** Zwei Bäume mit zwei Stufen und zwei Pfaden: in A verrät Stufe 1 nichts, in B verrät sie den Zweig. Aufgabe: z vor Stufe 2 wählen (darf nur von Stufe 1 abhängen), E|z − X₂| minimieren.")
    nd = bve_hand.nested_beispiel(S.nd_n)
    st.plotly_chart(V.build_nested(nd), width="stretch", key="chart_nested")
    kind, text = E.verdict_nested(nd)
    getattr(st, kind)(text)

st.markdown("---")

# --- Grenzen ------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Gezogene Bäume** (bedingte Ziehung, gleiches Gewicht) | Bäume aus Szenarioreduktion oder Momentenanpassung sind **nicht gemessen**; die Aussagen zur Form und zum Optimalwert gelten nicht automatisch für sie. | – |
| **Zwei Fortsetzungen** (nächster Knoten, frisch) | Andere Fortsetzungen sind nicht gemessen; die Rangfolge der Formen kann von ihnen abhängen. | – |
| **Ein Artikel, T = 8** (Experimente 3 bis 5) | Andere Modelle und Horizonte können andere Beträge und eine andere Rangfolge zeigen; die Zahlen schwanken zwischen Instanzmengen stark, die Richtungen hielten. | – |
| **NZ mit allen Pfaden** (Experiment 1) | Nur eine zweistufige Variante; Mittelwertplan, Quantilplan und stichprobenbasierte Varianten sind nicht gemessen. | – |
| **Kleine Fixkosten-Instanzen** (T = 4, höchstens 3 Ausprägungen) | Größere Fixkosten, mehr Stufen oder Ausgänge sind nicht gemessen. | – |
| **Der Baum wird als ein LP gelöst** (Erweiterte Form) | Bei mehreren Artikeln oder Standorten wächst auch die Rechnung je Knoten; wie stark, ist nicht gemessen. | Schnittverfahren (Schwesterstück SDDP) |
| **Nested Distance** (Experiment 6) | Konstruiertes Beispiel; wie oft gezogene Bäume so weit auseinanderliegen, ist nicht gemessen. | – |
"""
)

st.subheader("⚠️ Annahmen, Grenzen und bekannte Probleme")
st.markdown(
    """
* **Vormessungen und Bau messen verschieden:** Die Beträge schwanken stark zwischen Instanzmengen (Fächer unter „nächster Knoten“ in Menge 1 gegen Menge 2); die Richtungen sind der belastbare Teil. Die README nennt die Abweichungen von den Erwartungen.
* **Der Optimalwert des Baums** liegt für den Fächer im Erwartungswert konstruktionsbedingt unter dem wahren Wert (Informationsrelaxation; in allen 960 gezogenen Fächer-Bäumen der Messung war es so); für gezogene Bäume gleicher Form ist er in diesen Messungen kein verlässliches Auswahlkriterium, aber in einzelnen Zellen positiv mit der Güte korreliert.
* **Die Knotenzahlen sind nicht gleich** (Experiment 3); sie erklären den Vorsprung des Fächers beim Erststufen-Regret nicht allein.
* **Literatur:** Die genannten Quellen sind nach Katalog- und Suchseiten eingeordnet, nicht im Volltext am Original geprüft.
* **Laufzeiten** stehen nur als Wanduhr des jeweiligen Laufs in der Anzeige und in keinem Test.
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/baum-verzweigung-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben ist ein Ein-Artikel-Bestandsmodell über $T$ Stufen mit Bestellgrenze $Q$, Nachfrage $d_t$ (diskretisierter AR(1)-Prozess mit Persistenz $\rho$) und Kosten für Lager und Rückstand. Gesucht ist ein Szenariobaum mit festem Knotenbudget und Verzweigung in den ersten $k$ Stufen, dessen Erweiterte Form (ein lineares Programm) die erste Entscheidung und den Optimalwert $z$ liefert; verglichen wird mit dem exakten Optimalwert $V^*$ der dynamischen Optimierung.

| Symbol | Bedeutung |
|---|---|
| $t$, $T$ | Stufe und Zahl der Stufen |
| $x_t$, $Q$ | Bestellung der Stufe $t$ und ihre Obergrenze (Bestellgrenze) |
| $d_t$, $\rho$ | Nachfrage der Stufe $t$ und Persistenz des AR(1)-Prozesses |
| $y_t$, $L$ | Bestand (negativ: Rückstand) am Ende der Stufe $t$ und Lieferverzug (0 oder 1) |
| $c_t$, $h$, $b$ | Bestellpreis, Lagerkosten je Einheit, Rückstandskosten je Einheit und Stufe; in der Knotenzahl steht $b$ dagegen für die Zahl der Kinder je Knoten (Doppelbelegung der Demo) |
| $V^*$ | exakter Optimalwert der dynamischen Optimierung |
| $n$, $\pi(n)$, $p_n$ | Knoten des Baums, sein Elternknoten, seine Wahrscheinlichkeit |
| $k$ | Form des Baums: Verzweigung in den ersten $k$ Stufen, danach ein Kind ($k=1$ ist der Fächer) |
| $z$ | Optimalwert des Baums (Zielwert der Erweiterten Form) |
| $Q(x)$ | Erwartungskosten bei Erstbestellung $x$ und danach exakt weiter (Doppelbelegung von $Q$ in der Demo) |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/baum-verzweigung-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Problem.** Stufen $t = 1, \dots, T$, Bestellung $x_t \in [0, Q]$, Nachfrage $d_t$ (Markov, AR(1) diskretisiert, Persistenz $\rho$), Bestand $y_t = y_{t-1} + x_{t-L} - d_t$ mit Lieferverzug $L \in \{0, 1\}$;
Kosten je Stufe $c_t x_t + h\,[y_t]^+ + b\,[-y_t]^+$ (in der letzten Stufe mit $4b$ statt $b$; mit Fixkosten $+F\,\mathbf 1[x_t > 0]$ in Experiment 1). Gesucht ist eine Politik $x_t(d_1, \dots, d_{t-1})$, die die erwarteten Kosten minimiert; $V^*$ ist ihr Wert (exakte DP).

**Baum.** Knoten $n$ mit Elternknoten, Nachfrage $d_n$, Wahrscheinlichkeit $p_n$. Form $k$ mit Verzweigung $b$: $b$ Kinder in den ersten $k$ Stufen, danach eines; Knotenzahl $1 + b + b^2 + \dots + b^k + (T-k)\,b^k$. Die **Erweiterte Form**
$z = \min \sum_n p_n\,(c_n x_n + h\,[y_n]^+ + b\,[-y_n]^+)$ mit $y_n = y_{\pi(n)} + x_{\pi(n)} - d_n$ (bzw. mit Lieferverzug) ist ein einziges lineares Programm; die Entscheidung $x_n$ hängt nur vom Knoten ab (Nichtvorgreiflichkeit).

**Fächer.** Beim Fächer verzweigt nur die erste Stufe, danach hat jeder Knoten ein Kind: die Entscheidungen der Stufen $\ge 2$ dürfen den ganzen Pfad nutzen. Das ist eine Informationsrelaxation: im Erwartungswert über die Baumziehung liegt der Optimalwert des Fächers unter $V^*$; für einen einzelnen gezogenen Baum folgt das nicht allein aus der Konstruktion (bei $k = 8$ liegen einzelne Bäume über $V^*$).
Im Winzbestand der Tests (zwei Stufen, Nachfrage 0 oder 2) ist $z/V^* - 1 = -11/46$ exakt; im Bestandsmodell der Experimente ist der gemessene Optimalwert des Fächers im Mittel ebenfalls kleiner als $V^*$ (Experiment 3, Spalte Verzerrung).

**Maße (in % von $V^*$).** Verzerrung $(z - V^*)/V^*$. Erststufen-Regret $(Q(x_0) - V^*)/V^*$ mit $Q(x) = $ Erwartungskosten bei Erstbestellung $x$ und danach exakt. Mehrkosten einer Fortsetzung
$\big(\mathbb E[\text{Kosten}_\text{Fortsetzung}] - V^*\big)/V^*$, geschätzt auf Pfaden mit gemeinsamen Zufallszahlen. Auswahl nach kleinstem $z$: Differenz der Güte des Baums mit kleinstem $z$ zum Mittel aller Bäume, Urteil „schädlich“ bei mehr als 2 Standardfehlern.

**Nested Distance (Beispiel).** Baum A: Stufe 1 immer $0$, Stufe 2 $\pm 1$ mit je $1/2$. Baum B: Stufe 1 $\pm 1/n$, Stufe 2 $+1$ bzw. $-1$. Wasserstein-Abstand der Pfadverteilungen: $1/n$. Nested Distance: $1 + 1/n$. Optimalwerte: 1 (A) und 0 (B).

**Literatur** (nach Katalog- und Suchseiten eingeordnet, **nicht am Original geprüft**): Keutchayan, Gendreau, Saucier (2017), *Quality evaluation of scenario-tree generation methods for solving stochastic programming problems*,
Computational Management Science 14(3), 333–365 (Qualität eines Baums, Fortsetzung, Auswahl nach Optimalwert unzuverlässig); Pflug, Pichler (2012), *A distance for multistage stochastic optimization models*, SIAM Journal on Optimization 22(1) (Nested Distance);
Mak, Morton, Wood (1999), *Monte Carlo bounding techniques for determining solution quality in stochastic programs*, Operations Research Letters 24 (Verzerrung von Stichproben-Optimalwerten).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Unsicherheit: von EVPI bis rollierend](https://sebastianhanisch.net/konzepte-optimierung-unsicherheit.html)."
)
