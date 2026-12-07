"""Plotly-Figuren (alle Achsen fest: `fixedrange`, damit Touch-Scrollen auf der Seite nicht am Diagramm hängen bleibt)."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import bve_constants as C

_LAYOUT = dict(margin=dict(l=55, r=15, t=40, b=45), height=360, legend=dict(orientation="h", y=-0.22), template="plotly_white")


def _fest(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def form_label(k: int) -> str:
    return "k = 1 (Fächer)" if k == 1 else f"k = {k}"


def build_formen(live: dict, referenz: dict | None, titel: str):
    """Erststufen-Regret je Form: Punkte = gezogene Bäume der gewählten Instanz (live), Raute = Mittel über die 16 Instanzen der Menge (eingefroren, falls gemessen)."""
    fig = go.Figure()
    for k, d in live["formen"].items():
        y = np.array(d["reg1"])
        fig.add_trace(go.Scatter(x=[form_label(k)] * len(y), y=y, mode="markers", name=f"{form_label(k)}: {d['nodes']} Knoten", marker=dict(color=C.FORM_FARBEN[k], size=8, opacity=0.75),
                                 hovertemplate="Regret %{y:.3f} %<extra></extra>"))
    if referenz:
        ks = [k for k in live["formen"] if k in referenz]
        fig.add_trace(go.Scatter(x=[form_label(k) for k in ks], y=[referenz[k][0] for k in ks], mode="markers", name="Mittel der 16 Instanzen (eingefroren)",
                                 error_y=dict(type="data", array=[referenz[k][1] for k in ks], visible=True, color="#444"),
                                 marker=dict(symbol="diamond", size=12, color="rgba(0,0,0,0)", line=dict(color="#222", width=2)),
                                 hovertemplate="Mittel %{y:.3f} %<extra></extra>"))
    fig.update_layout(title=titel, yaxis_title="Erststufen-Regret (% von V*)", **_LAYOUT)
    return _fest(fig)


def build_fortsetzung(tab: dict, titel: str):
    """Mehrkosten gegen die exakte Politik je Form und Fortsetzung (Mittel über die Instanzen mit Standardfehler), zwei Mengen nebeneinander, logarithmische Achse."""
    mengen = sorted(tab)
    fig = make_subplots(rows=1, cols=len(mengen), subplot_titles=[f"Menge {m}" for m in mengen], shared_yaxes=True)
    farben = {"oosN": "#b5483a", "oosF": "#2F6B65", "reg1": "#4c78a8"}
    namen = {"oosN": "nächster Knoten", "oosF": "frisch", "reg1": "Erststufen-Regret (ohne Fortsetzung)"}
    for col, m in enumerate(mengen, start=1):
        for key in ("oosN", "oosF", "reg1"):
            ks = sorted(tab[m][key])
            fig.add_trace(go.Bar(x=[form_label(k) for k in ks], y=[tab[m][key][k][0] for k in ks], name=namen[key], marker_color=farben[key],
                                 error_y=dict(type="data", array=[tab[m][key][k][1] for k in ks], visible=True), showlegend=(col == 1), legendgroup=key,
                                 hovertemplate="%{y:.2f} %<extra></extra>"), row=1, col=col)
    fig.update_yaxes(type="log", title_text="Mehrkosten bzw. Regret (% von V*, logarithmisch)", row=1, col=1)
    fig.update_layout(title=titel, barmode="group", **_LAYOUT)
    return _fest(fig)


def build_wahl(live: dict, titel: str):
    """Optimalwert z des Baums gegen seine Güte; der Baum mit dem kleinsten z ist markiert, die Linie ist das Mittel der Güte."""
    z, g, j = live["z"], live["guete"], live["j_min"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=z, y=g, mode="markers", name="gezogene Bäume", marker=dict(color=C.COLOR_LINE, size=9),
                             hovertemplate="z = %{x:.3f}<br>Güte %{y:.3f} %<extra></extra>"))
    fig.add_trace(go.Scatter(x=[z[j]], y=[g[j]], mode="markers", name="Baum mit kleinstem z", marker=dict(color="#b5483a", size=15, symbol="star")))
    fig.add_hline(y=float(g.mean()), line_dash="dot", line_color="#888", annotation_text="Mittel aller Bäume", annotation_position="top left")
    fig.add_vline(x=live["V"], line_dash="dash", line_color="#2F6B65", annotation_text="wahrer Wert V*", annotation_position="bottom right")
    fig.update_layout(title=titel, xaxis_title="Optimalwert z des Baums", yaxis_title=f"Güte: {live['mass']} (% von V*)", **_LAYOUT)
    return _fest(fig)


def build_groesse(T: int, b: int, k_gewaehlt: int):
    """Knotenzahl je Form k bei gleichem T und b (logarithmisch); die gewählte Form ist hervorgehoben."""
    from bve_tree import n_nodes

    ks = list(range(1, T + 1))
    nodes = [n_nodes([b] * k + [1] * (T - k)) for k in ks]
    farben = ["#b5483a" if k == min(k_gewaehlt, T) else C.COLOR_GRAU for k in ks]
    fig = go.Figure(go.Bar(x=[f"k = {k}" for k in ks], y=nodes, marker_color=farben, hovertemplate="%{y} Knoten<extra></extra>"))
    fig.add_hline(y=C.MAX_LP_KNOTEN, line_dash="dot", line_color="#888", annotation_text="Obergrenze fürs Lösen in der App", annotation_position="top left")
    fig.update_layout(title=f"Knotenzahl bei b = {b} Kindern und T = {T} Stufen", yaxis_title="Knoten (logarithmisch)", yaxis_type="log", **_LAYOUT)
    return _fest(fig)


def build_eingang(werte: dict, gewaehlt: tuple[bool, int] | None):
    """Lücke der Neuplanung zweistufig (NZ) gegen die mehrstufige Lösung je Instanz, nach Größe sortiert; ohne und mit Fixkosten."""
    fig = go.Figure()
    for fix, name, farbe in ((False, "ohne Fixkosten", C.COLOR_GRAU), (True, "mit Fixkosten", "#b5483a")):
        rows = sorted(werte[fix], key=lambda r: r[1])
        fig.add_trace(go.Scatter(x=list(range(1, len(rows) + 1)), y=[r[1] for r in rows], mode="markers", name=name, marker=dict(color=farbe, size=7),
                                 text=[f"Instanz {r[0] + 1}" for r in rows], hovertemplate="%{text}: %{y:.2f} %<extra></extra>"))
        if gewaehlt and gewaehlt[0] == fix:
            hit = [j for j, r in enumerate(rows) if r[0] == gewaehlt[1] - 1]
            if hit:
                fig.add_trace(go.Scatter(x=[hit[0] + 1], y=[rows[hit[0]][1]], mode="markers", name="gewählte Instanz", marker=dict(symbol="circle-open", size=16, color="#000", line=dict(width=2))))
    fig.add_hline(y=1.0, line_dash="dot", line_color="#888", annotation_text="1 %", annotation_position="top left")
    fig.update_layout(title="Lücke NZ gegen mehrstufig je Instanz (nach Größe sortiert)", xaxis_title="Instanzen, nach Lücke sortiert", yaxis_title="(NZ − MS)/MS in %", **_LAYOUT)
    return _fest(fig)


def build_nested(res: dict):
    """Die zwei Bäume des Nested-Distance-Beispiels: Knotenwerte Stufe 1 und 2; im Baum B verrät Stufe 1 den Zweig."""
    n = res["n"]
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Baum A: Stufe 1 verrät nichts", f"Baum B: Stufe 1 = ±1/{n} verrät den Zweig"])
    for col, (pfade, name) in enumerate(((res["pfade_a"], "A"), (res["pfade_b"], "B")), start=1):
        for (w1, w2), _p in pfade:
            fig.add_trace(go.Scatter(x=[0, 1, 2], y=[0, float(w1), float(w2)], mode="lines+markers+text", line=dict(color=C.COLOR_LINE), marker=dict(size=9, color=C.COLOR_LINE),
                                     text=["", f"{float(w1):.3g}", f"{float(w2):+.0f}"], textposition="top center", showlegend=False,
                                     hovertemplate="Stufe %{x}: %{y:.4g}<extra>Baum " + name + "</extra>"), row=1, col=col)
    fig.update_xaxes(tickvals=[0, 1, 2], ticktext=["Wurzel", "Stufe 1", "Stufe 2"])
    fig.update_yaxes(range=[-1.6, 1.6])
    fig.update_layout(title=f"Zwei Bäume, Wasserstein-Abstand der Pfadverteilungen 1/{n}", **_LAYOUT)
    return _fest(fig)
