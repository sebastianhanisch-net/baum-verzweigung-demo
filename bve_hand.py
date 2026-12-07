"""Winzige Beispiele in exakten Brüchen (`fractions`), von Hand nachrechenbar: Verzerrung des Fächers, Verzerrung gezogener Stichproben,
Fixkosten-Gegenfall und Nested Distance. Sie dienen der App als Anschauung und den Tests als Orakel (Aufzählung, kein Löser).

Alle Zahlen sind für **diese** Beispiele ausgerechnet; ein Beispiel ist kein Beleg für Allgemeines (die Messungen stehen in den Experimenten)."""

import itertools
from fractions import Fraction as Fr

# ------------------------------------------------------------------------------------------------
# 1. Winzbestand, zwei Stufen: voller Baum gegen Fächer
#    Nachfrage je Stufe 0 oder 2 mit je 1/2, stufenweise unabhängig; Anfangsbestand 0, Lieferverzug 0, Rückstand;
#    Bestellkosten 1/10 je Einheit, Lager 1, Fehlmenge 3 je Einheit und Stufe; Bestellungen ganz 0..4.
# ------------------------------------------------------------------------------------------------
C1, H1, B1 = Fr(1, 10), Fr(1), Fr(3)
D1 = (0, 2)
XS = range(0, 5)


def _cost1(x, ye):
    return C1 * x + H1 * max(ye, 0) + B1 * max(-ye, 0)


def _q_first(x1):
    """Kosten der mehrstufigen Politik bei Erstbestellung x1 (Stufe 2 weiß d1, nicht d2)."""
    tot = Fr(0)
    for d1 in D1:
        y1 = x1 - d1
        c2 = min(sum(Fr(1, 2) * _cost1(x2, y1 + x2 - d2) for d2 in D1) for x2 in XS)
        tot += Fr(1, 2) * (_cost1(x1, y1) + c2)
    return tot


def _fan_first(x1):
    """Kosten des Fächers bei Erstbestellung x1 (Stufe 2 weiß d1 **und** d2)."""
    tot = Fr(0)
    for d1, d2 in itertools.product(D1, D1):
        y1 = x1 - d1
        tot += Fr(1, 4) * (_cost1(x1, y1) + min(_cost1(x2, y1 + x2 - d2) for x2 in XS))
    return tot


def winzbestand() -> dict:
    """Voller Baum gegen Fächer: Optimalwerte, Erstbestellungen, Verzerrung des Fächer-Optimalwerts, Erststufen-Regret des Fächers."""
    q = {x: _q_first(x) for x in XS}
    f = {x: _fan_first(x) for x in XS}
    v_full = min(q.values())
    v_fan = min(f.values())
    x_full = [x for x in XS if q[x] == v_full]
    x_fan = [x for x in XS if f[x] == v_fan]
    return dict(v_full=v_full, v_fan=v_fan, x_full=x_full, x_fan=x_fan, bias=(v_fan - v_full) / v_full,
                regret=(q[x_fan[0]] - v_full) / v_full, q=q, fan=f)


# ------------------------------------------------------------------------------------------------
# 2. Verzerrung gezogener Stichproben im Kleinen (einstufig): Zeitungsjunge, Nachfrage 0 oder 2, Lager 1, Fehlmenge 3, kein Preis
# ------------------------------------------------------------------------------------------------
def _nv(x, d):
    return H1 * max(x - d, 0) + B1 * max(d - x, 0)


def stichprobe_zeitungsjunge(n: int = 2) -> dict:
    """Wahrer Optimalwert und Mittel der Stichproben-Optimalwerte bei n Ziehungen (alle 2^n Folgen gleich wahrscheinlich)."""
    wahr = min(sum(Fr(1, 2) * _nv(x, d) for d in D1) for x in range(0, 5))
    mittel = Fr(0)
    for draw in itertools.product(D1, repeat=n):
        mittel += Fr(1, 2 ** n) * min(sum(Fr(1, n) * _nv(x, d) for d in draw) for x in range(0, 5))
    return dict(wahr=wahr, mittel=mittel)


# ------------------------------------------------------------------------------------------------
# 3. Fixkosten-Gegenfall, zwei Stufen: Neuplanung zweistufig (NZ) gegen mehrstufig (MS)
#    Nachfrage je Stufe 0 (3/4) oder 2 (1/4), Bestellkosten 1/10 je Einheit, Fixkosten 1 je Bestellung (x > 0), Lager 1/2, Fehlmenge 4, Bestellungen ganz 0..4.
# ------------------------------------------------------------------------------------------------
def fixkosten_beispiel(fixkosten: Fr = Fr(1)) -> dict:
    cc, hh, bb = Fr(1, 10), Fr(1, 2), Fr(4)
    dd = ((0, Fr(3, 4)), (2, Fr(1, 4)))

    def sc(x, ye):
        return (fixkosten if x > 0 else 0) + cc * x + hh * max(ye, 0) + bb * max(-ye, 0)

    def ms_first(x1):
        t = Fr(0)
        for d1, p1 in dd:
            y1 = x1 - d1
            t += p1 * (sc(x1, y1) + min(sum(p2 * sc(x2, y1 + x2 - d2) for d2, p2 in dd) for x2 in XS))
        return t

    def fan_first(x1):
        t = Fr(0)
        for (d1, p1), (d2, p2) in itertools.product(dd, dd):
            y1 = x1 - d1
            t += p1 * p2 * (sc(x1, y1) + min(sc(x2, y1 + x2 - d2) for x2 in XS))
        return t

    ms = min(ms_first(x) for x in XS)
    fan = min(fan_first(x) for x in XS)
    x_fan = [x for x in XS if fan_first(x) == fan]
    x_ms = [x for x in XS if ms_first(x) == ms]
    nz = ms_first(x_fan[0])  # NZ: Erstbestellung aus dem Fächer, danach (mit allem Wissen bis dahin) neu geplant = mehrstufig optimal weiter
    return dict(ms=ms, nz=nz, fan=fan, x_ms=x_ms, x_fan=x_fan, gap=(nz - ms) / ms)


# ------------------------------------------------------------------------------------------------
# 4. Nested Distance (Pflug/Pichler) gegen Wasserstein-Abstand der Pfadverteilungen
#    Baum A: Stufe 1 immer 0, Stufe 2 = +1 oder −1 mit je 1/2. Baum B: Stufe 1 = +1/n oder −1/n, Stufe 2 = +1 bzw. −1 (Stufe 1 verrät den Zweig).
#    Aufgabe: z wird vor Stufe 2 gewählt und darf nur von Stufe 1 abhängen; minimiere E|z − X₂|.
# ------------------------------------------------------------------------------------------------
def _dist(p, q):
    return sum(abs(a - b) for a, b in zip(p, q))


def nested_beispiel(n: int) -> dict:
    """Beide Bäume, Wasserstein-Abstand der Pfadverteilungen (1/n), Nested Distance (1 + 1/n), Optimalwerte (1 und 0) und die Lipschitz-Schranke mit Konstante 1."""
    e = Fr(1, n)
    pfade_a = [((0, 1), Fr(1, 2)), ((0, -1), Fr(1, 2))]
    pfade_b = [((e, 1), Fr(1, 2)), ((-e, -1), Fr(1, 2))]
    # Wasserstein: die Ecken des 2x2-Transportpolytops sind die zwei Zuordnungen
    w_id = sum(Fr(1, 2) * _dist(pfade_a[i][0], pfade_b[i][0]) for i in range(2))
    w_sw = sum(Fr(1, 2) * _dist(pfade_a[i][0], pfade_b[1 - i][0]) for i in range(2))
    wasserstein = min(w_id, w_sw)
    # Nested Distance, Rückwärtsrechnung: B-Knoten haben nur ein Kind, die Kopplung der zweiten Stufe ist erzwungen
    d_plus = Fr(1, 2) * abs(1 - 1) + Fr(1, 2) * abs(-1 - 1)
    d_minus = Fr(1, 2) * abs(1 + 1) + Fr(1, 2) * abs(-1 + 1)
    nested = Fr(1, 2) * (abs(0 - e) + d_plus) + Fr(1, 2) * (abs(0 + e) + d_minus)
    z_grid = [Fr(k, 4) for k in range(-8, 9)]
    v_a = min(sum(pr * abs(z - pa[1]) for pa, pr in pfade_a) for z in z_grid)
    v_b = sum(pr * min(abs(z - pa[1]) for z in z_grid) for pa, pr in pfade_b)
    return dict(n=n, wasserstein=wasserstein, nested=nested, v_a=v_a, v_b=v_b, pfade_a=pfade_a, pfade_b=pfade_b,
                wert_diff=abs(v_a - v_b), schranke_nested=abs(v_a - v_b) <= nested, schranke_wasserstein=abs(v_a - v_b) <= wasserstein)


