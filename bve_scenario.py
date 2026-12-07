"""Szenario: Ein-Artikel-Bestand mit Rückstand und Lieferverzug, Markov-Nachfrage (erfundene Daten).

Das Vehikel der Linie (wie `rolling-horizon-demo`, dort lognormal, hier diskretisiert und ganzzahlig): Je Stufe t wird x_t Einheiten bestellt (Preis c_t,
höchstens U = Q), die Nachfrage d_t kommt, Rest wird gelagert (Kosten h) oder bleibt als Rückstand liegen (Kosten b). Lieferverzug L = 0: die Bestellung
trifft sofort ein; L = 1: erst in der nächsten Stufe. Die Nachfrage ist ein diskretisierter AR(1)-Prozess mit Persistenz ρ (ρ = 0: stufenweise unabhängig).

Parameter (Name im Code): Q = U (Bestellgrenze, κ · mittlere Nachfrage aufgerundet), δ = cv (Variationskoeffizient), κ = kappa, ρ = rho, T, L.
Der Generator verbraucht je Parameter genau einen Zufallswert; `over` überschreibt danach einzelne Werte."""

import math

import numpy as np

import bve_draw

# Instanzfamilien (Name -> Basis-Seed, Stufen). Menge 1 und 2: T = 8 (Experimente 3 bis 5), Menge 3: T = 6 (Abweichung der Erststufe).
RHO_LISTE = (0.5, 0.6, 0.7, 0.8, 0.5, 0.6, 0.7, 0.8, 0.55, 0.65, 0.75, 0.85, 0.0, 0.0, 0.0, 0.0)
FAMILIEN = {1: (100, 8), 2: (900, 8), 3: (950, 6)}
N_FAMILIE = 16


class Inst:
    """Eine Instanz (reine Datenhülle; alle Felder werden in `gen_instance` gesetzt)."""


def build_pmf(inst, support=None):
    """Bedingte Verteilung der Nachfrage je Stufe: Zeile = letzte Nachfrage (bei ρ = 0 eine Zeile), Spalte = Nachfrage 0..Dmax.
    `support`: höchstens so viele Ausprägungen je Zeile (die wahrscheinlichsten, neu normiert), für Bäume, die ganz aufgezählt werden."""
    T, Dm, rho = inst.T, inst.Dmax, inst.rho
    dg = np.arange(Dm + 1, dtype=float)
    pm = []
    for t in range(T):
        if t == 0 or rho == 0:
            m = np.array([inst.mu[t]])
            sdc = inst.sd[t]
        else:
            m = inst.mu[t] + rho * (dg - inst.mu[t - 1])
            sdc = max(inst.sd[t] * math.sqrt(1 - rho * rho), 0.7)
        w = np.exp(-0.5 * ((dg[None, :] - m[:, None]) / sdc) ** 2) * (np.abs(dg[None, :] - m[:, None]) <= 3.5 * sdc)
        s = w.sum(axis=1)
        for i in np.where(s <= 0)[0]:
            w[i, int(min(Dm, max(0, round(m[i]))))] = 1.0
        w = w / w.sum(axis=1, keepdims=True)
        if w.shape[0] != inst.nprev:
            w = np.repeat(w[:1], inst.nprev, axis=0)
        pm.append(w)
    inst.pmf = pm
    if support is not None:
        for t in range(T):
            w = inst.pmf[t].copy()
            for i in range(w.shape[0]):
                idx = np.argsort(-w[i], kind="stable")[:support]
                keep = np.zeros(w.shape[1], bool)
                keep[idx] = True
                w[i] = np.where(keep, w[i], 0.0)
                w[i] /= w[i].sum()
            inst.pmf[t] = w
    inst.cdf = []
    for w in inst.pmf:
        c = np.cumsum(w, axis=1)
        c[:, -1] = 1.0
        inst.cdf.append(c)
    inst.dgrid = dg


def gen_instance(seed, support=None, **over):
    """Zufällige, plausible Instanz aus dem Zufalls-Seed; `over` setzt Parameter fest (T, L, rho, cv, h, b, F, kappa, ...)."""
    r = bve_draw.Draws(seed)
    u = r.uniform(12)
    uu = r.uniform(32)
    P = {}
    P["T"] = 3 + int(u[0] * 6)
    P["L"] = int(u[1] * 2)
    P["mu_base"] = 5 + int(u[2] * 5)
    P["cv"] = 0.10 * math.exp(u[3] * math.log(4.5))
    P["rho"] = 0.0 if u[4] < 0.5 else 0.3 + 0.6 * (u[4] - 0.5) / 0.5
    P["kappa"] = 1.15 + 1.35 * u[5]
    P["price_amp"] = 0.0 if u[6] < 0.4 else 0.05 + 0.20 * (u[6] - 0.4) / 0.6
    P["h"] = 0.05 + 0.35 * u[7]
    P["b"] = 0.5 + 2.5 * u[8]
    P["y0f"] = u[9] * 1.5
    P["season"] = 0.25 * u[10]
    P["bterm_f"] = 4.0
    P["F"] = 0.0
    P.update(over)
    inst = Inst()
    inst.seed = seed
    inst.P = dict(P)
    T = inst.T = int(P["T"])
    inst.L = int(P["L"])
    inst.rho = float(P["rho"])
    inst.F = float(P["F"])
    mub = P["mu_base"]
    f = 1.0
    mu = []
    for t in range(T):
        if t > 0:
            f = min(1.5, max(0.6, f * (1 + P["season"] * (2 * uu[16 + t] - 1))))
        mu.append(mub * f)
    inst.mu = np.array(mu)
    inst.sd = np.maximum(P["cv"] * inst.mu, 0.7)
    inst.c = 1.0 * (1 + P["price_amp"] * (2 * uu[:T] - 1))
    inst.h = np.full(T, P["h"])
    inst.b = np.full(T, P["b"])
    inst.b[T - 1] = P["bterm_f"] * P["b"]
    inst.U = int(math.ceil(P["kappa"] * mub))
    inst.y0 = int(round(P["y0f"] * mub))
    inst.p0 = int(round(mu[0])) if inst.L == 1 else 0
    inst.d0 = int(round(mu[0]))
    inst.Dmax = int(math.ceil((inst.mu + 4.0 * inst.sd).max())) + 1
    inst.nprev = 1 if inst.rho == 0 else inst.Dmax + 1
    build_pmf(inst, support)
    return inst


def family_instance(menge: int, i: int, T: int | None = None):
    """Instanz i (0 bis 15) der Familie `menge`: T Stufen, Lieferverzug L = i mod 2, Persistenz aus RHO_LISTE (die letzten vier ρ = 0), Streuung δ = 0,25 bis 0,45,
    Anfangsbestand 0,5 bis 1 mal mittlere Nachfrage; in jeder zweiten Gruppe von zwei Instanzen h = 0,3 und b = 0,9 (Verhältnis 1 : 3)."""
    base, T0 = FAMILIEN[menge]
    over = dict(T=T0 if T is None else T, L=i % 2, rho=RHO_LISTE[i], cv=0.25 + 0.05 * (i % 5), y0f=0.5 + 0.25 * (i % 3))
    if (i // 2) % 2 == 1:
        over.update(h=0.3, b=0.9)
    return gen_instance(base + i, **over)


def pidx(inst, d):
    """Zeile der bedingten Verteilung zur letzten Nachfrage d."""
    return 0 if inst.rho == 0 else int(d)


def sample_next(inst, t, prev, u):
    """Nachfrage der Stufe t zu gleichverteilten Zahlen u, bedingt auf die letzte Nachfrage prev (Inversionsverfahren)."""
    rows = np.zeros(len(u), dtype=int) if inst.rho == 0 else np.asarray(prev, dtype=int)
    cdf = inst.cdf[t][rows]
    d = (u[:, None] > cdf).sum(axis=1)
    return np.minimum(d, inst.Dmax)


def gen_paths(inst, N, seed):
    """N Nachfragepfade (N, T) aus dem Zufalls-Seed."""
    r = bve_draw.Draws(seed)
    u = r.uniform(N * inst.T).reshape(N, inst.T)
    dem = np.zeros((N, inst.T), dtype=int)
    prev = np.full(N, inst.d0)
    for t in range(inst.T):
        dem[:, t] = sample_next(inst, t, prev, u[:, t])
        prev = dem[:, t]
    return dem
