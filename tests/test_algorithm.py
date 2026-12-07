"""Einheiten des Kerns an Mini-Instanzen, von Hand gerechnet (DEMO-PLAYBOOK §1b): Zufall, Knotenzahlen, Handbeispiele in Brüchen, Erweiterte Form, Statistik."""

import itertools
from fractions import Fraction as Fr

import numpy as np
import pytest

import bve_dp
import bve_draw
import bve_ef
import bve_hand as H
import bve_rng
import bve_scenario as S
import bve_stats as ST
import bve_tree as T
from bve_tree import Tree


# ---------------------------------------------------------------------------------------------------------------------------------------
# Zufall
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_splitmix64_seed_0_bekannte_folge():
    """Referenzwerte der Definition (Vigna): Zufalls-Seed 0 gibt 0xE220A8397B1DCDAF und danach 0x6E789E6AA1B965F4."""
    r = bve_rng.SplitMix64(0)
    assert r.next_u64() == 0xE220A8397B1DCDAF
    assert r.next_u64() == 0x6E789E6AA1B965F4


@pytest.mark.parametrize("seed", [0, 1, 424242, 2 ** 63 + 5])
def test_blockziehung_gleich_einzelziehung(seed):
    a, b = bve_draw.Draws(seed), bve_rng.SplitMix64(seed)
    block = a.uniform(37)
    einzeln = np.array([b.random() for _ in range(37)])
    assert np.array_equal(block, einzeln)
    assert a.state == b.state                       # der Zustand rückt gleich weit vor
    assert a.uniform(5).tolist() == [b.random() for _ in range(5)]


def test_leere_blockziehung_aendert_nichts():
    r = bve_draw.Draws(3)
    s = r.state
    assert len(r.uniform(0)) == 0 and r.state == s


def test_teilstroeme_sind_wiederholbar_und_verschieden():
    a1, a2 = bve_draw.sub_stream(10, 0).uniform(4), bve_draw.sub_stream(10, 0).uniform(4)
    b = bve_draw.sub_stream(10, 1).uniform(4)
    assert np.array_equal(a1, a2) and not np.array_equal(a1, b)
    assert not np.array_equal(bve_draw.sub_stream(11, 0).uniform(4), a1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# Knotenzahlen: Formel gegen Aufzählung (zweiter Weg: Ebene für Ebene zählen, und die Knoten des wirklich gezogenen Baums)
# ---------------------------------------------------------------------------------------------------------------------------------------
def _ebenen(br):
    lv = [1]
    for b in br:
        lv.append(lv[-1] * b)
    return lv


@pytest.mark.parametrize("b", [2, 3, 4])
@pytest.mark.parametrize("stufen", range(1, 6))
def test_gleichmaessiger_baum_formel_gegen_ebenen(b, stufen):
    assert T.uniform_nodes(b, stufen) == sum(_ebenen([b] * stufen)) == (b ** (stufen + 1) - 1) // (b - 1)


def test_knotenzahl_b1_ist_stufen_plus_eins():
    assert T.uniform_nodes(1, 5) == 6


@pytest.mark.parametrize("S_, stufen", [(5, 3), (74, 8), (300, 8)])
def test_faecher_knotenzahl(S_, stufen):
    assert T.fan_nodes(S_, stufen) == 1 + S_ * stufen == sum(_ebenen([S_] + [1] * (stufen - 1)))


def test_profile_aus_den_messungen():
    assert T.n_nodes([3, 3, 2, 1, 1]) == 1 + 3 + 9 + 18 + 18 + 18 == 67
    assert T.n_nodes([2] * 8) == 511 and T.n_nodes([74] + [1] * 7) == 593


def test_zahl_der_pfade_bei_gleicher_knotenzahl():
    """Bei 511 bis 593 Knoten hat der Fächer 74 Pfade, k = 8 mit 2 Kindern 256."""
    assert _ebenen([2] * 8)[-1] == 256 and _ebenen([74] + [1] * 7)[-1] == 74


def test_form_unter_budget_600_und_2400_hat_die_gemessenen_knoten():
    """Aus den Messungen: Budget 600 → Fächer 593, k = 8 511; Budget 2400 → Fächer 2393 (Instanz mit T = 8)."""
    assert T.shape_branching(8, 1, 600) == ([74] + [1] * 7, 593)
    assert T.shape_branching(8, 8, 600) == ([2] * 8, 511)
    assert T.shape_branching(8, 1, 2400)[1] == 2393


@pytest.mark.parametrize("k", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("budget", [600, 2400])
def test_budget_wird_nie_ueberschritten_und_fast_ausgeschoepft(k, budget):
    br, n = T.shape_branching(8, k, budget)
    assert n == T.n_nodes(br) <= budget and n > 0.6 * budget and len(br) == 8
    assert br[k:] == [1] * (8 - k) and min(br[:k]) >= 2


def test_formen_unterscheiden_sich_und_k_wird_auf_t_begrenzt():
    profile = {k: tuple(T.shape_branching(8, k, 600)[0]) for k in (1, 2, 3, 4, 8)}
    assert len(set(profile.values())) == 5
    assert T.shape_branching(4, 9, 600) == T.shape_branching(4, 4, 600)


def test_budget_kleiner_als_der_kleinste_baum_ist_ein_fehler():
    with pytest.raises(ValueError):
        T.shape_branching(8, 1, 5)


def test_gezogener_baum_hat_die_knoten_der_formel():
    inst = S.family_instance(1, 0)
    for k in (1, 3, 8):
        br, n = T.shape_branching(8, k, 600)
        tr = T.make_tree(inst, 0, inst.d0, "sample", br, bve_draw.sub_stream(5, k))
        assert tr.n == n and len(tr.parent) == n and tr.depth.max() == 8
        assert np.isclose(tr.prob[tr.depth == 8].sum(), 1.0)             # Blattgewichte summieren sich zu 1
        assert np.array_equal(np.bincount(tr.depth), _ebenen(br))


def test_voller_baum_hat_alle_pfade_mit_summe_eins():
    inst = S.gen_instance(300, support=3, T=3, rho=0.5, L=0, cv=0.3)
    tr = T.make_tree(inst, 0, inst.d0, "full")
    assert np.isclose(tr.prob[tr.depth == 3].sum(), 1.0)
    paths, probs = T.enumerate_paths(inst, 0, inst.d0)
    assert len(paths) == int((tr.depth == 3).sum()) <= 27 and np.isclose(sum(probs), 1.0)


def test_pfadbaum_und_faecher_aufbau():
    inst = S.gen_instance(300, support=3, T=3, rho=0.0, L=0)
    p = T.make_tree(inst, 0, inst.d0, "path", path=[1, 2, 3])
    assert p.n == 4 and p.dem.tolist() == [float(inst.d0), 1.0, 2.0, 3.0]
    f = T.make_fan(inst, 0, [[1, 2, 3], [0, 0, 0]], [0.4, 0.6])
    assert f.n == 1 + 2 * 3 and f.parent.tolist() == [-1, 0, 0, 1, 2, 3, 4] and np.isclose(f.prob[f.depth == 3].sum(), 1.0)


# ---------------------------------------------------------------------------------------------------------------------------------------
# Handbeispiele in Brüchen
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_winzbestand_voller_baum_gegen_faecher():
    w = H.winzbestand()
    assert w["v_full"] == Fr(23, 10) and w["x_full"] == [2]
    assert w["v_fan"] == Fr(7, 4) and w["x_fan"] == [2]
    assert w["bias"] == Fr(-11, 46) and abs(float(w["bias"]) + 0.2391) < 1e-4
    assert w["regret"] == 0                                              # richtige Erstbestellung trotz 23,9 % Verzerrung des Optimalwerts
    assert w["q"][1] == Fr(33, 10) and w["q"][3] == Fr(385, 100)         # von Hand: Q(1) = 3,3 und Q(3) = 3,85


def test_winzbestand_stufe_zwei_von_hand():
    """Stufe 2 bestellt bis 2 und kostet c·(2 − y1) + 1: ab y1 = 2 und y1 = 0."""
    c = Fr(1, 10)
    for y1 in (2, 0):
        c2 = min(sum(Fr(1, 2) * H._cost1(x2, y1 + x2 - d2) for d2 in H.D1) for x2 in H.XS)
        assert c2 == c * (2 - y1) + 1


def test_stichprobe_zeitungsjunge_im_kleinen():
    r = H.stichprobe_zeitungsjunge(2)
    assert r["wahr"] == 1 and r["mittel"] == Fr(1, 2) < r["wahr"]


def test_fixkosten_beispiel():
    f = H.fixkosten_beispiel()
    assert f["ms"] == 3 and f["x_ms"] == [2]
    assert f["fan"] == Fr(203, 80) and f["x_fan"] == [0] and f["nz"] == 4
    assert f["gap"] == Fr(1, 3) and f["fan"] < f["ms"]


def test_fixkosten_beispiel_ohne_fixkosten_keine_luecke():
    f = H.fixkosten_beispiel(Fr(0))
    assert f["gap"] == 0 and f["ms"] == f["nz"]


@pytest.mark.parametrize("n", [1, 2, 5, 10, 100])
def test_nested_distance_beispiel(n):
    r = H.nested_beispiel(n)
    assert r["wasserstein"] == Fr(1, n) and r["wasserstein"] > 0          # für jedes endliche n nicht null
    assert r["nested"] == 1 + Fr(1, n)
    assert r["v_a"] == 1 and r["v_b"] == 0
    assert r["schranke_nested"] is True
    assert r["schranke_wasserstein"] is (n == 1)                          # Wasserstein allein schränkt den Wertunterschied nur für n = 1 ein


# ---------------------------------------------------------------------------------------------------------------------------------------
# Erweiterte Form (highspy) an den Handbeispielen
# ---------------------------------------------------------------------------------------------------------------------------------------
def _winz_baum(voll: bool) -> Tree:
    tr = Tree()
    tr.R, tr.t0 = 2, 0
    if voll:
        par, dem, dep = [-1], [0.0], [0]
        for s in (1, 2):
            for n in [i for i in range(len(par)) if dep[i] == s - 1]:
                for d in (0, 2):
                    par.append(n), dem.append(float(d)), dep.append(s)
        prob = [1.0] + [0.5 ** s for s in dep[1:]]
    else:
        paths = list(itertools.product((0, 2), (0, 2)))
        par, dem, dep = [-1], [0.0], [0]
        for s in (1, 2):
            for j, pa in enumerate(paths):
                idx = len(par)
                par.append(0 if s == 1 else idx - len(paths)), dem.append(float(pa[s - 1])), dep.append(s)
        prob = [1.0] + [0.25] * 8
    tr.parent, tr.dem, tr.depth, tr.prob = np.array(par), np.array(dem), np.array(dep), np.array(prob)
    tr.n = len(par)
    return tr


def test_ef_winzbestand_voller_baum_und_faecher(winz):
    v = bve_ef.solve_tree(winz, 0, 0, 0, _winz_baum(True))
    f = bve_ef.solve_tree(winz, 0, 0, 0, _winz_baum(False))
    assert v.z == pytest.approx(2.3, abs=1e-9) and v.x0 == pytest.approx(2, abs=1e-9)
    assert f.z == pytest.approx(1.75, abs=1e-9) and f.x0 == pytest.approx(2, abs=1e-9)


def test_ef_spaltenzahl_ist_entscheidungen_plus_zwei_je_knoten(winz):
    v = bve_ef.solve_tree(winz, 0, 0, 0, _winz_baum(True))
    tr = _winz_baum(True)
    assert v.cols == int((tr.depth < tr.R).sum()) + 2 * (tr.n - 1) == 3 + 12
    assert v.iterations > 0 and v.seconds >= 0


def test_ef_mit_fixkosten_mip_gegen_aufzaehlung(fix_winz):
    """Fächer-Optimum 203/80 mit eindeutiger Wurzelbestellung 0 (das Handbeispiel zählt alle Bestellungen 0..4 auf)."""
    tr = Tree()
    tr.R, tr.t0 = 2, 0
    paths = list(itertools.product((0, 2), (0, 2)))
    pr = {0: 0.75, 2: 0.25}
    par, dem, dep, prob = [-1], [0.0], [0], [1.0]
    for s in (1, 2):
        for j, pa in enumerate(paths):
            idx = len(par)
            par.append(0 if s == 1 else idx - len(paths)), dem.append(float(pa[s - 1])), dep.append(s), prob.append(pr[pa[0]] * pr[pa[1]])
    tr.parent, tr.dem, tr.depth, tr.prob, tr.n = np.array(par), np.array(dem), np.array(dep), np.array(prob), len(par)
    sol = bve_ef.solve_tree(fix_winz, 0, 0, 0, tr, fixcost=True)
    assert sol.z == pytest.approx(203 / 80, abs=1e-7) and sol.x0 == pytest.approx(0, abs=1e-9)


def test_lp_status_nicht_optimal_ist_ein_fehler():
    """Ein unzulässiges LP (x = 1 und x = 2 zugleich) wird gemeldet statt still ausgewertet."""
    start = np.array([0, 2], dtype=np.int32)
    with pytest.raises(RuntimeError):
        bve_ef.solve_lp(np.array([1.0]), start, np.array([0, 1], dtype=np.int32), np.array([1.0, 1.0]), 2, [1.0, 2.0], [1.0, 2.0], [0.0], [10.0])


# ---------------------------------------------------------------------------------------------------------------------------------------
# Statistik
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_raenge_mit_gleichstand_mittlere_raenge():
    assert ST.ranks([10, 20, 20, 5]).tolist() == [2.0, 3.5, 3.5, 1.0]


def test_spearman_von_hand():
    assert ST.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert ST.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    # Ränge (1,2,3,4,5) gegen (2,1,4,3,5): d² = 1+1+1+1+0 = 4, rho = 1 − 6·4/(5·24) = 0,8
    assert ST.spearman([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == pytest.approx(0.8)


def test_spearman_ohne_streuung_ist_nicht_bestimmbar():
    assert np.isnan(ST.spearman([1, 2, 3], [5, 5, 5])) and np.isnan(ST.spearman([1], [1]))


def test_mittel_und_standardfehler():
    m, se = ST.mean_se([1.0, 2.0, 3.0, 4.0])
    assert m == 2.5 and se == pytest.approx(np.sqrt(5 / 3) / 2)
    assert np.isnan(ST.mean_se([3.0])[1]) and np.isnan(ST.mean_se([])[0])


# ---------------------------------------------------------------------------------------------------------------------------------------
# Instanz und DP
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_instanz_ist_aus_dem_seed_wiederholbar_und_familie_haelt_ihre_vorgaben():
    a, b = S.family_instance(1, 3), S.family_instance(1, 3)
    assert a.U == b.U and np.array_equal(a.mu, b.mu) and np.array_equal(a.pmf[2], b.pmf[2])
    for menge, T_ in ((1, 8), (2, 8), (3, 6)):
        for i in range(16):
            inst = S.family_instance(menge, i)
            assert inst.T == T_ and inst.L == i % 2 and (inst.rho == 0) == (i >= 12)
            assert all(np.isclose(w.sum(axis=1), 1.0).all() for w in inst.pmf)


def test_dp_winzbestand(winz):
    dp = bve_dp.solve_dp(winz)
    assert dp.V0 == pytest.approx(2.3, abs=1e-12) and dp.x0 == 2
    assert dp.Q0[1] == pytest.approx(3.3, abs=1e-12) and dp.Q0[3] == pytest.approx(3.85, abs=1e-12)
    assert bve_dp.q_interp(dp, 2.5) == pytest.approx(0.5 * (dp.Q0[2] + dp.Q0[3]))      # zwischen ganzen Zahlen linear


def test_dp_mit_fixkosten_fix_winz(fix_winz):
    dp = bve_dp.solve_dp(fix_winz)
    assert dp.V0 == pytest.approx(3.0, abs=1e-12) and dp.x0 == 2


def test_sim_dp_kosten_je_pfad_von_hand(winz):
    """Pfad (2, 2): Stufe 1 bestellt 2, Nachfrage 2 → Kosten 0,2, Bestand 0; Stufe 2 bestellt 2, Nachfrage 2 → 0,2. Summe 0,4."""
    dp = bve_dp.solve_dp(winz)
    assert bve_dp.sim_dp(winz, dp, np.array([[2, 2]]))[0] == pytest.approx(0.4)
    # Pfad (0, 0): Stufe 1 bestellt 2 (Bestand 2, Lager 2), Stufe 2 bestellt 0 (Bestand 2, Lager 2): 0,2 + 2 + 0 + 2 = 4,2
    assert bve_dp.sim_dp(winz, dp, np.array([[0, 0]]))[0] == pytest.approx(4.2)
