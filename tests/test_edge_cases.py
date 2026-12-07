"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): kleinste und größte Bäume, Budgetgrenzen, Gleichstände, fehlende Streuung."""

import math

import numpy as np
import pytest

import bve_constants as C
import bve_draw
import bve_live as LV
import bve_tree as T
from bve_stats import mean_se, ranks, spearman


def test_branching_with_more_forming_stages_than_stages_is_clamped():
    br, n = T.shape_branching(3, 8, 100)
    assert len(br) == 3 and n == T.n_nodes(br) <= 100
    assert T.shape_branching(3, 3, 100) == (br, n)


def test_budget_smaller_than_the_smallest_tree_is_an_error():
    with pytest.raises(ValueError):
        T.shape_branching(8, 1, 8)            # der kleinste Baum hat T + 1 = 9 Knoten
    assert T.shape_branching(8, 1, 9)[1] == 9


def test_budget_is_inclusive():
    br, n = T.shape_branching(3, 1, 10)       # [3, 1, 1] hat genau 10 Knoten
    assert n == 10 and T.n_nodes(br) == 10
    assert T.shape_branching(3, 1, 9)[1] <= 9


def test_chain_has_t_plus_one_nodes_and_unit_branching_formulas():
    assert T.n_nodes([1] * 5) == 6
    assert T.uniform_nodes(1, 5) == 6 and T.uniform_nodes(2, 3) == 15
    assert T.fan_nodes(10, 8) == 81 and T.fan_nodes(1, 1) == 2


def test_full_tree_of_the_tiny_instance_has_geometric_node_counts_and_unit_mass(winz):
    tr = T.make_tree(winz, 0, 0, "full")
    assert tr.n == 1 + 2 + 4
    for s in range(3):
        assert tr.prob[tr.depth == s].sum() == pytest.approx(1.0)


def test_path_tree_has_one_child_per_stage(winz):
    tr = T.make_tree(winz, 0, 0, "path", path=[2, 0])
    assert tr.n == 3 and list(tr.dem[1:]) == [2.0, 0.0] and list(tr.depth) == [0, 1, 2]


def test_unknown_tree_mode_is_an_error(winz):
    with pytest.raises(ValueError):
        T.make_tree(winz, 0, 0, "zufall")


def test_size_experiment_clamps_k_to_t_and_only_counts_above_the_limit():
    klein = LV.live_groesse(2, 2, 8)
    assert klein["k"] == 2 and klein["nodes"] == 7 and klein["gelost"]
    gross = LV.live_groesse(8, 4, 8)
    assert gross["nodes"] == 87381 > C.MAX_LP_KNOTEN and not gross["gelost"] and gross["cols"] is None


def test_rank_correlation_without_variance_is_not_determinable():
    assert math.isnan(spearman([1, 2, 3], [5, 5, 5]))
    assert math.isnan(spearman([1.0], [2.0]))


def test_ranks_use_mean_rank_for_ties():
    assert list(ranks([3, 1, 3, 2])) == [3.5, 1.0, 3.5, 2.0]


def test_mean_and_standard_error_of_a_single_value():
    m, se = mean_se([4.0])
    assert m == 4.0 and math.isnan(se)


def test_block_draws_are_in_the_open_unit_interval_and_empty_block_is_empty():
    r = bve_draw.Draws(1)
    u = r.uniform(1000)
    assert u.min() >= 0.0 and u.max() < 1.0
    assert len(r.uniform(0)) == 0 and isinstance(u, np.ndarray)
