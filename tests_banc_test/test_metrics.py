import math

import pytest

from banc_test.metrics import (auc, binary_metrics, bootstrap_ci, bootstrap_ci_clustered, cohen_kappa, cosine,
                               mcnemar_exact, percentiles, rouge_l_f1, wilson_ci)


def test_percentiles():
    assert percentiles([])["p50"] == 0.0
    assert percentiles([1, 2, 3, 4])["p50"] == 2.5


def test_wilson_bounds():
    lo, hi = wilson_ci(9, 10)
    assert 0.55 < lo < 0.9 < hi <= 1.0
    assert wilson_ci(0, 0) == (0.0, 0.0) or all(math.isnan(x) for x in wilson_ci(0, 0))


def test_auc_perfect_random_and_ties():
    assert auc([3, 4], [1, 2]) == 1.0
    assert auc([1, 2], [3, 4]) == 0.0
    assert auc([1], [1]) == 0.5
    assert math.isnan(auc([], [1]))


def test_cohen_kappa():
    assert cohen_kappa(["a", "b", "a"], ["a", "b", "a"]) == 1.0
    assert cohen_kappa(["a", "b", "a", "b"], ["b", "a", "b", "a"]) == pytest.approx(-1.0)


def test_mcnemar():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 10) < 0.01
    assert mcnemar_exact(5, 5) == 1.0


def test_binary_metrics():
    m = binary_metrics(tp=8, fp=2, tn=9, fn=1)
    assert m["precision"] == 0.8
    assert m["fpr"] == pytest.approx(2 / 11)


def test_rouge_and_cosine():
    assert rouge_l_f1("redémarrer le poste", "redémarrer le poste") == 1.0
    assert rouge_l_f1("", "x") == 0.0
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)


def test_bootstrap():
    lo, hi = bootstrap_ci([0.0, 1.0, 1.0], seed=1)
    assert 0.0 <= lo <= hi <= 1.0
    lo, hi = bootstrap_ci_clustered({"t1": [1.0] * 5, "t2": [0.0] * 5}, seed=7, replicates=200)
    assert 0.0 <= lo <= hi <= 1.0
