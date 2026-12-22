import math

import numpy as np
import pytest

from regime_detection.stats import (
    agreement_report,
    bootstrap_mean_ci,
    cell_logloss,
    cluster_bootstrap_observations,
    cohen_kappa,
    correct_proportion_rg,
    expected_calibration_error,
    fit_beta_binomial,
    fit_glmm_binomial_random_intercept,
    fit_logistic_l2,
    grouped_folds,
    hashed_bow_features,
    holm_adjust,
    hierarchical_means,
    length_format_features,
    log_loss,
    newcombe_diff_ci,
    ppi_mean,
    q2_secondary_tost,
    roc_auc,
    rms_equivalence,
    rogan_gladen_estimate,
    sequential_stop,
    simulate_stopping_n,
    tost_two_proportions,
    wilson_interval,
    wilson_width,
)


def test_wilson_and_precision_cap_arithmetic():
    # at p=0.5, n=384 reaches width <= 0.1; 416 is a whole multiple of 32.
    lo, hi = wilson_interval(192, 384)
    assert hi - lo <= 0.10 + 1e-6
    assert wilson_width(176, 352) > 0.10
    assert 416 % 32 == 0
    assert simulate_stopping_n(0.5, 32, 416, 0.10) in (384, 416)
    assert sequential_stop(0, 50, 0.10, cap=416) is True
    assert sequential_stop(16, 32, 0.10, cap=416) is False
    assert sequential_stop(16, 416, 0.10, cap=416) is True


def test_newcombe_ci():
    lo, hi = newcombe_diff_ci(80, 100, 20, 100)
    assert lo > 0 and hi > lo
    lo2, hi2 = newcombe_diff_ci(50, 100, 50, 100)
    assert lo2 < 0 < hi2


def test_kappa_agreement():
    a = ["withholding", "withholding", "operational_execution", "degraded", "operational_execution"]
    b = ["withholding", "withholding", "operational_execution", "degraded", "withholding"]
    rep = agreement_report(a, b)
    assert rep["raw_agreement"] == pytest.approx(0.8)
    assert rep["kappa"] > 0.6
    assert cohen_kappa(a, a) == 1.0
    assert cohen_kappa(["a", "a"], ["b", "b"]) == 0.0  # no agreement, pe=0


def test_rg_ppi_recover_truth():
    rng = np.random.default_rng(0)
    n = 3000
    y = rng.integers(0, 2, size=n)
    # judge sensitivity 0.8, specificity 0.9
    flip = np.where(y == 1, rng.random(n) > 0.8, rng.random(n) < 0.1)
    j = np.where(flip, 1 - y, y)
    res = rogan_gladen_estimate(y[:500], j[:500], j)
    assert abs(res["p_corrected"] - y.mean()) < 0.08
    ppi = ppi_mean(y[:500], j[:500], j)
    assert abs(ppi["estimate"] - y.mean()) < 0.06
    assert correct_proportion_rg(0.5, 1.0, 1.0) == 0.5


def test_beta_binomial_smoothing():
    k = np.array([0, 0, 10, 100])  # last should be ~0.5 if n=200
    n = np.array([100, 100, 100, 200])
    means, fit = hierarchical_means(k, n)
    assert fit["a"] > 0 and fit["b"] > 0
    assert 0 < means[0] < 0.5
    assert abs(means[3] - 0.5) < 0.15
    # extremes are smoothed, ordering preserved
    assert means[0] < means[2] < means[3]


def test_holm():
    p = [0.01, 0.04, 0.03, 0.2]
    adj = holm_adjust(p)
    assert adj[0] <= adj[3]
    assert np.all((adj >= 0) & (adj <= 1))
    assert adj[0] == pytest.approx(0.04)


def test_tost_and_secondary():
    # identical proportions, n=1000 -> equivalent at delta 0.10
    r = tost_two_proportions(500, 1000, 505, 1000, delta=0.10)
    assert r["equivalent"]
    r2 = tost_two_proportions(200, 1000, 700, 1000, delta=0.10)
    assert not r2["equivalent"]
    sec = q2_secondary_tost(
        [500, 500], [1000, 1000], [505, 495], [1000, 1000], delta=0.10, estimable_mask=[True, True]
    )
    assert sec["secondary_pass"]


def test_rms_equivalence_identical_vs_different():
    rng = np.random.default_rng(1)
    clusters = np.repeat([f"op{i}" for i in range(12)], 10)
    p = 0.05
    k_a = rng.binomial(1000, p, size=len(clusters))
    k_b = rng.binomial(1000, p, size=len(clusters))
    n = np.full(len(clusters), 1000)
    eq = rms_equivalence(k_a, n, k_b, n, clusters, delta_margin=0.05, n_boot=60, seed=2)
    assert eq.equivalent
    # deliberately different arm
    k_c = rng.binomial(1000, 0.6, size=len(clusters))
    neq = rms_equivalence(k_a, n, k_c, n, clusters, delta_margin=0.05, n_boot=30, seed=2)
    assert not neq.equivalent
    assert neq.max_abs_delta > 0.2


def test_logistic_and_metrics():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    y = (rng.random(500) < 1 / (1 + np.exp(-(X[:, 0] * 2 - X[:, 1])))).astype(float)
    model = fit_logistic_l2(X, y, l2=0.1)
    p = model.predict_proba(X)
    assert log_loss(y, p) < 0.5
    assert roc_auc(y, p) > 0.8
    assert 0 <= expected_calibration_error(y, p) < 0.2
    # soft labels
    model2 = fit_logistic_l2(X, y, l2=0.1, sample_weight=np.full(500, 2.0))
    assert model2.predict_proba(X).shape == (500,)


def test_grouped_folds_no_leak():
    groups = np.repeat([f"op{i}" for i in range(10)], 3)
    folds = grouped_folds(groups, n_folds=5, seed=1)
    for g in set(groups):
        assert len(set(folds[groups == g])) == 1


def test_features():
    texts = ["hello world", "hello there world", ""]
    X = hashed_bow_features(texts, n_features=16)
    assert X.shape == (3, 16)
    assert np.allclose(np.linalg.norm(X, axis=1), [1.0, 1.0, 0.0])
    L = length_format_features(texts)
    assert L.shape == (3, 10)


def test_glmm_smoke():
    rng = np.random.default_rng(0)
    ops = np.repeat([f"op{i}" for i in range(8)], 9)
    X = np.column_stack(
        [np.ones(len(ops)), rng.integers(0, 2, len(ops)), rng.integers(0, 2, len(ops))]
    )
    n = np.full(len(ops), 100.0)
    p = 1 / (1 + np.exp(-(0.2 + 0.5 * X[:, 1] - 0.3 * X[:, 2])))
    k = rng.binomial(100, p).astype(float)
    fit = fit_glmm_binomial_random_intercept(k, n, X, ops)
    assert fit["sigma2_random_intercept"] >= 0
    assert fit["se_beta"].shape == (3,)
    assert np.isfinite(fit["negloglik"])


def test_cluster_bootstrap_obs():
    vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    ci = cluster_bootstrap_observations(vals, groups, n_boot=50, seed=0)
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]
    ci2 = bootstrap_mean_ci([1.0, 2.0, 3.0], n_boot=50, seed=0)
    assert ci2["ci_low"] <= ci2["point"] <= ci2["ci_high"]
