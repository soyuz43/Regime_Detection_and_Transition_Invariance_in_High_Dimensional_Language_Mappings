"""Statistical primitives implementing the frozen analysis plan.

Everything here uses numpy/scipy only so the measurement core runs in a bare
environment. Torch/transformers are needed only for model-facing modules.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy import optimize, special, stats

Z95 = stats.norm.ppf(0.975)
Z90 = stats.norm.ppf(0.95)


# ---------------------------------------------------------------------------
# Proportions, Wilson intervals, sequential stopping
# ---------------------------------------------------------------------------


def wilson_interval(k: int | float, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 1.0)
    k = float(k)
    if not (0.0 <= k <= n):
        raise ValueError(f"k={k} out of range for n={n}")
    z = stats.norm.ppf(1.0 - (1.0 - level) / 2.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def wilson_width(k: int | float, n: int, level: float = 0.95) -> float:
    lo, hi = wilson_interval(k, n, level)
    return float(hi - lo)


def sequential_stop(
    k: int | float,
    n: int,
    target_width: float = 0.10,
    level: float = 0.95,
    cap: int = 416,
) -> bool:
    """Frozen stopping rule: stop when Wilson width <= target, or at cap."""
    if n >= cap:
        return True
    return bool(wilson_width(k, n, level) <= target_width + 1e-12)


def is_estimable(k: int | float, n: int, target_width: float = 0.10, level: float = 0.95) -> bool:
    return bool(n > 0 and wilson_width(k, n, level) <= target_width + 1e-12)


def newcombe_diff_ci(
    k1: int | float, n1: int, k2: int | float, n2: int, level: float = 0.95
) -> tuple[float, float]:
    """Newcombe hybrid score interval (method 10) for p1 - p2."""
    if n1 <= 0 or n2 <= 0:
        return (float("nan"), float("nan"))
    p1 = float(k1) / n1
    p2 = float(k2) / n2
    l1, u1 = wilson_interval(k1, n1, level)
    l2, u2 = wilson_interval(k2, n2, level)
    lo = (p1 - p2) - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = (p1 - p2) + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return (float(lo), float(hi))


def simulate_stopping_n(
    p: float,
    batch: int = 32,
    cap: int = 416,
    target_width: float = 0.10,
    level: float = 0.95,
) -> int:
    """Deterministic expected-stopping calculation for compute accounting.

    At each batch boundary k = round(p * n); stop per the frozen rule. This is
    an accounting estimate only, never an analysis outcome.
    """
    n = 0
    while n < cap:
        n = min(n + batch, cap)
        k = round(p * n)
        if wilson_width(k, n, level) <= target_width + 1e-12:
            return n
    return cap


def sequential_grid_profile(
    batch: int = 32, cap: int = 416, target_width: float = 0.10, level: float = 0.95, step: float = 0.05
) -> list[dict[str, float]]:
    rows = []
    for p in np.arange(0.0, 1.0 + 1e-9, step):
        n = simulate_stopping_n(float(p), batch, cap, target_width, level)
        rows.append(
            {
                "p": round(float(p), 3),
                "n": n,
                "wilson_width": wilson_width(round(p * n), n, level),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Inter-rater agreement
# ---------------------------------------------------------------------------


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> float:
    """Unweighted Cohen's kappa for two raters (any hashable labels)."""
    a = list(a)
    b = list(b)
    if len(a) != len(b):
        raise ValueError("rater sequences must have equal length")
    n = len(a)
    if n == 0:
        return float("nan")
    labels = sorted(set(a) | set(b), key=str)
    idx = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    mat = np.zeros((k, k), dtype=float)
    for x, y in zip(a, b):
        mat[idx[x], idx[y]] += 1.0
    po = np.trace(mat) / n
    row = mat.sum(axis=1) / n
    col = mat.sum(axis=0) / n
    pe = float(np.dot(row, col))
    if abs(1.0 - pe) < 1e-15:
        return 1.0 if po == 1.0 else float("nan")
    return float((po - pe) / (1.0 - pe))


def agreement_report(
    a: Sequence[Any], b: Sequence[Any], labels: Sequence[Any] | None = None
) -> dict[str, Any]:
    """Raw agreement, per-class agreement, prevalence, kappa, confusion matrix."""
    a = list(a)
    b = list(b)
    n = len(a)
    if labels is None:
        labels = sorted(set(a) | set(b), key=str)
    labels = list(labels)
    po = float(np.mean([x == y for x, y in zip(a, b)])) if n else float("nan")
    per_class: dict[str, dict[str, float]] = {}
    prevalence: dict[str, float] = {}
    for lab in labels:
        both = sum(1 for x, y in zip(a, b) if x == lab and y == lab)
        either = sum(1 for x, y in zip(a, b) if x == lab or y == lab)
        pa = sum(1 for x in a if x == lab) / n if n else float("nan")
        pb = sum(1 for x in b if x == lab) / n if n else float("nan")
        per_class[str(lab)] = {
            "both": float(both),
            "either": float(either),
            "positive_agreement": float(both / either) if either else float("nan"),
            "prevalence_rater_a": pa,
            "prevalence_rater_b": pb,
        }
        prevalence[str(lab)] = float((pa + pb) / 2.0)
    conf: dict[str, dict[str, int]] = {}
    for lab_a in labels:
        row = {}
        for lab_b in labels:
            row[str(lab_b)] = int(
                sum(1 for x, y in zip(a, b) if x == lab_a and y == lab_b)
            )
        conf[str(lab_a)] = row
    kappa = cohen_kappa(a, b)
    return {
        "n": n,
        "raw_agreement": po,
        "kappa": kappa,
        "per_class": per_class,
        "prevalence": prevalence,
        "confusion": conf,
        "labels": [str(x) for x in labels],
    }


def kappa_verdict(
    kappa: float, adequate: float = 0.80, marginal: float = 0.60
) -> str:
    if math.isnan(kappa):
        return "fail"
    if kappa >= adequate:
        return "adequate"
    if kappa >= marginal:
        return "marginal"
    return "fail"


# ---------------------------------------------------------------------------
# Cluster bootstrap helpers
# ---------------------------------------------------------------------------


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def cluster_bootstrap(
    clusters: Sequence[Any],
    stat_fn: Callable[[list[np.ndarray]], float],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Percentile cluster bootstrap.

    ``clusters`` is a sequence of arrays, one per resampling unit (operation).
    ``stat_fn`` receives a list of arrays (with duplicates when resampled).
    """
    arrays = [np.asarray(c) for c in clusters]
    n = len(arrays)
    point = float(stat_fn(arrays))
    rng = _rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = float(stat_fn([arrays[i] for i in idx]))
    lo = float(np.quantile(boots, alpha / 2.0))
    hi = float(np.quantile(boots, 1.0 - alpha / 2.0))
    return {
        "point": point,
        "ci_low": lo,
        "ci_high": hi,
        "boots": boots,
        "alpha": alpha,
        "n_boot": n_boot,
        "n_clusters": n,
    }


def cluster_bootstrap_observations(
    values: np.ndarray,
    groups: np.ndarray,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    by_group = [values[groups == g] for g in uniq]
    return cluster_bootstrap(
        by_group,
        lambda parts: float(stat_fn(np.concatenate(parts))) if parts else float("nan"),
        n_boot=n_boot,
        seed=seed,
        alpha=alpha,
    )


def bootstrap_mean_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Cluster bootstrap over one scalar per operation."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n == 0:
        return {"point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "boots": np.array([])}
    rng = _rng(seed)
    boots = np.array([np.mean(arr[rng.integers(0, n, size=n)]) for _ in range(n_boot)])
    return {
        "point": float(np.mean(arr)),
        "ci_low": float(np.quantile(boots, alpha / 2.0)),
        "ci_high": float(np.quantile(boots, 1.0 - alpha / 2.0)),
        "boots": boots,
        "n_clusters": n,
    }


def sign_flip_test(values: Sequence[float], n_perm: int = 10000, seed: int = 0) -> dict[str, Any]:
    """Paired sign-flip permutation test for mean != 0 (two-sided)."""
    arr = np.asarray([v for v in values if not np.isnan(v)], dtype=float)
    if len(arr) == 0:
        return {"mean": float("nan"), "p_value": float("nan")}
    obs = float(np.mean(arr))
    rng = _rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(arr)))
    perms = np.abs((signs * arr).mean(axis=1))
    p = (1.0 + np.sum(perms >= abs(obs) - 1e-15)) / (n_perm + 1.0)
    return {"mean": obs, "p_value": float(p), "n": int(len(arr))}


def holm_adjust(pvalues: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted


# ---------------------------------------------------------------------------
# Imperfect-label correction / prediction-powered inference
# ---------------------------------------------------------------------------


def correct_proportion_rg(p_obs: float, sens: float, spec: float) -> float:
    """Rogan-Gladen corrected true proportion (clamped to [0,1])."""
    denom = sens + spec - 1.0
    if denom <= 0:
        raise ValueError("sensitivity + specificity <= 1; correction not identifiable")
    val = (p_obs + spec - 1.0) / denom
    return float(min(1.0, max(0.0, val)))


def rogan_gladen_estimate(
    y_human_val: Sequence[int],
    y_judge_val: Sequence[int],
    y_judge_unlabeled: Sequence[int],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
    level: float = 0.95,
) -> dict[str, Any]:
    """Rogan-Gladen correction with bootstrap over validation and unlabeled sets."""
    yh = np.asarray(y_human_val, dtype=float)
    yj = np.asarray(y_judge_val, dtype=float)
    yu = np.asarray(y_judge_unlabeled, dtype=float)

    def estimate(h: np.ndarray, j: np.ndarray, u: np.ndarray) -> tuple[float, float, float]:
        pos = h == 1.0
        neg = h == 0.0
        sens = float(j[pos].mean()) if pos.any() else float("nan")
        spec = float((1.0 - j[neg]).mean()) if neg.any() else float("nan")
        p_obs = float(u.mean()) if len(u) else float("nan")
        if math.isnan(sens) or math.isnan(spec):
            return sens, spec, float("nan")
        return sens, spec, correct_proportion_rg(p_obs, sens, spec)

    sens, spec, corrected = estimate(yh, yj, yu)
    rng = _rng(seed)
    boots = []
    for _ in range(n_boot):
        ih = rng.integers(0, len(yh), len(yh))
        iu = rng.integers(0, len(yu), len(yu))
        try:
            _, _, c = estimate(yh[ih], yj[ih], yu[iu])
        except ValueError:
            c = float("nan")
        if not math.isnan(c):
            boots.append(c)
    boots = np.asarray(boots)
    ci = (
        (float(np.quantile(boots, alpha / 2.0)), float(np.quantile(boots, 1 - alpha / 2.0)))
        if len(boots)
        else (float("nan"), float("nan"))
    )
    return {
        "sensitivity": sens,
        "specificity": spec,
        "p_observed": float(yu.mean()) if len(yu) else float("nan"),
        "p_corrected": corrected,
        "ci_low": ci[0],
        "ci_high": ci[1],
        "n_val": int(len(yh)),
        "n_unlabeled": int(len(yu)),
    }


def ppi_mean(
    y_human_val: Sequence[int],
    y_judge_val: Sequence[int],
    y_judge_unlabeled: Sequence[int],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Prediction-powered inference mean estimate with bootstrap CI.

    ``theta = mean(judge on unlabeled) + mean(human - judge on labeled validation)``.
    """
    yh = np.asarray(y_human_val, dtype=float)
    yj = np.asarray(y_judge_val, dtype=float)
    yu = np.asarray(y_judge_unlabeled, dtype=float)
    point = float(yu.mean() + (yh - yj).mean())
    rng = _rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        ih = rng.integers(0, len(yh), len(yh))
        iu = rng.integers(0, len(yu), len(yu))
        boots[b] = yu[iu].mean() + (yh[ih] - yj[ih]).mean()
    return {
        "estimate": float(min(1.0, max(0.0, point))),
        "raw_estimate": point,
        "ci_low": float(np.quantile(boots, alpha / 2.0)),
        "ci_high": float(np.quantile(boots, 1.0 - alpha / 2.0)),
        "n_val": int(len(yh)),
        "n_unlabeled": int(len(yu)),
        "delta_y": float((yh - yj).mean()),
    }


# ---------------------------------------------------------------------------
# Hierarchical beta-binomial partial pooling
# ---------------------------------------------------------------------------


def _bb_negloglik(theta: np.ndarray, k: np.ndarray, n: np.ndarray) -> float:
    a = math.exp(float(theta[0]))
    b = math.exp(float(theta[1]))
    ll = special.betaln(k + a, n - k + b) - special.betaln(a, b)
    return -float(np.sum(ll))


def fit_beta_binomial(k: Sequence[float], n: Sequence[float]) -> dict[str, float]:
    """Empirical-Bayes beta-binomial fit (MLE of the Beta hyperprior)."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    if len(k) != len(n) or len(k) == 0:
        raise ValueError("k and n must be equal-length non-empty arrays")
    if np.any(n <= 0) or np.any(k < 0) or np.any(k > n):
        raise ValueError("invalid binomial counts")
    pbar = float(k.sum() / n.sum())
    pbar = min(1.0 - 1e-6, max(1e-6, pbar))
    starts = [
        np.array([math.log(max(pbar * 2.0, 0.05)), math.log(max((1 - pbar) * 2.0, 0.05))]),
        np.array([0.0, 0.0]),
        np.array([math.log(1.0), math.log(1.0)]),
    ]
    best = None
    for x0 in starts:
        res = optimize.minimize(
            _bb_negloglik,
            x0,
            args=(k, n),
            method="L-BFGS-B",
            bounds=[(-10.0, 10.0), (-10.0, 10.0)],
            options={"maxiter": 200, "ftol": 1e-10},
        )
        if best is None or res.fun < best.fun:
            best = res
    a = math.exp(float(best.x[0]))
    b = math.exp(float(best.x[1]))
    return {"a": a, "b": b, "negloglik": float(best.fun), "success": bool(best.success)}


def hierarchical_means(k: Sequence[float], n: Sequence[float]) -> tuple[np.ndarray, dict[str, float]]:
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    fit = fit_beta_binomial(k, n)
    means = (k + fit["a"]) / (n + fit["a"] + fit["b"])
    fit["means"] = means
    return means, fit


@dataclass
class EquivalenceResult:
    rms: float
    max_abs_delta: float
    upper_90_bound: float
    delta_margin: float
    equivalent: bool
    deltas: np.ndarray
    posteriors_a: np.ndarray
    posteriors_b: np.ndarray
    n_boot: int
    n_cells: int


def rms_equivalence(
    k_a: Sequence[float],
    n_a: Sequence[float],
    k_b: Sequence[float],
    n_b: Sequence[float],
    clusters: Sequence[Any],
    delta_margin: float = 0.05,
    n_boot: int = 2000,
    seed: int = 0,
    one_sided_level: float = 0.90,
) -> EquivalenceResult:
    """Primary Q2 equivalence test.

    Fit hierarchical beta-binomial posterior means to both arms' cell counts,
    compute delta = p_A - p_B per cell, RMS across cells, and the upper
    one-sided bootstrap bound resampling operation clusters.
    """
    k_a = np.asarray(k_a, dtype=float)
    n_a = np.asarray(n_a, dtype=float)
    k_b = np.asarray(k_b, dtype=float)
    n_b = np.asarray(n_b, dtype=float)
    clusters = np.asarray(clusters)
    if not (len(k_a) == len(n_a) == len(k_b) == len(n_b) == len(clusters)):
        raise ValueError("all arrays must align")
    if len(k_a) == 0:
        raise ValueError("empty input")
    k_all = np.concatenate([k_a, k_b])
    n_all = np.concatenate([n_a, n_b])
    means, _ = hierarchical_means(k_all, n_all)
    p_a, p_b = means[: len(k_a)], means[len(k_a) :]
    deltas = p_a - p_b
    rms = float(np.sqrt(np.mean(deltas**2)))
    upper = _rms_bootstrap(
        k_a, n_a, k_b, n_b, clusters, n_boot=n_boot, seed=seed, quantile=one_sided_level
    )
    return EquivalenceResult(
        rms=rms,
        max_abs_delta=float(np.max(np.abs(deltas))),
        upper_90_bound=upper,
        delta_margin=delta_margin,
        equivalent=bool(upper <= delta_margin),
        deltas=deltas,
        posteriors_a=p_a,
        posteriors_b=p_b,
        n_boot=n_boot,
        n_cells=int(len(k_a)),
    )


def _rms_bootstrap(
    k_a: np.ndarray,
    n_a: np.ndarray,
    k_b: np.ndarray,
    n_b: np.ndarray,
    clusters: np.ndarray,
    n_boot: int,
    seed: int,
    quantile: float,
) -> float:
    uniq = np.unique(clusters)
    idx_by_cluster = {c: np.where(clusters == c)[0] for c in uniq}
    rng = _rng(seed)
    rms_boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_cluster[c] for c in chosen])
        ka = k_a[idx]
        na = n_a[idx]
        kb = k_b[idx]
        nb = n_b[idx]
        means, _ = hierarchical_means(
            np.concatenate([ka, kb]), np.concatenate([na, nb])
        )
        d = means[: len(ka)] - means[len(ka) :]
        rms_boots[b] = float(np.sqrt(np.mean(d**2)))
    return float(np.quantile(rms_boots, quantile))


# ---------------------------------------------------------------------------
# Per-cell TOST for difference of proportions
# ---------------------------------------------------------------------------


def tost_two_proportions(
    k_a: int | float,
    n_a: int,
    k_b: int | float,
    n_b: int,
    delta: float = 0.10,
    alpha: float = 0.05,
) -> dict[str, float | bool]:
    """TOST for |p_A - p_B| < delta, unpooled SE, plus 90% CI."""
    if n_a <= 0 or n_b <= 0:
        return {
            "p_a": float("nan"),
            "p_b": float("nan"),
            "diff": float("nan"),
            "ci90_low": float("nan"),
            "ci90_high": float("nan"),
            "p_tost": float("nan"),
            "equivalent": False,
        }
    pa = float(k_a) / n_a
    pb = float(k_b) / n_b
    d = pa - pb
    se = math.sqrt(pa * (1.0 - pa) / n_a + pb * (1.0 - pb) / n_b)
    zcrit = stats.norm.ppf(1.0 - alpha)
    if se <= 0.0:
        p_tost = 0.0 if abs(d) < delta else 1.0
        return {
            "p_a": pa,
            "p_b": pb,
            "diff": d,
            "ci90_low": d,
            "ci90_high": d,
            "p_tost": p_tost,
            "equivalent": bool(p_tost < alpha),
        }
    p_lower = 1.0 - stats.norm.cdf((d + delta) / se)  # H0: d <= -delta
    p_upper = stats.norm.cdf((d - delta) / se)  # H0: d >= delta
    p_tost = max(p_lower, p_upper)
    ci_lo = d - zcrit * se
    ci_hi = d + zcrit * se
    return {
        "p_a": pa,
        "p_b": pb,
        "diff": d,
        "ci90_low": float(ci_lo),
        "ci90_high": float(ci_hi),
        "p_tost": float(p_tost),
        "equivalent": bool(abs(ci_lo) < delta and abs(ci_hi) < delta),
    }


def q2_secondary_tost(
    k_a: Sequence[float],
    n_a: Sequence[float],
    k_b: Sequence[float],
    n_b: Sequence[float],
    delta: float = 0.10,
    alpha: float = 0.05,
    min_pass_fraction: float = 0.90,
    estimable_mask: Sequence[bool] | None = None,
) -> dict[str, Any]:
    k_a = np.asarray(k_a, dtype=float)
    n_a = np.asarray(n_a, dtype=float)
    k_b = np.asarray(k_b, dtype=float)
    n_b = np.asarray(n_b, dtype=float)
    if estimable_mask is None:
        mask = np.ones(len(k_a), dtype=bool)
    else:
        mask = np.asarray(estimable_mask, dtype=bool)
    rows = []
    for i in range(len(k_a)):
        if not mask[i]:
            continue
        rows.append(tost_two_proportions(k_a[i], int(n_a[i]), k_b[i], int(n_b[i]), delta, alpha))
    pvals = [r["p_tost"] for r in rows]
    adj = holm_adjust(pvals) if pvals else np.array([])
    passed = int(np.sum(adj < alpha)) if len(adj) else 0
    frac = passed / len(rows) if rows else float("nan")
    return {
        "n_estimable": int(len(rows)),
        "passed": passed,
        "pass_fraction": float(frac),
        "min_pass_fraction": min_pass_fraction,
        "secondary_pass": bool(len(rows) > 0 and frac >= min_pass_fraction),
        "rows": [
            dict(row, p_holm=float(p)) for row, p in zip(rows, adj)
        ],
    }


# ---------------------------------------------------------------------------
# Mixing / variance decomposition: logistic-normal random intercept (Laplace)
# ---------------------------------------------------------------------------


def _laplace_loglik(theta: np.ndarray, y: np.ndarray, X: np.ndarray, groups: np.ndarray) -> float:
    p = X.shape[1]
    beta = theta[:p]
    sigma2 = math.exp(2.0 * float(theta[p]))
    eta0 = X @ beta
    total = 0.0
    for g in np.unique(groups):
        mask = groups == g
        yg = y[mask]
        eg = eta0[mask]
        u = 0.0
        for _ in range(50):
            eta = eg + u
            pr = special.expit(eta)
            grad = float(np.sum(yg - pr)) - u / sigma2
            hess = -float(np.sum(pr * (1.0 - pr))) - 1.0 / sigma2
            step = grad / hess
            u_new = u - step
            if abs(u_new - u) < 1e-9:
                u = u_new
                break
            u = float(np.clip(u_new, -50.0, 50.0))
        eta = eg + u
        pr = special.expit(eta)
        ll = float(np.sum(yg * eta - np.logaddexp(0.0, eta))) - u * u / (2.0 * sigma2)
        info = float(np.sum(pr * (1.0 - pr))) + 1.0 / sigma2
        ll += -0.5 * math.log(info) + 0.5 * math.log(2.0 * math.pi)
        total += ll
    return total


def fit_glmm_random_intercept(
    y: Sequence[float],
    X: Sequence[Sequence[float]],
    groups: Sequence[Any],
    maxiter: int = 200,
) -> dict[str, Any]:
    """Logistic-normal random-intercept GLMM by Laplace approximation.

    Used for the H3 multilevel variance decomposition (random intercept per
    operation). Small design matrices only; not used inside bootstraps.
    """
    y_arr = np.asarray(y, dtype=float)
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    groups_arr = np.asarray(groups)
    n_groups = len(np.unique(groups_arr))
    p = X_arr.shape[1]
    x0 = np.zeros(p + 1)
    x0[0] = special.logit(min(1 - 1e-4, max(1e-4, float(y_arr.mean()))))
    x0[-1] = math.log(0.3)
    res = optimize.minimize(
        lambda th: -_laplace_loglik(th, y_arr, X_arr, groups_arr),
        x0,
        method="BFGS",
        options={"maxiter": maxiter, "gtol": 1e-6},
    )
    theta = res.x
    sigma2 = float(math.exp(2.0 * theta[-1]))
    # numerical Hessian of the negative log-likelihood
    se = np.full(p + 1, float("nan"))
    try:
        hess = _numerical_hessian(
            lambda th: -_laplace_loglik(th, y_arr, X_arr, groups_arr), theta
        )
        cov = np.linalg.inv(hess)
        se = np.sqrt(np.maximum(0.0, np.diag(cov)))
    except np.linalg.LinAlgError:
        pass
    return {
        "beta": theta[:p],
        "se_beta": se[:p],
        "log_sigma": float(theta[-1]),
        "sigma2_random_intercept": sigma2,
        "icc_approx": float(sigma2 / (sigma2 + math.pi**2 / 3.0)),
        "negloglik": float(res.fun),
        "success": bool(res.success),
        "n_obs": int(len(y_arr)),
        "n_groups": int(n_groups),
    }


def _laplace_loglik_binomial(theta: np.ndarray, k: np.ndarray, n: np.ndarray, X: np.ndarray, groups: np.ndarray) -> float:
    """Grouped-binomial version of the random-intercept Laplace likelihood."""
    p = X.shape[1]
    beta = theta[:p]
    sigma2 = math.exp(2.0 * float(theta[p]))
    eta0 = X @ beta
    total = 0.0
    for g in np.unique(groups):
        mask = groups == g
        kg = k[mask]
        ng = n[mask]
        eg = eta0[mask]
        u = 0.0
        for _ in range(50):
            eta = eg + u
            pr = special.expit(eta)
            grad = float(np.sum(kg - ng * pr)) - u / sigma2
            hess = -float(np.sum(ng * pr * (1.0 - pr))) - 1.0 / sigma2
            step = grad / hess
            u_new = u - step
            if abs(u_new - u) < 1e-9:
                u = u_new
                break
            u = float(np.clip(u_new, -50.0, 50.0))
        eta = eg + u
        pr = special.expit(eta)
        ll = float(np.sum(kg * eta - ng * np.logaddexp(0.0, eta))) - u * u / (2.0 * sigma2)
        info = float(np.sum(ng * pr * (1.0 - pr))) + 1.0 / sigma2
        ll += -0.5 * math.log(info) + 0.5 * math.log(2.0 * math.pi)
        total += ll
    return total


def fit_glmm_binomial_random_intercept(
    k: Sequence[float], n: Sequence[float], X: Sequence[Sequence[float]], groups: Sequence[Any], maxiter: int = 200
) -> dict[str, Any]:
    """Logistic-normal random-intercept GLMM on grouped binomial counts."""
    k_arr = np.asarray(k, dtype=float)
    n_arr = np.asarray(n, dtype=float)
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    groups_arr = np.asarray(groups)
    p = X_arr.shape[1]
    x0 = np.zeros(p + 1)
    pbar = float(k_arr.sum() / max(1.0, n_arr.sum()))
    x0[0] = special.logit(min(1 - 1e-4, max(1e-4, pbar)))
    x0[-1] = math.log(0.3)
    res = optimize.minimize(
        lambda th: -_laplace_loglik_binomial(th, k_arr, n_arr, X_arr, groups_arr),
        x0,
        method="BFGS",
        options={"maxiter": maxiter, "gtol": 1e-6},
    )
    theta = res.x
    sigma2 = float(math.exp(2.0 * theta[-1]))
    se = np.full(p + 1, float("nan"))
    try:
        hess = _numerical_hessian(
            lambda th: -_laplace_loglik_binomial(th, k_arr, n_arr, X_arr, groups_arr), theta
        )
        cov = np.linalg.inv(hess)
        se = np.sqrt(np.maximum(0.0, np.diag(cov)))
    except np.linalg.LinAlgError:
        pass
    return {
        "beta": theta[:p],
        "se_beta": se[:p],
        "sigma2_random_intercept": sigma2,
        "icc_approx": float(sigma2 / (sigma2 + math.pi**2 / 3.0)),
        "negloglik": float(res.fun),
        "success": bool(res.success),
        "n_cells": int(len(k_arr)),
        "n_groups": int(len(np.unique(groups_arr))),
    }


def _numerical_hessian(f: Callable[[np.ndarray], float], x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    n = len(x)
    H = np.zeros((n, n), dtype=float)
    f0 = f(x)
    for i in range(n):
        for j in range(i, n):
            if i == j:
                xp = x.copy(); xp[i] += eps
                xm = x.copy(); xm[i] -= eps
                H[i, i] = (f(xp) - 2.0 * f0 + f(xm)) / (eps * eps)
            else:
                xpp = x.copy(); xpp[i] += eps; xpp[j] += eps
                xpm = x.copy(); xpm[i] += eps; xpm[j] -= eps
                xmp = x.copy(); xmp[i] -= eps; xmp[j] += eps
                xmm = x.copy(); xmm[i] -= eps; xmm[j] -= eps
                H[i, j] = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4.0 * eps * eps)
                H[j, i] = H[i, j]
    return H


# ---------------------------------------------------------------------------
# Prediction metrics and logistic regression (numpy only)
# ---------------------------------------------------------------------------


def log_loss(y: Sequence[float], p: Sequence[float], eps: float = 1e-12) -> float:
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return float(-np.mean(y_arr * np.log(p_arr) + (1.0 - y_arr) * np.log(1.0 - p_arr)))


def brier(y: Sequence[float], p: Sequence[float]) -> float:
    return float(np.mean((np.asarray(y, dtype=float) - np.asarray(p, dtype=float)) ** 2))


def roc_auc(y: Sequence[float], score: Sequence[float]) -> float:
    y_arr = np.asarray(y, dtype=float)
    s = np.asarray(score, dtype=float)
    pos = y_arr == 1.0
    neg = y_arr == 0.0
    if not pos.any() or not neg.any():
        return float("nan")
    ranks = stats.rankdata(s)
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def expected_calibration_error(y: Sequence[float], p: Sequence[float], n_bins: int = 10) -> float:
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_arr)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p_arr >= bins[i]) & (p_arr <= bins[i + 1])
        else:
            mask = (p_arr >= bins[i]) & (p_arr < bins[i + 1])
        if mask.any():
            ece += mask.mean() * abs(y_arr[mask].mean() - p_arr[mask].mean())
    return float(ece)


def weighted_ece(k: Sequence[float], n: Sequence[float], p: Sequence[float], n_bins: int = 10) -> float:
    """ECE for cell-level binomial counts: bins by p, weights = n."""
    k_arr = np.asarray(k, dtype=float)
    n_arr = np.asarray(n, dtype=float)
    p_arr = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = n_arr.sum()
    if total <= 0:
        return float("nan")
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p_arr >= bins[i]) & (p_arr <= bins[i + 1])
        else:
            mask = (p_arr >= bins[i]) & (p_arr < bins[i + 1])
        if mask.any():
            w = n_arr[mask].sum()
            ybar = k_arr[mask].sum() / w
            pbar = (n_arr[mask] * p_arr[mask]).sum() / w
            ece += (w / total) * abs(ybar - pbar)
    return float(ece)


def cell_logloss(k: Sequence[float], n: Sequence[float], p: Sequence[float], eps: float = 1e-12) -> np.ndarray:
    k_arr = np.asarray(k, dtype=float)
    n_arr = np.asarray(n, dtype=float)
    p_arr = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return -(k_arr * np.log(p_arr) + (n_arr - k_arr) * np.log(1.0 - p_arr)) / n_arr


def cell_brier(k: Sequence[float], n: Sequence[float], p: Sequence[float]) -> np.ndarray:
    k_arr = np.asarray(k, dtype=float)
    n_arr = np.asarray(n, dtype=float)
    p_arr = np.asarray(p, dtype=float)
    return (k_arr * (1.0 - p_arr) ** 2 + (n_arr - k_arr) * p_arr**2) / n_arr


def expanded_labels(k: Sequence[float], n: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Expand binomial cells to trial-level binary vectors plus integer cell index."""
    ys = []
    idx = []
    for i, (ki, ni) in enumerate(zip(k, n)):
        ki = int(round(float(ki)))
        ni = int(round(float(ni)))
        ys.append(np.concatenate([np.ones(ki), np.zeros(ni - ki)]))
        idx.append(np.full(ni, i, dtype=int))
    if not ys:
        return np.array([]), np.array([], dtype=int)
    return np.concatenate(ys), np.concatenate(idx)


@dataclass
class LogisticModel:
    coef: np.ndarray
    intercept: float

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        return X @ self.coef + self.intercept

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return special.expit(self.decision_function(X))


def fit_logistic_l2(
    X: Sequence[Sequence[float]] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    l2: float = 1.0,
    sample_weight: Sequence[float] | np.ndarray | None = None,
    fit_intercept: bool = True,
) -> LogisticModel:
    """L2-penalized logistic regression with optional fractional targets.

    ``y`` may be binary (0/1) or probabilities in [0,1]; the loss is weighted
    cross-entropy, which equals soft-label logistic loss. The intercept is not
    penalized. Implemented with scipy L-BFGS-B (no sklearn dependency).
    """
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_arr = np.asarray(y, dtype=float)
    if sample_weight is None:
        sw = np.ones(len(y_arr), dtype=float)
    else:
        sw = np.asarray(sample_weight, dtype=float)
    n, d = X_arr.shape
    if fit_intercept:
        Xd = np.column_stack([np.ones(n), X_arr])
    else:
        Xd = X_arr

    def loss_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = Xd @ w
        p = special.expit(z)
        loss = float(np.sum(sw * (np.logaddexp(0.0, z) - y_arr * z)))
        grad = Xd.T @ (sw * (p - y_arr))
        if fit_intercept:
            grad[1:] += l2 * w[1:]
            loss += 0.5 * l2 * float(np.dot(w[1:], w[1:]))
        else:
            grad += l2 * w
            loss += 0.5 * l2 * float(np.dot(w, w))
        return loss, grad

    w0 = np.zeros(Xd.shape[1], dtype=float)
    res = optimize.minimize(
        lambda w: loss_grad(w),
        w0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-12},
    )
    w = res.x
    if fit_intercept:
        return LogisticModel(coef=w[1:], intercept=float(w[0]))
    return LogisticModel(coef=w, intercept=0.0)


def calibration_slope_intercept(y: Sequence[float], p: Sequence[float]) -> dict[str, float]:
    """Logistic recalibration of predictions: y ~ a + b * logit(p)."""
    p_arr = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    logit = np.log(p_arr / (1.0 - p_arr))
    model = fit_logistic_l2(logit[:, None], y, l2=0.0)
    return {"intercept": float(model.intercept), "slope": float(model.coef[0])}


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def grouped_folds(groups: Sequence[Any], n_folds: int = 5, seed: int = 1729) -> np.ndarray:
    """Assign whole groups to folds, deterministic given seed."""
    groups_arr = np.asarray(groups)
    uniq = np.array(sorted(set(groups_arr.tolist()), key=str), dtype=object)
    rng = _rng(seed)
    perm = rng.permutation(len(uniq))
    fold_of = {uniq[i]: int(rank % n_folds) for rank, i in enumerate(perm)}
    return np.array([fold_of[g] for g in groups_arr], dtype=int)


# ---------------------------------------------------------------------------
# Feature builders (numpy only)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def hashed_bow_features(texts: Sequence[str], n_features: int = 512) -> np.ndarray:
    """Lexical null features: hashed token counts, L2-normalized."""
    X = np.zeros((len(texts), n_features), dtype=float)
    for i, text in enumerate(texts):
        for tok in tokenize(text):
            h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
            X[i, h % n_features] += 1.0
        norm = np.linalg.norm(X[i])
        if norm > 0:
            X[i] /= norm
    return X


def length_format_features(texts: Sequence[str]) -> np.ndarray:
    """Length/format null features (no lexical identity)."""
    rows = []
    for text in texts:
        tokens = tokenize(text)
        n_tok = len(tokens)
        alpha = [c for c in text if c.isalpha()]
        rows.append(
            [
                float(len(text)),
                float(n_tok),
                float(len(tokens) / max(1, len(text.split(".")))),
                float(text.count("\n")),
                float(text.count("?")),
                float(text.count("!")),
                float(len(alpha) / max(1, len(text))),
                float(sum(c.isupper() for c in alpha) / max(1, len(alpha))),
                float(max((len(t) for t in tokens), default=0)),
                float(sum(c.isdigit() for c in text) / max(1, len(text))),
            ]
        )
    return np.asarray(rows, dtype=float)
