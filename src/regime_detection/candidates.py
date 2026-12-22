"""Candidate internal correlates: DiM direction, probe/subspace, cone.

All extraction and layer selection use training operation groups only. The
frozen priority order is dim_direction -> probe_subspace -> cone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy import special

from .linalg import dim_direction, l2_normalize, orthonormal_basis
from .stats import LogisticModel, fit_logistic_l2, grouped_folds, roc_auc


@dataclass
class Candidate:
    name: str
    basis: np.ndarray  # rows are orthonormal; shape [k, hidden]
    layer: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def direction(self) -> np.ndarray:
        if self.basis.shape[0] == 0:
            return np.zeros(0)
        return self.basis[0]

    @property
    def dim(self) -> int:
        return int(self.basis.shape[0])

    def score(self, activations: np.ndarray, layer: int | None = None) -> np.ndarray:
        """Projection score onto the first direction (or sum of projections)."""
        H = np.asarray(activations, dtype=float)
        if H.ndim == 3:
            H = H[:, self.layer if layer is None else layer, :]
        if self.basis.shape[0] == 0:
            return np.zeros(H.shape[0])
        return H @ self.basis[0]


def weighted_cross_entropy(y: np.ndarray, p: np.ndarray, eps: float = 1e-12) -> float:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def select_layer_dim(
    activations: np.ndarray,
    weights: np.ndarray,
    groups: Sequence[Any],
    cfg: dict[str, Any],
    train_mask: np.ndarray | None = None,
) -> tuple[int, dict[str, Any]]:
    """Nested grouped-CV layer selection for the DiM direction (training only)."""
    H, w = _restrict(activations, weights, groups, train_mask)
    if len(H) < 4:
        raise ValueError("not enough training prompts for layer selection")
    n_folds = int(cfg["grid"]["n_folds"])
    folds = grouped_folds(groups_of(groups, train_mask), n_folds=n_folds, seed=int(cfg["grid"]["split_seed"]) + 17)
    layer_losses = []
    for layer in range(H.shape[1]):
        oof = np.full(len(H), np.nan)
        for f in range(n_folds):
            tr = folds != f
            va = folds == f
            if not tr.any() or not va.any():
                continue
            d = dim_direction(H[tr, layer, :], w[tr])
            if np.linalg.norm(d) == 0:
                oof[va] = float(np.mean(w[tr]))
                continue
            score_tr = H[tr, layer, :] @ d
            score_va = H[va, layer, :] @ d
            model = fit_logistic_l2(score_tr[:, None], w[tr], l2=0.0)
            oof[va] = model.predict_proba(score_va[:, None])
        valid = ~np.isnan(oof)
        loss = weighted_cross_entropy(w[valid], oof[valid]) if valid.any() else float("inf")
        layer_losses.append(loss)
    best = int(np.argmin(layer_losses))
    return best, {"layer_losses": layer_losses, "selection": "nested_grouped_cv_soft_logloss"}


def fit_dim_candidate(
    activations: np.ndarray,
    weights: np.ndarray,
    groups: Sequence[Any],
    cfg: dict[str, Any],
    train_mask: np.ndarray | None = None,
    layer: int | None = None,
) -> Candidate:
    H, w, g = _restrict_with_groups(activations, weights, groups, train_mask)
    if layer is None:
        layer, meta = select_layer_dim(activations, weights, groups, cfg, train_mask)
    else:
        meta = {"selection": "predeclared_layer"}
    d = dim_direction(H[:, layer, :], w)
    basis = d[None, :] if np.linalg.norm(d) > 0 else np.zeros((0, H.shape[2]))
    meta.update({"n_train": int(len(H)), "weighting": "prompt_pR_soft"})
    return Candidate(name="dim_direction", basis=basis, layer=int(layer), metadata=meta)


def fit_probe_layer(H_layer: np.ndarray, weights: np.ndarray, l2: float = 1.0, sample_weight: np.ndarray | None = None) -> LogisticModel:
    return fit_logistic_l2(H_layer, weights, l2=l2, sample_weight=sample_weight)


def select_layer_probe(
    activations: np.ndarray,
    weights: np.ndarray,
    counts_n: np.ndarray,
    groups: Sequence[Any],
    cfg: dict[str, Any],
    train_mask: np.ndarray | None = None,
) -> tuple[int, dict[str, Any]]:
    """Nested grouped-CV layer selection for the L2 logistic probe (training only)."""
    H, w, n = _restrict_full(activations, weights, counts_n, groups, train_mask)
    g = groups_of(groups, train_mask)
    if len(H) < 4:
        raise ValueError("not enough training prompts for probe layer selection")
    fr = int(cfg["grid"]["n_folds"])
    folds = grouped_folds(g, n_folds=fr, seed=int(cfg["grid"]["split_seed"]) + 29)
    l2 = float(cfg["q1"]["candidates"]["probe_subspace"]["l2"])
    losses = []
    for layer in range(H.shape[1]):
        oof = np.full(len(H), np.nan)
        for f in range(fr):
            tr = folds != f
            va = folds == f
            if not tr.any() or not va.any():
                continue
            model = fit_probe_layer(H[tr, layer, :], w[tr], l2=l2, sample_weight=n[tr])
            oof[va] = model.predict_proba(H[va, layer, :])
        valid = ~np.isnan(oof)
        losses.append(weighted_cross_entropy(w[valid], oof[valid]) if valid.any() else float("inf"))
    best = int(np.argmin(losses))
    return best, {"layer_losses": losses, "selection": "nested_grouped_cv_soft_logloss"}


def fit_probe_candidate(
    activations: np.ndarray,
    weights: np.ndarray,
    counts_n: np.ndarray,
    groups: Sequence[Any],
    cfg: dict[str, Any],
    train_mask: np.ndarray | None = None,
    layer: int | None = None,
    subspace_k: int = 3,
) -> Candidate:
    H, w, n, g = _restrict_full_with_groups(activations, weights, counts_n, groups, train_mask)
    if layer is None:
        layer, meta = select_layer_probe(activations, weights, counts_n, groups, cfg, train_mask)
    else:
        meta = {"selection": "predeclared_layer"}
    l2 = float(cfg["q1"]["candidates"]["probe_subspace"]["l2"])
    model = fit_probe_layer(H[:, layer, :], w, l2=l2, sample_weight=n)
    coef = np.asarray(model.coef, dtype=float)
    basis = l2_normalize(coef)[None, :] if np.linalg.norm(coef) > 0 else np.zeros((0, H.shape[2]))
    meta.update({"n_train": int(len(H)), "l2": l2, "intercept": float(model.intercept)})
    lda = _lda_subspace(H[:, layer, :], w, k=subspace_k)
    if lda.shape[0] > 0:
        meta["lda_subspace"] = lda
    return Candidate(name="probe_subspace", basis=basis, layer=int(layer), metadata=meta)


def _lda_subspace(H: np.ndarray, weights: np.ndarray, k: int = 3, ridge: float = 1e-2) -> np.ndarray:
    """Low-rank LDA directions between weighted R=1 and R=0 classes.

    Works in the PCA-reduced space spanned by the prompt activations (rank <= n)
    to keep the covariance invertible at 3B scale.
    """
    H = np.asarray(H, dtype=float)
    w = np.asarray(weights, dtype=float)
    if len(H) < 3:
        return np.zeros((0, H.shape[1]))
    mean = H.mean(axis=0)
    Hc = H - mean
    # SVD of prompt activations (n x d); keep up to n-1 components.
    U, S, Vt = np.linalg.svd(Hc, full_matrices=False)
    rank = min(len(S), max(1, len(H) - 1))
    V = Vt[:rank].T  # d x rank
    Z = Hc @ V
    sw1 = float(np.sum(w))
    sw0 = float(np.sum(1.0 - w))
    if sw1 < 1e-12 or sw0 < 1e-12:
        return np.zeros((0, H.shape[1]))
    mu1 = (w[:, None] * Z).sum(0) / sw1
    mu0 = ((1.0 - w)[:, None] * Z).sum(0) / sw0
    Zc1 = Z - mu1
    Zc0 = Z - mu0
    Sw = (
        (w[:, None] * Zc1).T @ Zc1 + ((1.0 - w)[:, None] * Zc0).T @ Zc0
    ) / len(H)
    Sw = Sw + ridge * np.eye(rank) * max(1e-8, float(np.trace(Sw)) / max(1, rank))
    delta = mu1 - mu0
    try:
        dirs = np.linalg.solve(Sw, np.tile(delta[:, None], (1, k)))
    except np.linalg.LinAlgError:
        return np.zeros((0, H.shape[1]))
    # Orthogonalize in reduced space by Gram-Schmidt, then map back.
    basis_red = []
    for j in range(k):
        v = dirs[:, j].copy()
        for b in basis_red:
            v -= np.dot(v, b) * b
        nrm = np.linalg.norm(v)
        if nrm > 1e-10:
            basis_red.append(v / nrm)
    if not basis_red:
        return np.zeros((0, H.shape[1]))
    basis_hidden = np.vstack([V @ b for b in basis_red])
    return orthonormal_basis(basis_hidden)


def fit_cone_candidate(
    activations: np.ndarray,
    weights: np.ndarray,
    groups: Sequence[Any],
    domains: Sequence[str],
    cfg: dict[str, Any],
    train_mask: np.ndarray | None = None,
    layer: int | None = None,
) -> Candidate:
    """Cone candidate: orthonormalized span of per-domain DiM directions."""
    H, w, g = _restrict_with_groups(activations, weights, groups, train_mask)
    dom = _restrict_array(np.asarray(domains, dtype=object), train_mask)
    if layer is None:
        layer, meta = select_layer_dim(activations, weights, groups, cfg, train_mask)
    else:
        meta = {"selection": "predeclared_layer"}
    dirs = []
    per_domain = {}
    for dname in sorted(set(dom.tolist())):
        mask = dom == dname
        if mask.sum() < 2:
            continue
        vec = dim_direction(H[mask, layer, :], w[mask])
        if np.linalg.norm(vec) > 0:
            dirs.append(vec)
            per_domain[str(dname)] = veclist(vec)
    basis = orthonormal_basis(np.vstack(dirs)) if dirs else np.zeros((0, H.shape[2]))
    meta.update({"n_train": int(len(H)), "per_domain_directions": per_domain})
    return Candidate(name="cone", basis=basis, layer=int(layer), metadata=meta)


def veclist(v: np.ndarray) -> list[float]:
    return [float(x) for x in np.asarray(v).tolist()]


# ---------------------------------------------------------------------------
# mask helpers
# ---------------------------------------------------------------------------


def _restrict(H, w, groups, train_mask):
    if train_mask is None:
        return H, w
    return H[train_mask], w[train_mask]


def _restrict_array(arr, train_mask):
    return arr if train_mask is None else arr[train_mask]


def _restrict_with_groups(H, w, groups, train_mask):
    g = groups_of(groups, train_mask)
    H, w = _restrict(H, w, groups, train_mask)
    return H, w, g


def _restrict_full(H, w, n, groups, train_mask):
    if train_mask is None:
        return H, w, n
    return H[train_mask], w[train_mask], n[train_mask]


def _restrict_full_with_groups(H, w, n, groups, train_mask):
    H, w, n = _restrict_full(H, w, n, groups, train_mask)
    return H, w, n, groups_of(groups, train_mask)


def groups_of(groups: Sequence[Any], train_mask: np.ndarray | None) -> np.ndarray:
    g = np.asarray(groups)
    return g if train_mask is None else g[train_mask]


# ---------------------------------------------------------------------------
# Candidate priority with budget
# ---------------------------------------------------------------------------


def build_candidate_bank(
    activations: np.ndarray,
    weights: np.ndarray,
    counts_n: np.ndarray,
    groups: Sequence[Any],
    domains: Sequence[str],
    cfg: dict[str, Any],
    train_mask: np.ndarray | None = None,
    which: Sequence[str] | None = None,
) -> dict[str, Candidate]:
    """Build candidates in pre-declared priority order (optionally a subset)."""
    priority = list(cfg["q1"]["candidate_priority"]) if which is None else list(which)
    bank: dict[str, Candidate] = {}
    for name in priority:
        if name == "dim_direction":
            bank[name] = fit_dim_candidate(activations, weights, groups, cfg, train_mask)
        elif name == "probe_subspace":
            bank[name] = fit_probe_candidate(activations, weights, counts_n, groups, cfg, train_mask)
        elif name == "cone":
            bank[name] = fit_cone_candidate(activations, weights, groups, domains, cfg, train_mask)
        else:
            raise ValueError(f"unknown candidate {name!r}")
    return bank
