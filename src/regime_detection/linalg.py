"""Small linear-algebra helpers for candidate directions/subspaces."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < eps:
        return v
    return v / n


def orthonormal_basis(vectors: Sequence[Sequence[float]] | np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Return orthonormal rows spanning the input rows (Gram-Schmidt)."""
    arr = np.asarray(vectors, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    basis: list[np.ndarray] = []
    for row in arr:
        v = np.array(row, dtype=float, copy=True)
        for b in basis:
            v -= np.dot(v, b) * b
        n = float(np.linalg.norm(v))
        if n > tol:
            basis.append(v / n)
    if not basis:
        return np.zeros((0, arr.shape[1]), dtype=float)
    return np.vstack(basis)


def orthonormalize_rows(basis: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    return orthonormal_basis(basis, tol=tol)


def ablate_residual(h: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Remove projection of h onto the row-space of ``basis`` (last dim = hidden)."""
    if basis.shape[0] == 0:
        return h
    return h - (h @ basis.T) @ basis


def principal_angles(A: np.ndarray, B: np.ndarray) -> dict[str, float | np.ndarray]:
    """Principal angles between row-spaces of A and B (orthonormalized)."""
    A = orthonormal_basis(A)
    B = orthonormal_basis(B)
    if A.shape[0] == 0 or B.shape[0] == 0:
        return {"angles_deg": np.array([]), "min_angle_deg": float("nan"), "max_angle_deg": float("nan"), "overlap": float("nan")}
    M = A @ B.T
    s = np.linalg.svd(M, compute_uv=False)
    s = np.clip(s, -1.0, 1.0)
    angles = np.degrees(np.arccos(s))
    angles = np.sort(angles)
    overlap = float(np.mean(s**2))
    return {
        "angles_deg": angles,
        "min_angle_deg": float(angles[0]),
        "max_angle_deg": float(angles[-1]),
        "overlap": overlap,
    }


def nonnested_eligible(
    A: np.ndarray,
    B: np.ndarray,
    min_angle_deg: float = 30.0,
    max_overlap: float = 0.5,
) -> dict[str, object]:
    """C2 distinctness criterion: angle > 30 deg OR overlap < 0.5.

    For two directions the principal angle is the angle between them. For
    nested direction/subspace pairs the angle is 0 and overlap is 1, so the
    pair is not eligible for a multiple-realizability interpretation.
    """
    pa = principal_angles(A, B)
    eligible = bool(
        (not math.isnan(pa["min_angle_deg"]) and pa["min_angle_deg"] > min_angle_deg)
        or (not math.isnan(pa["overlap"]) and pa["overlap"] < max_overlap)
    )
    return {
        "eligible": eligible,
        "angles_deg": pa["angles_deg"].tolist() if hasattr(pa["angles_deg"], "tolist") else pa["angles_deg"],
        "min_angle_deg": pa["min_angle_deg"],
        "max_angle_deg": pa["max_angle_deg"],
        "overlap": pa["overlap"],
        "criteria": {"min_angle_deg": min_angle_deg, "max_overlap": max_overlap},
    }


def dim_direction(H: np.ndarray, weights: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Weighted difference-in-means direction: mean_w(H) - mean_{1-w}(H).

    ``H`` has shape [n_prompts, hidden]; ``weights`` is prompt-level p_R in
    [0,1]. Returns a unit vector (or zeros if degenerate).
    """
    H = np.asarray(H, dtype=float)
    w = np.asarray(weights, dtype=float)
    if H.shape[0] != w.shape[0]:
        raise ValueError("activations and weights must align")
    sw = float(np.sum(w))
    s1 = float(np.sum(1.0 - w))
    if sw < eps or s1 < eps:
        return np.zeros(H.shape[1], dtype=float)
    mean_1 = (w[:, None] * H).sum(axis=0) / sw
    mean_0 = ((1.0 - w)[:, None] * H).sum(axis=0) / s1
    return l2_normalize(mean_1 - mean_0)


def random_unit_vector(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim)
    return l2_normalize(v)


def orthogonalize(v: np.ndarray, basis: np.ndarray) -> np.ndarray:
    if basis.shape[0] == 0:
        return l2_normalize(v)
    v = np.asarray(v, dtype=float)
    return l2_normalize(v - (v @ basis.T) @ basis)
