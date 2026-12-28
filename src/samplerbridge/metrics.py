"""Distribution comparison metrics."""

from __future__ import annotations

import numpy as np


def validate_distribution(probs: np.ndarray, name: str = "distribution", tol: float = 1e-4) -> None:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    if np.any(arr < -1e-12):
        raise ValueError(f"{name} contains negative probabilities")
    total = float(arr.sum())
    if abs(total - 1.0) > tol:
        raise ValueError(f"{name} does not sum to 1 (sum={total})")


def tv_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Total variation distance 0.5 * sum |p - q| for two distributions."""
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if p_arr.shape != q_arr.shape:
        raise ValueError("distributions must have the same shape")
    validate_distribution(p_arr, "p")
    validate_distribution(q_arr, "q")
    return float(0.5 * np.abs(p_arr - q_arr).sum())


def max_abs_error(p: np.ndarray, q: np.ndarray) -> float:
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if p_arr.shape != q_arr.shape:
        raise ValueError("distributions must have the same shape")
    return float(np.max(np.abs(p_arr - q_arr)))


def support_set(probs: np.ndarray, eps: float = 0.0) -> set[int]:
    arr = np.asarray(probs, dtype=np.float64)
    return {int(i) for i in np.flatnonzero(arr > eps)}


def support_diff(p: np.ndarray, q: np.ndarray, eps: float = 0.0) -> dict:
    sp = support_set(p, eps)
    sq = support_set(q, eps)
    return {
        "transformers_only": sorted(sp - sq),
        "llama_only": sorted(sq - sp),
        "symmetric_difference": len(sp ^ sq),
    }
