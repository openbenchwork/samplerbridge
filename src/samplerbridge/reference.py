"""Independent float64 NumPy reference implementations of sampler semantics.

This module intentionally does not import torch, transformers or call the
compiled llama.cpp harness. It implements the documented/observed mathematical
transformations for each runtime so native results can be checked against an
independent numerical oracle on unambiguous (tie-free, boundary-free) controls.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from samplerbridge.config import SamplerConfig, validate_order


def _softmax_64(x: np.ndarray) -> np.ndarray:
    finite = np.isfinite(x)
    if not np.any(finite):
        raise ValueError("no finite logits remain")
    max_l = float(np.max(x[finite]))
    ex = np.zeros_like(x, dtype=np.float64)
    ex[finite] = np.exp(x[finite] - max_l)
    total = float(ex.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("invalid softmax normalization")
    return ex / total


def reference_probs(
    logits: Iterable[float] | np.ndarray,
    cfg: SamplerConfig,
    order: Iterable[str],
    runtime: str,
    *,
    with_margin: bool = False,
) -> np.ndarray | tuple[np.ndarray, float]:
    """Compute sampler probabilities in float64 following ``order``.

    ``runtime`` selects the exact runtime convention (currently only the
    top-k tie policy and temperature<=0 greedy policy differ; controls are
    tie-free with positive temperature). ``with_margin`` returns the minimum
    decision margin observed; controls require a large margin so rounding
    cannot change any mask.
    """
    if runtime not in {"transformers", "llama"}:
        raise ValueError("runtime must be 'transformers' or 'llama'")
    names = validate_order(order)
    x = np.asarray(logits, dtype=np.float32).astype(np.float64)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("logits must be a finite non-empty 1-D array")
    n = x.size
    margin = float("inf")

    for name in names:
        active_idx = np.flatnonzero(np.isfinite(x))
        if active_idx.size == 0:
            raise ValueError("no active tokens")
        active_x = x[active_idx]
        if name == "temperature":
            t = float(cfg.temperature)
            if runtime == "llama" and t <= 0.0:
                keep = int(np.argmax(active_x))
                x = np.full(n, -np.inf, dtype=np.float64)
                x[active_idx[keep]] = 0.0
            else:
                if t <= 0.0:
                    raise ValueError("transformers reference requires temperature > 0")
                x = x / t
        elif name == "top_k":
            k = int(cfg.top_k)
            if k <= 0 or k >= active_idx.size:
                continue
            order_desc = np.argsort(-active_x, kind="stable")
            sorted_vals = active_x[order_desc]
            threshold = sorted_vals[k - 1]
            gap = float(threshold - sorted_vals[k])
            margin = min(margin, gap)
            if runtime == "transformers":
                # Transformers TopKLogitsWarper keeps every score >= kth value.
                keep_mask = active_x >= threshold
                drop_idx = active_idx[~keep_mask]
            else:
                # llama.cpp top-k truncates to exactly k candidates.
                keep_idx = active_idx[order_desc[:k]]
                keep_set = set(int(i) for i in keep_idx)
                drop_idx = np.array(
                    [int(i) for i in active_idx if int(i) not in keep_set], dtype=np.int64
                )
            if drop_idx.size:
                x[drop_idx] = -np.inf
        elif name == "top_p":
            p = float(cfg.top_p)
            if p >= 1.0:
                continue
            probs = _softmax_64(active_x)
            order_desc = np.argsort(-probs, kind="stable")
            probs_desc = probs[order_desc]
            cum = np.cumsum(probs_desc)
            if 0.0 < p < 1.0:
                # Decision boundary is cumulative probability crossing p.
                margin = min(margin, float(np.min(np.abs(cum - p))))
            # Both implementations keep the prefix through the token that makes
            # cumulative probability >= p, respecting min_keep.
            crossing = int(np.searchsorted(cum, p, side="left"))
            keep_count = min(active_idx.size, max(int(cfg.min_keep), crossing + 1))
            keep_local = order_desc[:keep_count]
            keep_idx = active_idx[keep_local]
            keep_set = set(int(i) for i in keep_idx)
            drop_idx = np.array(
                [int(i) for i in active_idx if int(i) not in keep_set], dtype=np.int64
            )
            if drop_idx.size:
                x[drop_idx] = -np.inf
        elif name == "min_p":
            p = float(cfg.min_p)
            if p <= 0.0:
                continue
            max_logit = float(np.max(active_x))
            threshold_logit = max_logit + float(np.log(p))
            if 0.0 < p <= 1.0:
                margin = min(margin, float(np.min(np.abs(active_x - threshold_logit))))
            order_desc = np.argsort(-active_x, kind="stable")
            rank = {int(active_idx[order_desc[r]]): r for r in range(active_idx.size)}
            keep_idx = []
            for idx in active_idx:
                i = int(idx)
                if x[i] >= threshold_logit or rank[i] < int(cfg.min_keep):
                    keep_idx.append(i)
            keep_set = set(keep_idx)
            drop_idx = np.array(
                [int(i) for i in active_idx if int(i) not in keep_set], dtype=np.int64
            )
            if drop_idx.size:
                x[drop_idx] = -np.inf
        else:  # pragma: no cover
            raise ValueError(f"unknown component {name!r}")

    probs = _softmax_64(x)
    if with_margin:
        return probs, margin
    return probs


def control_margin(
    logits: Iterable[float] | np.ndarray, cfg: SamplerConfig, order: Iterable[str], runtime: str
) -> float:
    """Minimum mask-decision margin for a control distribution."""
    _, margin = reference_probs(logits, cfg, order, runtime, with_margin=True)
    return margin


__all__ = ["reference_probs", "control_margin"]
