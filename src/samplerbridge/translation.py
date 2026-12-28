"""Exhaustive operation-order search, verified translation and limitation checks."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from samplerbridge.cases import ALL_ORDERS
from samplerbridge.config import (
    TRANSFORMERS_ORDER,
    SamplerConfig,
    llama_server_settings,
    unsupported_policy_reasons,
)
from samplerbridge.metrics import max_abs_error, support_diff, tv_distance
from samplerbridge.native import llama_probs, transformers_probs

ORDER_CODE_BY_NAME = {"temperature": "T", "top_k": "K", "top_p": "P", "min_p": "M"}


def order_label(order: Iterable[str]) -> str:
    return "".join(ORDER_CODE_BY_NAME[name] for name in order)


# Stable exhaustive ordering: canonical Transformers order first, then others by
# inversion distance from it, then lexicographically. This is only a tie-break;
# every one of the 24 permutations is always evaluated natively.
def _inversions(order: tuple[str, ...]) -> int:
    canonical = {name: i for i, name in enumerate(TRANSFORMERS_ORDER)}
    seq = [canonical[name] for name in order]
    return sum(1 for i in range(len(seq)) for j in range(i + 1, len(seq)) if seq[i] > seq[j])


PREFERENCE_ORDER: tuple[tuple[str, ...], ...] = tuple(
    sorted(ALL_ORDERS, key=lambda o: (0 if o == TRANSFORMERS_ORDER else 1, _inversions(o), o))
)
ORDER_LABELS: list[str] = [order_label(o) for o in ALL_ORDERS]
PREFERENCE_LABELS: list[str] = [order_label(o) for o in PREFERENCE_ORDER]


def exhaustive_order_search(
    cfg: SamplerConfig,
    probes: Iterable[np.ndarray],
    *,
    tolerance: float = 1e-5,
    transformers_order: Iterable[str] = TRANSFORMERS_ORDER,
) -> dict:
    """Evaluate all 24 core-sampler orders natively against Transformers canonical.

    Returns the selected order, per-order max TV across probes, and counts.
    Among orders within ``tolerance`` on all probes, the one closest to the
    Transformers canonical order is selected; otherwise the lowest max-TV order
    is selected (and still reported as failing tolerance).
    """
    probe_list = [np.asarray(p, dtype=np.float32) for p in probes]
    if not probe_list:
        raise ValueError("exhaustive_order_search requires at least one probe")
    targets = [
        transformers_probs(p, cfg, transformers_order)
        for p in probe_list
    ]

    scores: dict[tuple[str, ...], float] = {}
    for order in ALL_ORDERS:
        worst = 0.0
        for p, target in zip(probe_list, targets, strict=True):
            probs, _ = llama_probs(p, cfg, order)
            worst = max(worst, tv_distance(target, probs))
        scores[order] = worst

    passing = {o for o, tv in scores.items() if tv <= tolerance}
    selected: tuple[str, ...] | None = None
    for order in PREFERENCE_ORDER:
        if order in passing:
            selected = order
            break
    if selected is None:
        selected = min(ALL_ORDERS, key=lambda o: (scores[o], PREFERENCE_ORDER.index(o)))
    order_max_tvs = [float(scores[o]) for o in ALL_ORDERS]
    return {
        "selected_order": selected,
        "selected_order_label": order_label(selected),
        "orders_evaluated": len(ALL_ORDERS),
        "order_labels": ORDER_LABELS,
        "order_max_tvs": order_max_tvs,
        "passing_order_count": len(passing),
        "calibration_max_tv": float(scores[selected]),
        "within_tolerance": bool(scores[selected] <= tolerance),
    }


def translate_config(
    cfg: SamplerConfig,
    calibration_probes: Iterable[np.ndarray],
    holdout_logits: Iterable[np.ndarray],
    *,
    tolerance: float = 1e-5,
    transformers_order: Iterable[str] = TRANSFORMERS_ORDER,
) -> dict:
    """Generate llama.cpp settings via 24-order search and verify on held-out logits."""
    search = exhaustive_order_search(
        cfg,
        calibration_probes,
        tolerance=tolerance,
        transformers_order=transformers_order,
    )
    selected = search["selected_order"]
    settings = llama_server_settings(cfg, selected)

    holdout_tvs: list[float] = []
    holdout_errors: list[float] = []
    for logits in holdout_logits:
        target = transformers_probs(logits, cfg, transformers_order)
        probs, _ = llama_probs(logits, cfg, selected)
        holdout_tvs.append(float(tv_distance(target, probs)))
        holdout_errors.append(float(max_abs_error(target, probs)))

    max_tv = max(holdout_tvs) if holdout_tvs else float("inf")
    verified = bool(holdout_tvs) and max_tv <= tolerance
    return {
        "config": cfg.to_dict(),
        "selected_order": list(selected),
        "selected_order_label": search["selected_order_label"],
        "settings": settings,
        "orders_evaluated": search["orders_evaluated"],
        "order_labels": search["order_labels"],
        "order_max_tvs": search["order_max_tvs"],
        "passing_order_count": search["passing_order_count"],
        "calibration_max_tv": float(search["calibration_max_tv"]),
        "holdout_cases": len(holdout_tvs),
        "holdout_tvs": holdout_tvs,
        "holdout_max_abs_error": (
            float(max(holdout_errors)) if holdout_errors else float("inf")
        ),
        "max_tv": float(max_tv),
        "verified": verified,
    }


def _tie_at_top_k_boundary(logits: np.ndarray, cfg: SamplerConfig) -> bool:
    if cfg.top_k <= 0 or cfg.top_k >= logits.size:
        return False
    vals = np.asarray(logits, dtype=np.float32)
    sorted_vals = np.sort(vals)[::-1]
    threshold = sorted_vals[cfg.top_k - 1]
    return int(np.sum(vals == threshold)) > 1


def classify_case(case: dict, *, tolerance: float = 1e-5) -> dict:
    """Detect non-equivalent tie or unsupported-policy cases (never claim exact falsely)."""
    spec = dict(case.get("spec", {}))
    reasons = unsupported_policy_reasons(spec)
    base = {
        "id": case.get("id"),
        "kind": case.get("kind"),
        "description": case.get("description", ""),
    }
    if reasons:
        return {
            **base,
            "equivalent": False,
            "claimed_exact": False,
            "detected_non_equivalent": True,
            "reason": reasons[0],
            "reasons": reasons,
            "evidence": {"detection": "policy_capability_check"},
        }

    try:
        cfg = SamplerConfig.from_dict(spec)
    except ValueError as exc:
        return {
            **base,
            "equivalent": False,
            "claimed_exact": False,
            "detected_non_equivalent": True,
            "reason": f"unsupported_or_invalid_config:{exc}",
            "reasons": [f"unsupported_or_invalid_config:{exc}"],
            "evidence": {"detection": "config_validation"},
        }

    logits = np.ascontiguousarray(np.asarray(case["logits"], dtype=np.float32))
    search = exhaustive_order_search(cfg, [logits], tolerance=tolerance)
    selected = search["selected_order"]
    target = transformers_probs(logits, cfg, TRANSFORMERS_ORDER)
    probs, _ = llama_probs(logits, cfg, selected)
    tv = tv_distance(target, probs)
    tie_boundary = _tie_at_top_k_boundary(logits, cfg)
    equivalent = tv <= tolerance
    reason = "equivalent_within_tolerance" if equivalent else (
        "top_k_tie_breaking_mismatch" if tie_boundary else "no_equivalent_sampler_order"
    )
    return {
        **base,
        "equivalent": bool(equivalent),
        "claimed_exact": bool(equivalent),
        "detected_non_equivalent": not bool(equivalent),
        "reason": reason,
        "reasons": [] if equivalent else [reason],
        "evidence": {
            "detection": "native_24_order_validation",
            "tv_distance": float(tv),
            "transformers_support_size": int(np.count_nonzero(target > 0)),
            "llama_support_size": int(np.count_nonzero(probs > 0)),
            "support_diff": support_diff(target, probs),
            "tie_at_top_k_boundary": bool(tie_boundary),
            "best_order_label": search["selected_order_label"],
            "orders_evaluated": search["orders_evaluated"],
        },
    }


__all__ = [
    "ORDER_LABELS",
    "PREFERENCE_LABELS",
    "classify_case",
    "exhaustive_order_search",
    "order_label",
    "translate_config",
]
