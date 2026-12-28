#!/usr/bin/env python3
"""S2: reproduce three distinct sampler disagreement mechanisms with witnesses.

Each witness is executed through both real implementations: Transformers logits
processors in canonical order (temperature, top-k, top-p, min-p) and the
compiled llama.cpp sampler chain in its default order (top-k, top-p, min-p,
temperature). Only witnesses with total variation distance >= 0.05 are kept.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from common import runtime_versions, write_report  # noqa: E402
from samplerbridge.cases import make_logits, make_tie_logits, stable_seed  # noqa: E402
from samplerbridge.config import (  # noqa: E402
    LLAMA_DEFAULT_ORDER,
    TRANSFORMERS_ORDER,
    SamplerConfig,
)
from samplerbridge.metrics import support_diff, tv_distance  # noqa: E402
from samplerbridge.native import llama_probs, transformers_probs  # noqa: E402

TARGET_WITNESSES = 25
TV_THRESHOLD = 0.05
MAX_CANDIDATES = 600


def _witness(
    mech: str,
    candidate_index: int,
    vocab_size: int,
    logit_kind: str,
    seed: int,
    cfg: SamplerConfig,
    tv: float,
    tf_probs: np.ndarray,
    llama_p: np.ndarray,
    extra: dict | None = None,
) -> dict:
    record = {
        "id": f"{mech}-{candidate_index:04d}",
        "candidate_index": candidate_index,
        "vocab_size": int(vocab_size),
        "logit_kind": logit_kind,
        "seed": int(seed),
        "config": cfg.to_dict(),
        "transformers_order": list(TRANSFORMERS_ORDER),
        "llama_order": list(LLAMA_DEFAULT_ORDER),
        "tv_distance": float(tv),
        "transformers_support_size": int(np.count_nonzero(tf_probs > 0)),
        "llama_support_size": int(np.count_nonzero(llama_p > 0)),
        "support_diff": support_diff(tf_probs, llama_p),
    }
    if extra:
        record.update(extra)
    return record


def _eval_pair(logits: np.ndarray, cfg: SamplerConfig) -> tuple[float, np.ndarray, np.ndarray]:
    tf_probs = transformers_probs(logits, cfg, TRANSFORMERS_ORDER)
    llama_p, _ = llama_probs(logits, cfg, LLAMA_DEFAULT_ORDER)
    return float(tv_distance(tf_probs, llama_p)), tf_probs, llama_p


def _temp_top_p_witnesses() -> list[dict]:
    witnesses: list[dict] = []
    n_list = [6, 8, 10, 12, 16, 24, 32, 48]
    kinds = ["normal", "heavy_tailed", "bimodal", "peaked", "zipf", "nearly_tied"]
    temps = [0.35, 0.5, 0.6, 0.7, 1.4, 1.8, 2.0]
    top_ps = [0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
    for idx in range(MAX_CANDIDATES):
        if len(witnesses) >= TARGET_WITNESSES:
            break
        n = n_list[idx % len(n_list)]
        kind = kinds[idx % len(kinds)]
        temp = temps[(idx // len(n_list)) % len(temps)]
        top_p = top_ps[(idx // (len(n_list) * len(kinds))) % len(top_ps)]
        seed = stable_seed("mechanism-temp-top-p", idx, n, kind, temp, top_p)
        logits = make_logits(kind, n, seed)
        cfg = SamplerConfig(
            temperature=temp,
            top_k=0,
            top_p=top_p,
            min_p=0.0,
            min_keep=1,
        )
        tv, tf_probs, llama_p = _eval_pair(logits, cfg)
        if tv < TV_THRESHOLD:
            continue
        witnesses.append(
            _witness(
                "temperature_top_p_order",
                idx,
                n,
                kind,
                seed,
                cfg,
                tv,
                tf_probs,
                llama_p,
                {
                    "transformers_effective_order": ["temperature", "top_p"],
                    "llama_effective_order": ["top_p", "temperature"],
                },
            )
        )
    if len(witnesses) < TARGET_WITNESSES:
        raise RuntimeError(
            f"temperature/top-p order: only {len(witnesses)} witnesses >= {TV_THRESHOLD}"
        )
    return witnesses


def _temp_min_p_witnesses() -> list[dict]:
    witnesses: list[dict] = []
    n_list = [6, 8, 10, 12, 16, 24, 32, 48]
    kinds = ["normal", "heavy_tailed", "bimodal", "peaked", "zipf", "nearly_tied"]
    temps = [0.35, 0.5, 0.6, 0.7, 1.4, 1.8, 2.0]
    min_ps = [0.05, 0.08, 0.12, 0.18, 0.25, 0.35]
    for idx in range(MAX_CANDIDATES):
        if len(witnesses) >= TARGET_WITNESSES:
            break
        n = n_list[idx % len(n_list)]
        kind = kinds[(idx // 2) % len(kinds)]
        temp = temps[(idx // len(n_list)) % len(temps)]
        min_p = min_ps[(idx // (len(n_list) * len(kinds))) % len(min_ps)]
        seed = stable_seed("mechanism-temp-min-p", idx, n, kind, temp, min_p)
        logits = make_logits(kind, n, seed)
        cfg = SamplerConfig(
            temperature=temp,
            top_k=0,
            top_p=1.0,
            min_p=min_p,
            min_keep=1,
        )
        tv, tf_probs, llama_p = _eval_pair(logits, cfg)
        if tv < TV_THRESHOLD:
            continue
        witnesses.append(
            _witness(
                "temperature_min_p_order",
                idx,
                n,
                kind,
                seed,
                cfg,
                tv,
                tf_probs,
                llama_p,
                {
                    "transformers_effective_order": ["temperature", "min_p"],
                    "llama_effective_order": ["min_p", "temperature"],
                },
            )
        )
    if len(witnesses) < TARGET_WITNESSES:
        raise RuntimeError(
            f"temperature/min-p order: only {len(witnesses)} witnesses >= {TV_THRESHOLD}"
        )
    return witnesses


def _top_k_tie_witnesses() -> list[dict]:
    shapes: list[tuple[int, int, int]] = []
    for vocab in [6, 7, 8, 9, 10, 12, 14, 16, 20, 24]:
        for top_k in [2, 3, 4, 5]:
            for tie_count in [2, 3, 4]:
                if top_k < vocab and (top_k - 1) + tie_count <= vocab:
                    shapes.append((vocab, top_k, tie_count))
    tie_levels = [0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
    witnesses: list[dict] = []
    for idx in range(MAX_CANDIDATES):
        if len(witnesses) >= TARGET_WITNESSES:
            break
        vocab, top_k, tie_count = shapes[idx % len(shapes)]
        tie_level = tie_levels[(idx // len(shapes)) % len(tie_levels)]
        seed = stable_seed("mechanism-top-k-tie", idx, vocab, top_k, tie_count, tie_level)
        logits, meta = make_tie_logits(
            vocab, top_k, tie_count, seed, tie_level=tie_level
        )
        cfg = SamplerConfig(
            temperature=1.0,
            top_k=top_k,
            top_p=1.0,
            min_p=0.0,
            min_keep=1,
        )
        tv, tf_probs, llama_p = _eval_pair(logits, cfg)
        if tv < TV_THRESHOLD:
            continue
        witnesses.append(
            _witness(
                "top_k_tie_breaking",
                idx,
                vocab,
                "tie_boundary",
                seed,
                cfg,
                tv,
                tf_probs,
                llama_p,
                {
                    "tie_count": int(meta["tie_count"]),
                    "n_above_boundary": int(meta["n_above_boundary"]),
                    "tie_level": float(meta["tie_level"]),
                    "transformers_effective_order": ["top_k"],
                    "llama_effective_order": ["top_k"],
                },
            )
        )
    if len(witnesses) < TARGET_WITNESSES:
        raise RuntimeError(
            f"top-k ties: only {len(witnesses)} witnesses >= {TV_THRESHOLD}"
        )
    return witnesses


def main() -> int:
    specifications = [
        (
            "temperature_top_p_order",
            "Transformers applies temperature before top-p; "
            "llama.cpp applies top-p before temperature.",
            _temp_top_p_witnesses,
        ),
        (
            "temperature_min_p_order",
            "Transformers applies temperature before min-p; "
            "llama.cpp applies min-p before temperature.",
            _temp_min_p_witnesses,
        ),
        (
            "top_k_tie_breaking",
            "At a tie on the top-k boundary Transformers keeps all tied tokens "
            "while llama.cpp keeps exactly k.",
            _top_k_tie_witnesses,
        ),
    ]
    mechanisms: list[dict] = []
    for name, description, builder in specifications:
        witnesses = builder()
        tvs = [w["tv_distance"] for w in witnesses]
        mechanisms.append(
            {
                "name": name,
                "description": description,
                "witness_count": len(witnesses),
                "witnesses_ge_threshold": sum(1 for tv in tvs if tv >= TV_THRESHOLD),
                "threshold": TV_THRESHOLD,
                "min_tv": min(tvs),
                "max_tv": max(tvs),
                "all_witnesses_ge_threshold": all(tv >= TV_THRESHOLD for tv in tvs),
                "witnesses": witnesses,
            }
        )
    witness_counts = [m["witness_count"] for m in mechanisms]
    report = {
        "schema": "samplerbridge.mechanisms/v1",
        "criterion": "S2",
        "mechanism_count": len(mechanisms),
        "minimum_witness_count": min(witness_counts) if witness_counts else 0,
        "witness_target_per_mechanism": TARGET_WITNESSES,
        "witness_threshold": TV_THRESHOLD,
        "total_witnesses": sum(witness_counts),
        "all_witnesses_ge_threshold": all(
            m["all_witnesses_ge_threshold"] for m in mechanisms
        ),
        "runtime_versions": runtime_versions(),
        "mechanisms": mechanisms,
    }
    path = write_report("mechanisms.json", report)
    print(
        json.dumps(
            {
                "mechanism_count": report["mechanism_count"],
                "minimum_witness_count": report["minimum_witness_count"],
                "total_witnesses": report["total_witnesses"],
                "per_mechanism": {
                    m["name"]: {
                        "witness_count": m["witness_count"],
                        "min_tv": m["min_tv"],
                        "max_tv": m["max_tv"],
                    }
                    for m in mechanisms
                },
            },
            sort_keys=True,
        )
    )
    print(f"wrote {path}")
    ok = (
        report["mechanism_count"] >= 3
        and report["minimum_witness_count"] >= 20
        and report["all_witnesses_ge_threshold"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
