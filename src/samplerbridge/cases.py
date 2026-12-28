"""Deterministic synthetic logits and configuration generators."""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Iterator

import numpy as np

from samplerbridge.config import (
    ALL_COMPONENTS,
    LLAMA_DEFAULT_ORDER,
    TRANSFORMERS_ORDER,
    SamplerConfig,
)
from samplerbridge.reference import control_margin

ALL_ORDERS: tuple[tuple[str, ...], ...] = tuple(itertools.permutations(ALL_COMPONENTS))

PAIR_VOCAB_SIZES: tuple[int, ...] = (
    3,
    4,
    5,
    6,
    8,
    12,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
)

LOGIT_KINDS: tuple[str, ...] = (
    "heavy_tailed",
    "flat",
    "peaked",
    "nearly_tied",
    "normal",
    "zipf",
    "bimodal",
)

CONTROL_VOCAB_SIZES: tuple[int, ...] = (
    3,
    4,
    5,
    8,
    12,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    160,
    256,
    384,
    512,
    768,
    1024,
)

TRANSLATION_VOCAB_SIZES: tuple[int, ...] = (
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
)


def stable_seed(*parts: object) -> int:
    """Deterministic 32-bit seed derived from parts (stable across processes)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little")


def make_logits(kind: str, vocab_size: int, seed: int) -> np.ndarray:
    """Generate deterministic synthetic logits for a named distribution family."""
    n = int(vocab_size)
    if n < 2:
        raise ValueError("vocab_size must be >= 2")
    rng = np.random.default_rng(int(seed))
    if kind == "heavy_tailed":
        raw = rng.pareto(1.5, size=n) + 1e-3
        x = np.log(np.minimum(raw, 1e4)) + rng.normal(0.0, 0.05, size=n)
        x = np.clip(x, -12.0, 12.0)
    elif kind == "flat":
        x = rng.uniform(-0.15, 0.15, size=n)
    elif kind == "peaked":
        x = rng.uniform(-1.5, 0.0, size=n)
        peak = int(rng.integers(0, n))
        x[peak] = rng.uniform(3.0, 6.0)
    elif kind == "nearly_tied":
        base = rng.uniform(-0.05, 0.05, size=n)
        x = base + np.linspace(-0.02, 0.02, n)
        rng.shuffle(x)
    elif kind == "normal":
        x = rng.normal(0.0, 1.5, size=n)
    elif kind == "zipf":
        ranks = np.arange(1, n + 1, dtype=np.float64)
        x = -np.log(ranks) * rng.uniform(0.8, 1.5) + rng.normal(0.0, 0.03, size=n)
        rng.shuffle(x)
    elif kind == "bimodal":
        x = rng.uniform(-2.0, -0.5, size=n)
        p1, p2 = rng.choice(n, size=2, replace=False)
        x[p1] = rng.uniform(2.0, 4.0)
        x[p2] = rng.uniform(1.5, 3.0)
    elif kind == "uniform":
        x = np.zeros(n, dtype=np.float64)
    else:
        raise ValueError(f"unknown logit kind: {kind!r}")
    x = x - float(np.mean(x))
    return np.ascontiguousarray(x.astype(np.float32))


def make_tie_logits(
    vocab_size: int,
    top_k: int,
    tie_count: int,
    seed: int,
    *,
    tie_level: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Construct logits with ``tie_count`` equal scores spanning the top-k boundary.

    There are ``top_k - 1`` strictly higher tokens and ``tie_count >= 2`` equal
    tokens at the boundary value, so Transformers' TopKLogitsWarper keeps all
    tied boundary tokens while llama.cpp truncates to exactly ``top_k``.
    """
    n = int(vocab_size)
    k = int(top_k)
    m = int(tie_count)
    if k < 1:
        raise ValueError("top_k must be >= 1")
    if m < 2:
        raise ValueError("tie_count must be >= 2")
    n_above = k - 1
    if n_above + m > n:
        raise ValueError("vocab_size too small for requested top_k and tie_count")
    rng = np.random.default_rng(int(seed))
    if tie_level is None:
        tie_level = float(rng.uniform(0.35, 0.9))
    logits = np.empty(n, dtype=np.float64)
    if n_above > 0:
        above = np.linspace(2.2, 1.15 + tie_level * 0.2, n_above) + 0.02 * rng.random(n_above)
        logits[:n_above] = above
    logits[n_above : n_above + m] = tie_level
    n_rest = n - n_above - m
    if n_rest > 0:
        rest = tie_level - np.linspace(0.6, 1.6 + 2.5, n_rest) - 0.03 * rng.random(n_rest)
        logits[n_above + m :] = rest
    perm = rng.permutation(n)
    out = np.ascontiguousarray(logits[perm].astype(np.float32))
    meta = {
        "vocab_size": n,
        "top_k": k,
        "tie_count": m,
        "n_above_boundary": n_above,
        "tie_level": float(tie_level),
    }
    return out, meta


def _sample_pair_config(rng: np.random.Generator, vocab_size: int) -> SamplerConfig:
    temperature = float(rng.choice([0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 0.6, 1.35]))
    if rng.random() < 0.5:
        top_k = 0
    else:
        candidates = [1, 2, 3, 5, 8, 13, 21, 34, 55, 100, 200, 500, 1000, 4096]
        choices = [k for k in candidates if k <= max(1, vocab_size)]
        top_k = int(rng.choice(choices if choices else [1]))
    top_p = float(rng.choice([0.5, 0.7, 0.8, 0.9, 0.95, 1.0]))
    min_p = float(rng.choice([0.0, 0.02, 0.05, 0.1, 0.15]))
    min_keep = int(rng.choice([1, 1, 1, 2]))
    return SamplerConfig(
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        min_keep=min_keep,
    )


def iter_native_pairs(count: int = 2400) -> Iterator[dict]:
    """Yield deterministic synthetic logit/config pairs for S1."""
    rng = np.random.default_rng(stable_seed("native-pairs", count))
    for i in range(count):
        vocab_size = PAIR_VOCAB_SIZES[i % len(PAIR_VOCAB_SIZES)]
        kind = LOGIT_KINDS[i % len(LOGIT_KINDS)]
        seed = stable_seed("native-pair", i, vocab_size, kind)
        cfg = _sample_pair_config(rng, vocab_size)
        logits = make_logits(kind, vocab_size, seed)
        yield {
            "id": f"native-{i:04d}",
            "vocab_size": vocab_size,
            "kind": kind,
            "seed": seed,
            "config": cfg,
            "logits": logits,
        }


def _unique_float32(logits: np.ndarray) -> bool:
    return np.unique(logits).size == logits.size


def generate_reference_controls(
    runtime: str, count: int = 300, seed_base: int = 20261227, min_margin: float = 1e-3
) -> list[dict]:
    """Generate unambiguous controls (tie-free + threshold-margin >= min_margin)."""
    if runtime not in {"transformers", "llama"}:
        raise ValueError("runtime must be 'transformers' or 'llama'")
    rng = np.random.default_rng(stable_seed("reference-controls", runtime, seed_base))
    controls: list[dict] = []
    attempt = 0
    max_attempts = count * 500
    while len(controls) < count and attempt < max_attempts:
        idx = attempt
        attempt += 1
        vocab_size = CONTROL_VOCAB_SIZES[idx % len(CONTROL_VOCAB_SIZES)]
        kind = LOGIT_KINDS[idx % len(LOGIT_KINDS)]
        seed = stable_seed("reference-control", runtime, seed_base, idx)
        logits = make_logits(kind, vocab_size, seed)
        if not _unique_float32(logits):
            continue
        order = ALL_ORDERS[idx % len(ALL_ORDERS)]

        temperature = float(rng.choice([0.35, 0.5, 0.7, 0.85, 1.0, 1.15, 1.4, 1.8, 2.2]))
        if rng.random() < 0.25 or vocab_size <= 3:
            top_k = 0
        else:
            k_choices = [k for k in [2, 3, 4, 5, 8, 12, 20, 32, 64, 128] if 1 < k < vocab_size]
            top_k = int(rng.choice(k_choices)) if k_choices else 0
        top_p = float(rng.choice([0.3, 0.5, 0.65, 0.75, 0.85, 0.92, 0.97, 1.0]))
        min_p = float(rng.choice([0.0, 0.02, 0.05, 0.1, 0.15, 0.25]))
        min_keep = int(rng.choice([1, 1, 1, 2]))
        cfg = SamplerConfig(
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            min_keep=min_keep,
        )
        margin = control_margin(logits, cfg, order, runtime)
        if margin < min_margin:
            continue
        controls.append(
            {
                "id": f"{runtime}-control-{len(controls):03d}",
                "runtime": runtime,
                "vocab_size": vocab_size,
                "logit_kind": kind,
                "seed": seed,
                "config": cfg,
                "order": order,
                "margin": float(margin),
                "logits": logits,
            }
        )
    if len(controls) != count:
        raise RuntimeError(f"could only generate {len(controls)}/{count} unambiguous controls")
    return controls


def make_calibration_probes(
    config_index: int, vocab_size: int, count: int = 4
) -> list[np.ndarray]:
    probes: list[np.ndarray] = []
    for j in range(count):
        kind = LOGIT_KINDS[(config_index + j) % len(LOGIT_KINDS)]
        seed = stable_seed("translation-calibration", config_index, j, vocab_size)
        probes.append(make_logits(kind, vocab_size, seed))
    return probes


def generate_translation_configs(count: int = 100, seed_base: int = 20261228) -> list[dict]:
    """Generate deterministic order-repairable configs and held-out logits.

    Each config has all four core transforms active and 32 held-out, tie-free
    distributions (unique float32 logits) with calibration probes kept separate.
    """
    rng = np.random.default_rng(stable_seed("translation-configs", seed_base))
    out: list[dict] = []
    for i in range(count):
        vocab_size = TRANSLATION_VOCAB_SIZES[i % len(TRANSLATION_VOCAB_SIZES)]
        temperature = float(rng.choice([0.4, 0.5, 0.65, 0.8, 1.2, 1.5, 1.8]))
        k_choices = [k for k in [2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48] if k < vocab_size]
        top_k = int(rng.choice(k_choices))
        top_p = float(rng.choice([0.6, 0.7, 0.8, 0.88, 0.93, 0.97]))
        min_p = float(rng.choice([0.02, 0.05, 0.08, 0.12, 0.18]))
        cfg = SamplerConfig(
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            min_keep=1,
        )
        calibration = make_calibration_probes(i, vocab_size, count=4)
        holdout: list[np.ndarray] = []
        for j in range(32):
            kind = LOGIT_KINDS[(i + j) % len(LOGIT_KINDS)]
            seed = stable_seed("translation-holdout", seed_base, i, j, vocab_size)
            logits = make_logits(kind, vocab_size, seed)
            if not _unique_float32(logits):
                # Regenerate deterministically with a perturbed seed until tie-free.
                salt = 1
                while not _unique_float32(logits):
                    logits = make_logits(
                        kind, vocab_size, stable_seed("translation-holdout-tiebreak", seed, salt)
                    )
                    salt += 1
            holdout.append(logits)
        out.append(
            {
                "id": f"translate-config-{i:03d}",
                "vocab_size": vocab_size,
                "config": cfg,
                "calibration": calibration,
                "holdout": holdout,
            }
        )
    return out


def make_limitation_cases() -> list[dict]:
    """Construct 40 non-equivalent tie or unsupported-policy cases for S5."""
    cases: list[dict] = []

    # 20 top-k tie cases: tie group spanning the top-k boundary.
    tie_shapes = [
        (4, 2, 2),
        (5, 2, 2),
        (5, 2, 3),
        (6, 2, 2),
        (6, 2, 3),
        (6, 3, 2),
        (7, 3, 2),
        (7, 3, 3),
        (8, 2, 3),
        (8, 3, 2),
        (8, 4, 2),
        (10, 2, 4),
        (10, 3, 3),
        (10, 4, 2),
        (12, 2, 3),
        (12, 3, 4),
        (12, 5, 2),
        (16, 3, 5),
        (16, 4, 3),
        (20, 4, 4),
    ]
    for i, (vocab, top_k, ties) in enumerate(tie_shapes):
        seed = stable_seed("limitation-tie", i, vocab, top_k, ties)
        logits, meta = make_tie_logits(
            vocab, top_k, ties, seed, tie_level=0.45 + 0.02 * (i % 10)
        )
        spec = {
            "temperature": 1.0,
            "top_k": top_k,
            "top_p": 1.0,
            "min_p": 0.0,
            "min_keep": 1,
        }
        cases.append(
            {
                "id": f"limitation-tie-{i:02d}",
                "kind": "tie",
                "description": (
                    f"top-k tie at boundary: vocab={vocab}, top_k={top_k}, tied={ties}"
                ),
                "spec": spec,
                "logits": logits,
                "meta": meta,
            }
        )

    transformer_policies = [
        {
            "temperature": 0.8,
            "top_p": 0.9,
            "transformers_processors": ["typical_p"],
            "typical_p": 0.5,
        },
        {"transformers_processors": ["epsilon_cutoff"], "epsilon_cutoff": 0.01},
        {"transformers_processors": ["eta_cutoff"], "eta_cutoff": 0.02},
        {"repetition_penalty": 1.2},
        {"no_repeat_ngram_size": 3},
        {"transformers_processors": ["sequence_bias"]},
        {
            "transformers_processors": ["encoder_repetition_penalty"],
            "encoder_repetition_penalty": 1.1,
        },
        {"transformers_processors": ["suppress_tokens"], "suppress_tokens": [1, 2]},
    ]
    llama_policies = [
        {"llama_samplers": ["top_k", "xtc", "temperature"]},
        {"llama_samplers": ["dry", "temperature"]},
        {"llama_samplers": ["top_n_sigma", "temperature"]},
        {"llama_samplers": ["temp_ext"]},
        {"llama_samplers": ["mirostat_v2"]},
        {"llama_samplers": ["adaptive_p"]},
        {"llama_samplers": ["penalties", "top_p"]},
        {"llama_samplers": ["logit_bias"]},
    ]
    invalid_policies = [
        {"temperature": 0.0, "top_k": 5},
        {"temperature": 0.7, "min_p": 1.5},
        {"temperature": 0.8, "top_p": 1.2},
        {"temperature": 1.0, "top_k": -1},
    ]
    unsupported_specs = transformer_policies + llama_policies + invalid_policies
    assert len(unsupported_specs) == 20
    for i, spec in enumerate(unsupported_specs):
        vocab = 8 + (i % 5)
        seed = stable_seed("limitation-unsupported", i)
        logits = make_logits("normal", vocab, seed)
        cases.append(
            {
                "id": f"limitation-unsupported-{i:02d}",
                "kind": "unsupported_policy",
                "description": f"unsupported sampler policy case {i}: {sorted(spec)}",
                "spec": spec,
                "logits": logits,
                "meta": {},
            }
        )
    assert len(cases) == 40
    return cases


def canonical_pair_orders() -> tuple[tuple[str, ...], tuple[str, ...]]:
    return TRANSFORMERS_ORDER, LLAMA_DEFAULT_ORDER


__all__ = [
    "ALL_ORDERS",
    "CONTROL_VOCAB_SIZES",
    "LLAMA_DEFAULT_ORDER",
    "LOGIT_KINDS",
    "PAIR_VOCAB_SIZES",
    "TRANSFORMERS_ORDER",
    "TRANSLATION_VOCAB_SIZES",
    "generate_reference_controls",
    "generate_translation_configs",
    "iter_native_pairs",
    "make_calibration_probes",
    "make_limitation_cases",
    "make_logits",
    "make_tie_logits",
    "stable_seed",
]
