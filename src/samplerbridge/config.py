"""Sampler configuration model and operation ordering helpers."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

ALL_COMPONENTS: tuple[str, ...] = ("temperature", "top_k", "top_p", "min_p")

# Order used by Transformers generation (see generation/utils.py: temperature,
# top_k, top_p, min_p in _get_logits_processor).
TRANSFORMERS_ORDER: tuple[str, ...] = ("temperature", "top_k", "top_p", "min_p")

# Order of these four components in llama.cpp server's default sampler list:
# dry;top_k;typ_p;top_p;min_p;xtc;temperature (temperature last).
LLAMA_DEFAULT_ORDER: tuple[str, ...] = ("top_k", "top_p", "min_p", "temperature")

ORDER_CODES: dict[str, int] = {
    "temperature": 0,
    "top_k": 1,
    "top_p": 2,
    "min_p": 3,
}
CODE_NAMES: dict[int, str] = {v: k for k, v in ORDER_CODES.items()}

# Mapping from our component names to llama.cpp server --samplers names.
LLAMA_SERVER_NAMES: dict[str, str] = {
    "temperature": "temperature",
    "top_k": "top_k",
    "top_p": "top_p",
    "min_p": "min_p",
}

SUPPORTED_CONFIG_KEYS = frozenset(
    {"temperature", "top_k", "top_p", "min_p", "min_keep", "order", "vocab_size"}
)


@dataclass(frozen=True)
class SamplerConfig:
    """Parameters for temperature, top-k, top-p and min-p.

    ``top_k == 0`` means top-k is disabled (matching Transformers generation
    config semantics and llama.cpp's no-op top-k for k <= 0). ``top_p == 1.0``
    and ``min_p == 0.0`` are no-ops. ``min_keep`` maps to Transformers'
    ``min_tokens_to_keep`` and llama.cpp's ``min_keep`` argument.
    """

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    min_keep: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)):
            raise ValueError("temperature must be a positive finite number")
        if not math.isfinite(float(self.temperature)) or float(self.temperature) <= 0.0:
            raise ValueError("temperature must be strictly positive and finite")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int):
            raise ValueError("top_k must be an integer >= 0")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0 (0 disables top-k)")
        if not math.isfinite(float(self.top_p)) or not (0.0 <= float(self.top_p) <= 1.0):
            raise ValueError("top_p must be in [0, 1]")
        if not math.isfinite(float(self.min_p)) or not (0.0 <= float(self.min_p) <= 1.0):
            raise ValueError("min_p must be in [0, 1]")
        if isinstance(self.min_keep, bool) or not isinstance(self.min_keep, int):
            raise ValueError("min_keep must be an integer >= 1")
        if self.min_keep < 1:
            raise ValueError("min_keep must be >= 1")

    def to_dict(self) -> dict[str, float | int]:
        return {
            "temperature": float(self.temperature),
            "top_k": int(self.top_k),
            "top_p": float(self.top_p),
            "min_p": float(self.min_p),
            "min_keep": int(self.min_keep),
        }

    @classmethod
    def from_dict(cls, data: dict) -> SamplerConfig:
        return cls(
            temperature=data.get("temperature", 1.0),
            top_k=data.get("top_k", 0),
            top_p=data.get("top_p", 1.0),
            min_p=data.get("min_p", 0.0),
            min_keep=data.get("min_keep", 1),
        )


def validate_order(order: Iterable[str]) -> tuple[str, ...]:
    names = tuple(order)
    if not names:
        raise ValueError("order must contain at least one component")
    if len(set(names)) != len(names):
        raise ValueError("order contains duplicate components")
    for name in names:
        if name not in ORDER_CODES:
            raise ValueError(f"unknown sampler component: {name!r}")
    return names


def active_components(cfg: SamplerConfig, order: Iterable[str]) -> tuple[str, ...]:
    """Return the effective components from ``order`` for ``cfg``.

    Identity operations (temperature == 1, top_k == 0, top_p == 1, min_p == 0)
    are skipped, mirroring Transformers generation, which does not construct
    warpers for them. llama.cpp constructs empty no-op samplers for the same
    values, so distributions are unchanged either way.
    """
    names = validate_order(order)
    out: list[str] = []
    for name in names:
        if name == "temperature" and float(cfg.temperature) != 1.0:
            out.append(name)
        elif name == "top_k" and cfg.top_k > 0:
            out.append(name)
        elif name == "top_p" and float(cfg.top_p) < 1.0:
            out.append(name)
        elif name == "min_p" and float(cfg.min_p) > 0.0:
            out.append(name)
    return tuple(out)


def llama_order_codes(order: Iterable[str]) -> tuple[int, ...]:
    return tuple(ORDER_CODES[name] for name in validate_order(order))


def order_from_codes(codes: Iterable[int]) -> tuple[str, ...]:
    names: list[str] = []
    for code in codes:
        if code not in CODE_NAMES:
            raise ValueError(f"unknown order code: {code!r}")
        names.append(CODE_NAMES[code])
    return validate_order(names)


def llama_server_settings(cfg: SamplerConfig, order: Iterable[str]) -> dict:
    """Render translated settings in a llama.cpp server-oriented shape."""
    names = validate_order(order)
    return {
        "samplers": [LLAMA_SERVER_NAMES[name] for name in names],
        "sampler_sequence": ";".join(LLAMA_SERVER_NAMES[name] for name in names),
        "temp": float(cfg.temperature),
        "top_k": int(cfg.top_k),
        "top_p": float(cfg.top_p),
        "min_p": float(cfg.min_p),
        "min_keep": int(cfg.min_keep),
    }


def unsupported_policy_reasons(spec: dict) -> list[str]:
    """Return reasons a config/policy spec is outside the supported 4-sampler core.

    This is used for limitation cases containing Transformers-only processors,
    llama.cpp-only samplers, or parameters outside the supported domains.
    """
    reasons: list[str] = []
    extra_keys = sorted(set(spec) - SUPPORTED_CONFIG_KEYS)
    for key in extra_keys:
        reasons.append(f"unsupported_policy_key:{key}")

    if "transformers_processors" in spec:
        for name in spec["transformers_processors"]:
            if name not in {"temperature", "top_k", "top_p", "min_p"}:
                reasons.append(f"transformers_processor_outside_core:{name}")

    if "llama_samplers" in spec:
        for name in spec["llama_samplers"]:
            if name not in {"temperature", "temp", "top_k", "top_p", "min_p"}:
                reasons.append(f"llama_sampler_outside_core:{name}")

    if "temperature" in spec:
        try:
            t = float(spec["temperature"])
            if not math.isfinite(t) or t <= 0.0:
                reasons.append("unsupported_temperature_policy:nonpositive")
        except (TypeError, ValueError):
            reasons.append("unsupported_temperature_policy:invalid")
    if "min_p" in spec:
        try:
            p = float(spec["min_p"])
            if not math.isfinite(p) or p < 0.0 or p > 1.0:
                reasons.append("unsupported_min_p_policy:out_of_range")
        except (TypeError, ValueError):
            reasons.append("unsupported_min_p_policy:invalid")
    if "top_p" in spec:
        try:
            p = float(spec["top_p"])
            if not math.isfinite(p) or p < 0.0 or p > 1.0:
                reasons.append("unsupported_top_p_policy:out_of_range")
        except (TypeError, ValueError):
            reasons.append("unsupported_top_p_policy:invalid")
    if "top_k" in spec:
        try:
            k = int(spec["top_k"])
            if k < 0:
                reasons.append("unsupported_top_k_policy:negative")
        except (TypeError, ValueError):
            reasons.append("unsupported_top_k_policy:invalid")
    if "min_keep" in spec:
        try:
            mk = int(spec["min_keep"])
            if mk < 1:
                reasons.append("unsupported_min_keep_policy:nonpositive")
        except (TypeError, ValueError):
            reasons.append("unsupported_min_keep_policy:invalid")
    return reasons
