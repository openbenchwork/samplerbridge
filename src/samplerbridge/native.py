"""Wrappers around the two real native sampler implementations.

Transformers path: real ``transformers.generation.logits_process`` warpers on
CPU PyTorch tensors.

llama.cpp path: real ``llama_sampler_*`` components compiled from the pinned
llama.cpp source into the native harness library loaded via ctypes.
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from samplerbridge.config import (
    ORDER_CODES,
    SamplerConfig,
    llama_order_codes,
    validate_order,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LLAMA_LIB = PROJECT_ROOT / ".runtime" / "libsb_llama.so"


class NativeExecutionError(RuntimeError):
    """Raised when a native sampler call fails."""


class NativeLibraryMissingError(NativeExecutionError):
    """Raised when the compiled llama.cpp harness library is not built."""


def llama_library_path() -> Path:
    override = os.environ.get("SAMPLERBRIDGE_LLAMA_LIB")
    return Path(override) if override else DEFAULT_LLAMA_LIB


_LLAMA_LIB_CACHE: dict[str, ctypes.CDLL] = {}


def load_llama_library(path: Path | None = None) -> ctypes.CDLL:
    lib_path = Path(path) if path is not None else llama_library_path()
    key = str(lib_path.resolve()) if lib_path.exists() else str(lib_path)
    if key in _LLAMA_LIB_CACHE:
        return _LLAMA_LIB_CACHE[key]
    if not lib_path.exists():
        raise NativeLibraryMissingError(
            f"native llama.cpp harness library not found at {lib_path}; "
            "run `uv run python experiments/build_native.py` first"
        )
    lib = ctypes.CDLL(str(lib_path))
    lib.sb_llama_version.argtypes = []
    lib.sb_llama_version.restype = ctypes.c_char_p
    lib.sb_llama_apply.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # logits
        ctypes.c_int32,  # n_vocab
        ctypes.c_float,  # temperature
        ctypes.c_int32,  # top_k
        ctypes.c_float,  # top_p
        ctypes.c_float,  # min_p
        ctypes.c_int32,  # min_keep
        ctypes.POINTER(ctypes.c_int32),  # order
        ctypes.c_int32,  # order_len
        ctypes.c_uint32,  # seed
        ctypes.POINTER(ctypes.c_float),  # out_probs
        ctypes.POINTER(ctypes.c_int32),  # out_selected
    ]
    lib.sb_llama_apply.restype = ctypes.c_int
    _LLAMA_LIB_CACHE[key] = lib
    return lib


def _as_float32_logits(logits: Iterable[float] | np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(logits, dtype=np.float32))
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("logits must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits must be finite")
    return arr


def llama_version() -> str:
    lib = load_llama_library()
    raw = lib.sb_llama_version()
    return raw.decode("utf-8") if raw else ""


def llama_probs(
    logits: Iterable[float] | np.ndarray,
    cfg: SamplerConfig,
    order: Iterable[str],
    *,
    seed: int = 0,
) -> tuple[np.ndarray, int]:
    """Run the real llama.cpp sampler chain and return (probs, selected_token)."""
    arr = _as_float32_logits(logits)
    names = validate_order(order)
    codes = np.ascontiguousarray(np.asarray(llama_order_codes(names), dtype=np.int32))
    lib = load_llama_library()
    out_probs = np.zeros(arr.size, dtype=np.float32)
    selected = ctypes.c_int32(-1)
    order_ptr = codes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    rc = lib.sb_llama_apply(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int32(arr.size),
        ctypes.c_float(float(cfg.temperature)),
        ctypes.c_int32(int(cfg.top_k)),
        ctypes.c_float(float(cfg.top_p)),
        ctypes.c_float(float(cfg.min_p)),
        ctypes.c_int32(int(cfg.min_keep)),
        order_ptr,
        ctypes.c_int32(codes.size),
        ctypes.c_uint32(seed),
        out_probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(selected),
    )
    if rc != 0:
        raise NativeExecutionError(f"native llama.cpp harness returned error code {rc}")
    return out_probs.astype(np.float64), int(selected.value)


def _get_transformers_processors():
    try:
        import torch
        from transformers.generation.logits_process import (
            MinPLogitsWarper,
            TemperatureLogitsWarper,
            TopKLogitsWarper,
            TopPLogitsWarper,
        )
    except Exception as exc:  # pragma: no cover - environment failure path
        raise NativeExecutionError(f"failed to import Transformers CPU processors: {exc}") from exc
    return torch, TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper, MinPLogitsWarper


def transformers_probs(
    logits: Iterable[float] | np.ndarray,
    cfg: SamplerConfig,
    order: Iterable[str],
) -> np.ndarray:
    """Run real Transformers logits processors on CPU PyTorch and return probs."""
    arr = _as_float32_logits(logits)
    names = validate_order(order)
    (
        torch,
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
        MinPLogitsWarper,
    ) = _get_transformers_processors()

    scores = torch.tensor(arr, dtype=torch.float32).reshape(1, -1)
    input_ids = torch.zeros((1, 1), dtype=torch.long)

    for name in names:
        if name == "temperature":
            if float(cfg.temperature) == 1.0:
                continue
            processor = TemperatureLogitsWarper(float(cfg.temperature))
        elif name == "top_k":
            if cfg.top_k <= 0:
                continue
            processor = TopKLogitsWarper(
                top_k=int(cfg.top_k), min_tokens_to_keep=int(cfg.min_keep)
            )
        elif name == "top_p":
            if float(cfg.top_p) >= 1.0:
                continue
            processor = TopPLogitsWarper(
                top_p=float(cfg.top_p), min_tokens_to_keep=int(cfg.min_keep)
            )
        elif name == "min_p":
            if float(cfg.min_p) <= 0.0:
                continue
            processor = MinPLogitsWarper(
                min_p=float(cfg.min_p), min_tokens_to_keep=int(cfg.min_keep)
            )
        else:  # pragma: no cover - validate_order already rejects
            raise ValueError(f"unknown component {name!r}")
        scores = processor(input_ids, scores)

    probs = torch.softmax(scores, dim=-1)[0]
    out = probs.detach().to(torch.float64).cpu().numpy().astype(np.float64)
    if not np.all(np.isfinite(out)):
        raise NativeExecutionError("Transformers returned non-finite probabilities")
    return out


def active_transformers_processor_names(cfg: SamplerConfig, order: Iterable[str]) -> list[str]:
    """List processor classes that would actually be instantiated."""
    names: list[str] = []
    for name in validate_order(order):
        if name == "temperature" and float(cfg.temperature) != 1.0:
            names.append("TemperatureLogitsWarper")
        elif name == "top_k" and cfg.top_k > 0:
            names.append("TopKLogitsWarper")
        elif name == "top_p" and float(cfg.top_p) < 1.0:
            names.append("TopPLogitsWarper")
        elif name == "min_p" and float(cfg.min_p) > 0.0:
            names.append("MinPLogitsWarper")
    return names


__all__ = [
    "DEFAULT_LLAMA_LIB",
    "ORDER_CODES",
    "NativeExecutionError",
    "NativeLibraryMissingError",
    "PROJECT_ROOT",
    "active_transformers_processor_names",
    "llama_library_path",
    "llama_probs",
    "llama_version",
    "load_llama_library",
    "transformers_probs",
]
