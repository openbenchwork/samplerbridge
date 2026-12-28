"""Command-line interface for SamplerBridge."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .config import (
    LLAMA_DEFAULT_ORDER,
    TRANSFORMERS_ORDER,
    SamplerConfig,
    validate_order,
)
from .metrics import max_abs_error, support_diff, tv_distance


def _load_input(path: str) -> dict[str, Any]:
    try:
        text = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read input {path!r}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON input: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("input JSON must be an object")
    return data


def _parse_logits(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list of finite numbers")
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain only numbers") from exc
    if arr.ndim != 1 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a non-empty list of finite numbers")
    return np.ascontiguousarray(arr.astype(np.float32))


def _parse_config(value: Any) -> SamplerConfig:
    if value is None:
        return SamplerConfig()
    if not isinstance(value, dict):
        raise ValueError("config must be a JSON object")
    allowed = {"temperature", "top_k", "top_p", "min_p", "min_keep"}
    extra = sorted(set(value) - allowed)
    if extra:
        raise ValueError(f"unsupported config keys: {', '.join(extra)}")
    try:
        return SamplerConfig.from_dict(value)
    except ValueError as exc:
        raise ValueError(f"invalid config: {exc}") from exc


def _parse_order(value: Any, default: tuple[str, ...], name: str) -> tuple[str, ...]:
    if value is None:
        return default
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list of sampler component names")
    try:
        return validate_order(value)
    except ValueError as exc:
        raise ValueError(f"invalid {name}: {exc}") from exc


def _parse_probe_list(value: Any, name: str) -> list[np.ndarray]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list of logit vectors")
    return [_parse_logits(item, f"{name}[{i}]") for i, item in enumerate(value)]


def _cmd_version(_args: argparse.Namespace) -> int:
    print(__version__)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    data = _load_input(args.input)
    logits = _parse_logits(data.get("logits"), "logits")
    cfg = _parse_config(data.get("config"))
    tf_order = _parse_order(
        data.get("transformers_order"), TRANSFORMERS_ORDER, "transformers_order"
    )
    llama_order = _parse_order(
        data.get("llama_order"), LLAMA_DEFAULT_ORDER, "llama_order"
    )
    from .native import llama_probs, transformers_probs

    tf_probs = transformers_probs(logits, cfg, tf_order)
    llama_probs_arr, selected = llama_probs(logits, cfg, llama_order)
    payload = {
        "config": cfg.to_dict(),
        "transformers_order": list(tf_order),
        "llama_order": list(llama_order),
        "tv_distance": float(tv_distance(tf_probs, llama_probs_arr)),
        "max_abs_error": float(max_abs_error(tf_probs, llama_probs_arr)),
        "support_diff": support_diff(tf_probs, llama_probs_arr),
        "transformers_probs": [float(x) for x in tf_probs],
        "llama_probs": [float(x) for x in llama_probs_arr],
        "llama_selected": int(selected),
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        support = payload["support_diff"]
        print(f"vocab_size: {logits.size}")
        print(f"tv_distance: {payload['tv_distance']:.9f}")
        print(f"max_abs_error: {payload['max_abs_error']:.9f}")
        print(
            "support_diff: "
            f"transformers_only={support['transformers_only']} "
            f"llama_only={support['llama_only']}"
        )
        print(f"transformers_probs: {payload['transformers_probs']}")
        print(f"llama_probs: {payload['llama_probs']}")
    return 0


def _cmd_translate(args: argparse.Namespace) -> int:
    data = _load_input(args.input)
    cfg = _parse_config(data.get("config"))
    calibration = _parse_probe_list(data.get("calibration_probes"), "calibration_probes")
    holdout = _parse_probe_list(data.get("holdout_logits"), "holdout_logits")
    tolerance_value = data.get("tolerance", 1e-5)
    if isinstance(tolerance_value, bool) or not isinstance(tolerance_value, (int, float)):
        raise ValueError("tolerance must be a positive finite number")
    tolerance = float(tolerance_value)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be a positive finite number")
    from .translation import translate_config

    result = translate_config(
        cfg,
        calibration,
        holdout,
        tolerance=tolerance,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["verified"] else 1


def _cmd_identity(args: argparse.Namespace) -> int:
    from .identity import verify_native_identity

    report = verify_native_identity()
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        transformers = report.get("transformers", {})
        llama_cpp = report.get("llama_cpp", {})
        print(f"all_checks_passed: {report.get('all_checks_passed')}")
        print(
            f"transformers: {transformers.get('version')} "
            f"torch={transformers.get('torch_version')}"
        )
        print(
            f"llama.cpp: {llama_cpp.get('llama_version')} "
            f"commit={llama_cpp.get('commit')}"
        )
    return 0 if report.get("all_checks_passed") else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="samplerbridge",
        description=(
            "Compare Transformers logits processors and compiled llama.cpp sampler "
            "probabilities, and generate verified llama.cpp sampler order/settings."
        ),
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    version = sub.add_parser("version", help="print package version")
    version.set_defaults(func=_cmd_version)

    compare = sub.add_parser(
        "compare", help="compare native probabilities for one logits vector"
    )
    compare.add_argument(
        "--input",
        required=True,
        help='JSON file (or "-") with logits, optional config/orders',
    )
    compare.add_argument("--json", action="store_true", help="emit full JSON payload")
    compare.set_defaults(func=_cmd_compare)

    translate = sub.add_parser(
        "translate",
        help="search sampler order settings and verify on held-out logits",
    )
    translate.add_argument(
        "--input",
        required=True,
        help='JSON file (or "-") with config, calibration_probes, holdout_logits',
    )
    translate.set_defaults(func=_cmd_translate)

    identity = sub.add_parser(
        "identity", help="verify loaded Transformers and llama.cpp native identities"
    )
    identity.add_argument("--out", help="optional path to write full identity report JSON")
    identity.add_argument("--json", action="store_true", help="emit full identity report")
    identity.set_defaults(func=_cmd_identity)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"samplerbridge: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
