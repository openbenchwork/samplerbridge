#!/usr/bin/env python3
"""S3: compare both native implementations with independent float64 references."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from common import runtime_versions, write_report  # noqa: E402
from samplerbridge.cases import generate_reference_controls  # noqa: E402
from samplerbridge.metrics import max_abs_error, tv_distance  # noqa: E402
from samplerbridge.native import llama_probs, transformers_probs  # noqa: E402
from samplerbridge.reference import reference_probs  # noqa: E402

CONTROLS_PER_RUNTIME = 300
TOLERANCE = 1e-5


def _native_probs(runtime: str, logits, cfg, order):
    if runtime == "transformers":
        return transformers_probs(logits, cfg, order)
    probs, _ = llama_probs(logits, cfg, order)
    return probs


def main() -> int:
    results: list[dict] = []
    runtime_summaries: dict[str, dict] = {}
    for runtime in ("transformers", "llama"):
        controls = generate_reference_controls(runtime, count=CONTROLS_PER_RUNTIME)
        rt_results: list[dict] = []
        for control in controls:
            cfg = control["config"]
            logits = control["logits"]
            order = control["order"]
            ref = reference_probs(logits, cfg, order, runtime)
            got = _native_probs(runtime, logits, cfg, order)
            error = float(max_abs_error(ref, got))
            tv = float(tv_distance(ref, got))
            passed = bool(error <= TOLERANCE)
            record = {
                "id": control["id"],
                "runtime": runtime,
                "vocab_size": int(control["vocab_size"]),
                "logit_kind": control["logit_kind"],
                "seed": int(control["seed"]),
                "config": cfg.to_dict(),
                "order": list(order),
                "margin": float(control["margin"]),
                "max_abs_error": error,
                "tv_distance": tv,
                "passed": passed,
            }
            results.append(record)
            rt_results.append(record)
        rt_passed = sum(1 for r in rt_results if r["passed"])
        runtime_summaries[runtime] = {
            "controls": len(rt_results),
            "passed": rt_passed,
            "max_error": max((r["max_abs_error"] for r in rt_results), default=float("inf")),
            "max_tv": max((r["tv_distance"] for r in rt_results), default=float("inf")),
        }

    total_passed = sum(1 for r in results if r["passed"])
    max_error = max((r["max_abs_error"] for r in results), default=float("inf"))
    max_tv = max((r["tv_distance"] for r in results), default=float("inf"))
    report = {
        "schema": "samplerbridge.reference/v1",
        "criterion": "S3",
        "controls_per_runtime": CONTROLS_PER_RUNTIME,
        "total_controls": len(results),
        "passed": total_passed,
        "max_error": float(max_error),
        "max_tv": float(max_tv),
        "tolerance": TOLERANCE,
        "runtimes": runtime_summaries,
        "runtime_versions": runtime_versions(),
        "results": results,
    }
    path = write_report("reference.json", report)
    print(
        json.dumps(
            {
                "total_controls": report["total_controls"],
                "passed": report["passed"],
                "max_error": report["max_error"],
                "runtimes": runtime_summaries,
            },
            sort_keys=True,
        )
    )
    print(f"wrote {path}")
    ok = (
        report["total_controls"] == 2 * CONTROLS_PER_RUNTIME
        and report["passed"] == 2 * CONTROLS_PER_RUNTIME
        and report["max_error"] <= TOLERANCE
        and all(
            summary["passed"] == CONTROLS_PER_RUNTIME
            for summary in runtime_summaries.values()
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
