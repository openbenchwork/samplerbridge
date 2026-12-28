#!/usr/bin/env python3
"""S4: translate 100 order-repairable configs and verify on held-out logits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from common import runtime_versions, write_report  # noqa: E402
from samplerbridge.cases import generate_translation_configs  # noqa: E402
from samplerbridge.translation import translate_config  # noqa: E402

CONFIGS_TOTAL = 100
HOLDOUT_PER_CONFIG = 32
TOLERANCE = 1e-5


def _is_tie_free(logits: np.ndarray) -> bool:
    arr = np.asarray(logits, dtype=np.float32)
    return np.unique(arr).size == arr.size


def main() -> int:
    configs = generate_translation_configs(count=CONFIGS_TOTAL)
    results: list[dict] = []
    for item in configs:
        holdout = item["holdout"]
        calibration = item["calibration"]
        all_tie_free = all(_is_tie_free(x) for x in holdout)
        translated = translate_config(
            item["config"],
            calibration,
            holdout,
            tolerance=TOLERANCE,
        )
        record = {
            "id": item["id"],
            "vocab_size": int(item["vocab_size"]),
            **translated,
            "calibration_probes": len(calibration),
            "holdout_all_tie_free": bool(all_tie_free),
        }
        results.append(record)

    holdout_cases = sum(int(r["holdout_cases"]) for r in results)
    verified_configs = sum(
        1
        for r in results
        if r["verified"] is True
        and r["holdout_cases"] == HOLDOUT_PER_CONFIG
        and r["holdout_all_tie_free"] is True
        and len(r["holdout_tvs"]) == HOLDOUT_PER_CONFIG
        and max(r["holdout_tvs"]) <= TOLERANCE
    )
    max_holdout_tv = max((float(r["max_tv"]) for r in results), default=float("inf"))
    report = {
        "schema": "samplerbridge.translation/v1",
        "criterion": "S4",
        "configs_total": len(results),
        "holdout_per_config": HOLDOUT_PER_CONFIG,
        "holdout_cases": holdout_cases,
        "verified_configs": verified_configs,
        "tolerance": TOLERANCE,
        "max_holdout_tv": max_holdout_tv,
        "all_configs_have_32_tie_free_holdouts": all(
            r["holdout_cases"] == HOLDOUT_PER_CONFIG and r["holdout_all_tie_free"]
            for r in results
        ),
        "runtime_versions": runtime_versions(),
        "results": results,
    }
    path = write_report("translation.json", report)
    print(
        json.dumps(
            {
                "configs_total": report["configs_total"],
                "holdout_cases": report["holdout_cases"],
                "verified_configs": report["verified_configs"],
                "max_holdout_tv": report["max_holdout_tv"],
            },
            sort_keys=True,
        )
    )
    print(f"wrote {path}")
    ok = (
        report["configs_total"] == CONFIGS_TOTAL
        and report["holdout_cases"] == CONFIGS_TOTAL * HOLDOUT_PER_CONFIG
        and report["verified_configs"] >= 95
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
