#!/usr/bin/env python3
"""S5: detect all 40 non-equivalent tie or unsupported-policy cases."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from common import runtime_versions, write_report  # noqa: E402
from samplerbridge.cases import make_limitation_cases  # noqa: E402
from samplerbridge.translation import classify_case  # noqa: E402

EXPECTED_CASES = 40
TOLERANCE = 1e-5


def main() -> int:
    cases = make_limitation_cases()
    results = [classify_case(case, tolerance=TOLERANCE) for case in cases]
    by_kind: dict[str, dict] = {}
    for result in results:
        kind = str(result.get("kind"))
        bucket = by_kind.setdefault(kind, {"cases": 0, "detected_non_equivalent": 0})
        bucket["cases"] += 1
        if (
            result.get("detected_non_equivalent") is True
            and result.get("equivalent") is False
            and result.get("claimed_exact") is False
        ):
            bucket["detected_non_equivalent"] += 1
    detected = sum(bucket["detected_non_equivalent"] for bucket in by_kind.values())
    claimed = sum(
        1
        for r in results
        if r.get("claimed_exact") is True or r.get("equivalent") is True
    )
    report = {
        "schema": "samplerbridge.limitations/v1",
        "criterion": "S5",
        "cases": len(results),
        "expected_cases": EXPECTED_CASES,
        "tolerance": TOLERANCE,
        "detected_non_equivalent": detected,
        "incorrectly_claimed_equivalence": claimed,
        "all_detected": bool(detected == len(results) and claimed == 0),
        "by_kind": by_kind,
        "runtime_versions": runtime_versions(),
        "results": results,
    }
    path = write_report("limitations.json", report)
    print(
        json.dumps(
            {
                "cases": report["cases"],
                "detected_non_equivalent": detected,
                "incorrectly_claimed_equivalence": claimed,
                "by_kind": by_kind,
            },
            sort_keys=True,
        )
    )
    print(f"wrote {path}")
    ok = (
        report["cases"] == EXPECTED_CASES
        and detected == EXPECTED_CASES
        and claimed == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
