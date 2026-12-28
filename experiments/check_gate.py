#!/usr/bin/env python3
"""Evaluate the pre-registered SamplerBridge gate from checked-in reports.

Usage:
  uv run python experiments/check_gate.py            # write reports/gate.json
  uv run python experiments/check_gate.py --check    # verify freshness + pass

All observed values are computed from the checked-in evidence reports produced by
real native runs. No expected success value is hardcoded into the reports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_ROOT / "reports"
EVIDENCE_FILES = [
    "native.json",
    "mechanisms.json",
    "reference.json",
    "translation.json",
    "limitations.json",
    "native_identity.json",
]
TV_THRESHOLD = 0.05
REFERENCE_TOLERANCE = 1e-5
TRANSLATION_TOLERANCE = 1e-5
REQUIRED_MECHANISMS = (
    "temperature_top_p_order",
    "temperature_min_p_order",
    "top_k_tie_breaking",
)


def _load(name: str) -> dict[str, Any] | None:
    path = REPORTS / name
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _evaluate_native(native: dict[str, Any] | None) -> tuple[bool, dict[str, Any]]:
    if native is None:
        return False, {"missing": "reports/native.json"}
    pairs = native.get("pairs")
    completed = native.get("completed_pairs")
    failures = native.get("native_execution_failures")
    vocab_sizes = native.get("vocab_sizes")
    missing_vocab = native.get("missing_vocab_sizes")
    min_vocab = native.get("min_vocab_size")
    max_vocab = native.get("max_vocab_size")
    observed = {
        "pairs": pairs,
        "completed_pairs": completed,
        "native_execution_failures": failures,
        "transformers_execution_failures": native.get("transformers_execution_failures"),
        "llama_execution_failures": native.get("llama_execution_failures"),
        "min_vocab_size": min_vocab,
        "max_vocab_size": max_vocab,
        "vocab_sizes": vocab_sizes,
        "missing_vocab_sizes": missing_vocab,
    }
    passed = (
        pairs == 2400
        and completed == 2400
        and failures == 0
        and min_vocab == 3
        and max_vocab == 4096
        and isinstance(vocab_sizes, list)
        and 3 in vocab_sizes
        and 4096 in vocab_sizes
        and missing_vocab == []
    )
    return bool(passed), observed


def _evaluate_mechanisms(
    mechanisms: dict[str, Any] | None,
) -> tuple[bool, dict[str, Any], int]:
    if mechanisms is None:
        return False, {"missing": "reports/mechanisms.json"}, 0
    entries = mechanisms.get("mechanisms")
    if not isinstance(entries, list):
        return False, {"invalid": "mechanisms is not a list"}, 0
    by_name = {
        entry.get("name"): entry
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("name"), str)
    }
    per_mechanism: dict[str, Any] = {}
    qualifying = 0
    for name in REQUIRED_MECHANISMS:
        entry = by_name.get(name)
        witnesses = entry.get("witnesses") if isinstance(entry, dict) else None
        if not isinstance(witnesses, list):
            witnesses = []
        tvs = []
        for witness in witnesses:
            if not isinstance(witness, dict):
                continue
            tv = _number(witness.get("tv_distance"))
            if tv is not None:
                tvs.append(tv)
        witnesses_ge = sum(1 for tv in tvs if tv >= TV_THRESHOLD)
        present = entry is not None
        if present and witnesses_ge >= 20:
            qualifying += 1
        per_mechanism[name] = {
            "present": present,
            "witness_count": len(witnesses),
            "witnesses_tv_ge_0_05": witnesses_ge,
            "min_tv": min(tvs) if tvs else None,
            "max_tv": max(tvs) if tvs else None,
            "qualifies": bool(present and witnesses_ge >= 20),
        }
    observed = {
        "mechanism_count": mechanisms.get("mechanism_count"),
        "required_mechanisms": list(REQUIRED_MECHANISMS),
        "qualifying_mechanisms": qualifying,
        "minimum_witness_count": min(
            (entry["witnesses_tv_ge_0_05"] for entry in per_mechanism.values()),
            default=0,
        ),
        "total_witnesses": sum(
            entry["witness_count"] for entry in per_mechanism.values()
        ),
        "witness_threshold": TV_THRESHOLD,
        "per_mechanism": per_mechanism,
    }
    passed = (
        mechanisms.get("mechanism_count", 0) >= 3
        and len(by_name) >= 3
        and qualifying >= 3
        and all(per_mechanism[name]["qualifies"] for name in REQUIRED_MECHANISMS)
    )
    return bool(passed), observed, qualifying


def _evaluate_reference(
    reference: dict[str, Any] | None,
) -> tuple[bool, dict[str, Any]]:
    if reference is None:
        return False, {"missing": "reports/reference.json"}
    results = reference.get("results")
    if not isinstance(results, list):
        results = []
    cases = [r for r in results if isinstance(r, dict)]
    computed_passed = sum(1 for r in cases if r.get("passed") is True)
    errors = [_number(r.get("max_abs_error")) for r in cases]
    finite_errors = [e for e in errors if e is not None]
    computed_max_error = max(finite_errors) if len(finite_errors) == len(cases) and cases else None
    runtime_summary = reference.get("runtimes")
    runtime_ok = False
    if isinstance(runtime_summary, dict):
        runtime_ok = all(
            isinstance(runtime_summary.get(rt), dict)
            and runtime_summary[rt].get("controls") == 300
            and runtime_summary[rt].get("passed") == 300
            for rt in ("transformers", "llama")
        )
    observed = {
        "total_controls": reference.get("total_controls"),
        "passed": reference.get("passed"),
        "max_error": reference.get("max_error"),
        "computed_passed": computed_passed,
        "computed_max_error": computed_max_error,
        "result_rows": len(cases),
        "runtimes": runtime_summary,
    }
    passed = (
        reference.get("total_controls") == 600
        and len(cases) == 600
        and reference.get("passed") == 600
        and computed_passed == 600
        and runtime_ok
        and computed_max_error is not None
        and computed_max_error <= REFERENCE_TOLERANCE
        and reference.get("max_error") is not None
        and float(reference["max_error"]) <= REFERENCE_TOLERANCE
    )
    return bool(passed), observed


def _evaluate_translation(
    translation: dict[str, Any] | None,
) -> tuple[bool, dict[str, Any]]:
    if translation is None:
        return False, {"missing": "reports/translation.json"}
    results = translation.get("results")
    if not isinstance(results, list):
        results = []
    cases = [r for r in results if isinstance(r, dict)]
    computed_holdout = 0
    computed_verified = 0
    all_tie_free = True
    max_holdout_tv = None
    for row in cases:
        tvs = row.get("holdout_tvs")
        if not isinstance(tvs, list):
            tvs = []
        numeric_tvs = [_number(tv) for tv in tvs]
        valid_tvs = [tv for tv in numeric_tvs if tv is not None]
        count = len(valid_tvs)
        if row.get("holdout_cases") == 32:
            computed_holdout += 32
        else:
            computed_holdout += int(row.get("holdout_cases") or 0)
        if count:
            row_max = max(valid_tvs)
            max_holdout_tv = (
                row_max if max_holdout_tv is None else max(max_holdout_tv, row_max)
            )
        else:
            row_max = None
        tie_free = row.get("holdout_all_tie_free") is True
        all_tie_free = all_tie_free and tie_free
        if (
            row.get("holdout_cases") == 32
            and count == 32
            and tie_free
            and row_max is not None
            and row_max <= TRANSLATION_TOLERANCE
            and row.get("verified") is True
        ):
            computed_verified += 1
    tolerance = _number(translation.get("tolerance"))
    observed = {
        "configs_total": translation.get("configs_total"),
        "result_rows": len(cases),
        "holdout_cases": translation.get("holdout_cases"),
        "computed_holdout_cases": computed_holdout,
        "verified_configs": translation.get("verified_configs"),
        "computed_verified_configs": computed_verified,
        "tolerance": tolerance,
        "max_holdout_tv": max_holdout_tv,
        "all_holdout_tie_free": all_tie_free,
    }
    passed = (
        translation.get("configs_total") == 100
        and len(cases) == 100
        and computed_holdout == 3200
        and translation.get("holdout_cases") == 3200
        and computed_verified >= 95
        and translation.get("verified_configs") == computed_verified
        and tolerance is not None
        and tolerance <= TRANSLATION_TOLERANCE
        and all_tie_free
        and max_holdout_tv is not None
        and max_holdout_tv <= TRANSLATION_TOLERANCE
    )
    return bool(passed), observed


def _evaluate_limitations(
    limitations: dict[str, Any] | None,
) -> tuple[bool, dict[str, Any], int]:
    if limitations is None:
        return False, {"missing": "reports/limitations.json"}, 0
    results = limitations.get("results")
    if not isinstance(results, list):
        results = []
    cases = [r for r in results if isinstance(r, dict)]
    claimed = sum(
        1
        for r in cases
        if r.get("claimed_exact") is True or r.get("equivalent") is True
    )
    detected = sum(
        1
        for r in cases
        if r.get("detected_non_equivalent") is True
        and r.get("equivalent") is False
        and r.get("claimed_exact") is False
    )
    observed = {
        "cases": limitations.get("cases"),
        "result_rows": len(cases),
        "detected_non_equivalent": limitations.get("detected_non_equivalent"),
        "computed_detected_non_equivalent": detected,
        "incorrectly_claimed_equivalence": limitations.get(
            "incorrectly_claimed_equivalence"
        ),
        "computed_incorrectly_claimed_equivalence": claimed,
        "by_kind": limitations.get("by_kind"),
    }
    passed = (
        limitations.get("cases") == 40
        and len(cases) == 40
        and limitations.get("detected_non_equivalent") == 40
        and detected == 40
        and limitations.get("incorrectly_claimed_equivalence") == 0
        and claimed == 0
    )
    return bool(passed), observed, claimed


def _evaluate_identity(
    identity: dict[str, Any] | None,
) -> tuple[bool, dict[str, Any]]:
    if identity is None:
        return False, {"missing": "reports/native_identity.json"}
    transformers = identity.get("transformers")
    if not isinstance(transformers, dict):
        transformers = {}
    tf_checks = transformers.get("checks")
    if not isinstance(tf_checks, list):
        tf_checks = []
    llama_checks = identity.get("llama_checks")
    if not isinstance(llama_checks, list):
        llama_checks = []
    all_checks = [c for c in tf_checks + llama_checks if isinstance(c, dict)]
    checks_passed = bool(all_checks) and all(c.get("passed") is True for c in all_checks)
    llama_cpp = identity.get("llama_cpp")
    if not isinstance(llama_cpp, dict):
        llama_cpp = {}
    transformers_ok = bool(
        transformers.get("all_checks_passed") is True
        and isinstance(transformers.get("processors"), list)
        and len(transformers["processors"]) == 4
        and all(
            isinstance(p, dict) and p.get("identity_ok") is True
            for p in transformers["processors"]
        )
    )
    llama_ok = bool(
        llama_cpp.get("build_metadata_consistent") is True
        and llama_cpp.get("tag") == "v1.2.0"
        and llama_cpp.get("commit") == "7b923e60af99239b876f33c192b736623ab573cf"
    )
    observed = {
        "gate_native": identity.get("gate_native"),
        "all_checks_passed": identity.get("all_checks_passed"),
        "transformers_all_checks_passed": transformers.get("all_checks_passed"),
        "transformers_version": transformers.get("version"),
        "torch_version": transformers.get("torch_version"),
        "processors": len(transformers.get("processors") or []),
        "llama_build_metadata_consistent": llama_cpp.get("build_metadata_consistent"),
        "llama_version": llama_cpp.get("llama_version"),
        "llama_commit": llama_cpp.get("commit"),
        "llama_tag": llama_cpp.get("tag"),
        "total_checks": len(all_checks),
        "passed_checks": sum(1 for c in all_checks if c.get("passed") is True),
    }
    passed = bool(
        identity.get("all_checks_passed") is True
        and transformers_ok
        and llama_ok
        and checks_passed
        and len(all_checks) >= 10
    )
    return passed, observed


def build_gate() -> dict[str, Any]:
    native = _load("native.json")
    mechanisms = _load("mechanisms.json")
    reference = _load("reference.json")
    translation = _load("translation.json")
    limitations = _load("limitations.json")
    identity = _load("native_identity.json")

    s1_pass, s1_obs = _evaluate_native(native)
    s2_pass, s2_obs, s2_qualifying = _evaluate_mechanisms(mechanisms)
    s3_pass, s3_obs = _evaluate_reference(reference)
    s4_pass, s4_obs = _evaluate_translation(translation)
    s5_pass, s5_obs, limitation_claims = _evaluate_limitations(limitations)
    identity_ok, identity_obs = _evaluate_identity(identity)

    criteria = [
        {
            "id": "S1",
            "description": (
                "Execute 2,400 synthetic logit/config pairs through both real sampler "
                "implementations (Transformers, llama.cpp), vocab sizes 3-4096"
            ),
            "threshold": "pairs == 2400, native_execution_failures == 0, vocab 3..4096",
            "observed": s1_obs,
            "passed": bool(s1_pass),
        },
        {
            "id": "S2",
            "description": (
                "Reproduce 3 distinct disagreement mechanisms (temperature/top-p order, "
                "temperature/min-p order, top-k ties) with >=20 witnesses each TV>=0.05"
            ),
            "threshold": "mechanisms >= 3, witnesses per mechanism >= 20 at TV >= 0.05",
            "observed": s2_obs,
            "passed": bool(s2_pass),
        },
        {
            "id": "S3",
            "description": (
                "Compare both native implementations to independent numerical references "
                "on 300 unambiguous controls each"
            ),
            "threshold": "passed == 600, max_error <= 1e-5",
            "observed": s3_obs,
            "passed": bool(s3_pass),
        },
        {
            "id": "S4",
            "description": (
                "Translate 100 order-repairable configs and verify TV <= 1e-5 over 32 "
                "held-out tie-free distributions per config"
            ),
            "threshold": "verified_configs >= 95, holdout_cases == 3200",
            "observed": s4_obs,
            "passed": bool(s4_pass),
        },
        {
            "id": "S5",
            "description": (
                "Detect all 40 constructed non-equivalent tie/unsupported-policy cases "
                "without claiming exact translation"
            ),
            "threshold": "cases == 40, incorrectly_claimed_equivalence == 0",
            "observed": s5_obs,
            "passed": bool(s5_pass),
        },
    ]

    k1_triggered = bool(
        mechanisms is None or s2_qualifying < 3 or not s2_pass
    )
    k2_triggered = bool(
        translation is None
        or not isinstance(translation.get("verified_configs"), int)
        or translation.get("verified_configs") < 95
        or not s4_pass
    )
    k3_triggered = bool(limitations is None or limitation_claims > 0)
    k4_triggered = bool(identity is None or not identity_ok)
    kill_criteria = [
        {
            "id": "K1",
            "description": "Fewer than three independently reproducible disagreement mechanisms",
            "observed": {
                "qualifying_mechanisms": s2_qualifying,
                "required": 3,
                "minimum_witnesses_per_mechanism": s2_obs.get("minimum_witness_count")
                if isinstance(s2_obs, dict)
                else None,
            },
            "triggered": k1_triggered,
        },
        {
            "id": "K2",
            "description": "Fewer than 95 verified translations",
            "observed": {
                "verified_configs": (
                    translation.get("verified_configs") if translation else None
                )
            },
            "triggered": k2_triggered,
        },
        {
            "id": "K3",
            "description": "Any false equivalence claim on the limitation set",
            "observed": {
                "incorrectly_claimed_equivalence": limitation_claims,
                "cases": limitations.get("cases") if limitations else None,
            },
            "triggered": k3_triggered,
        },
        {
            "id": "K4",
            "description": (
                "Either native implementation replaced by a handwritten approximation "
                "(gate-native identity check)"
            ),
            "observed": identity_obs,
            "triggered": k4_triggered,
        },
    ]
    all_success_passed = all(c["passed"] for c in criteria)
    kill_triggered = any(k["triggered"] for k in kill_criteria)
    return {
        "schema": "samplerbridge.gate/v1",
        "gate_source": "GATE.md (pre-registered, copied from proposals/batch-10-selected.md)",
        "criteria": criteria,
        "kill_criteria": kill_criteria,
        "all_success_passed": bool(all_success_passed),
        "kill_triggered": bool(kill_triggered),
        "gate_passed": bool(all_success_passed and not kill_triggered),
    }


def render_gate(gate: dict[str, Any]) -> str:
    payload = dict(gate)
    payload["evidence_sha256"] = {
        name: _sha256(REPORTS / name)
        for name in EVIDENCE_FILES
        if (REPORTS / name).is_file()
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    gate = build_gate()
    out = REPORTS / "gate.json"
    text = render_gate(gate)
    if args.check:
        if not out.is_file():
            print("reports/gate.json missing", file=sys.stderr)
            return 1
        if out.read_text(encoding="utf-8") != text:
            print("reports/gate.json is stale relative to reports", file=sys.stderr)
            return 1
        if not gate["gate_passed"]:
            print("gate is fresh but gate_passed=false", file=sys.stderr)
            return 1
        print(json.dumps({"fresh": True, "gate_passed": True}))
        return 0
    REPORTS.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(
        json.dumps(
            {
                "gate_passed": gate["gate_passed"],
                "all_success_passed": gate["all_success_passed"],
                "kill_triggered": gate["kill_triggered"],
            }
        )
    )
    for criterion in gate["criteria"]:
        observed = json.dumps(criterion["observed"], sort_keys=True)
        print(f"  {criterion['id']}: passed={criterion['passed']} observed={observed}")
    for kill in gate["kill_criteria"]:
        observed = json.dumps(kill["observed"], sort_keys=True)
        print(f"  {kill['id']}: triggered={kill['triggered']} observed={observed}")
    return 0 if gate["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
