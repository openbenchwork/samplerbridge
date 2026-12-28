#!/usr/bin/env python3
"""S1: execute 2,400 synthetic pairs through both real sampler implementations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from common import runtime_versions, write_report  # noqa: E402
from samplerbridge.cases import PAIR_VOCAB_SIZES, iter_native_pairs  # noqa: E402
from samplerbridge.config import LLAMA_DEFAULT_ORDER, TRANSFORMERS_ORDER  # noqa: E402
from samplerbridge.metrics import tv_distance, validate_distribution  # noqa: E402
from samplerbridge.native import llama_probs, llama_version, transformers_probs  # noqa: E402

TOTAL_PAIRS = 2400


def main() -> int:
    results: list[dict] = []
    vocab_sizes: set[int] = set()
    failures = 0
    tf_failures = 0
    llama_failures = 0
    completed = 0

    for pair in iter_native_pairs(TOTAL_PAIRS):
        vocab_size = int(pair["vocab_size"])
        vocab_sizes.add(vocab_size)
        cfg = pair["config"]
        logits = pair["logits"]
        record: dict = {
            "id": pair["id"],
            "vocab_size": vocab_size,
            "logit_kind": pair["kind"],
            "seed": int(pair["seed"]),
            "config": cfg.to_dict(),
            "transformers_ok": False,
            "llama_ok": False,
            "transformers_error": None,
            "llama_error": None,
        }
        tf_probs = None
        llama_p = None
        selected = None
        try:
            tf_probs = transformers_probs(logits, cfg, TRANSFORMERS_ORDER)
            validate_distribution(tf_probs, "transformers_probs")
            record["transformers_ok"] = True
        except Exception as exc:  # noqa: BLE001 - recorded as native failure
            tf_failures += 1
            record["transformers_error"] = f"{type(exc).__name__}: {exc}"
        try:
            llama_p, selected = llama_probs(logits, cfg, LLAMA_DEFAULT_ORDER)
            validate_distribution(llama_p, "llama_probs")
            record["llama_ok"] = True
        except Exception as exc:  # noqa: BLE001 - recorded as native failure
            llama_failures += 1
            record["llama_error"] = f"{type(exc).__name__}: {exc}"

        if record["transformers_ok"] and record["llama_ok"]:
            assert tf_probs is not None and llama_p is not None
            completed += 1
            record.update(
                {
                    "tv_distance": float(tv_distance(tf_probs, llama_p)),
                    "transformers_sum": float(tf_probs.sum()),
                    "llama_sum": float(llama_p.sum()),
                    "transformers_support_size": int(np.count_nonzero(tf_probs > 0)),
                    "llama_support_size": int(np.count_nonzero(llama_p > 0)),
                    "llama_selected": int(selected) if selected is not None else None,
                }
            )
        else:
            failures += 1
        results.append(record)

    observed_vocab = sorted(vocab_sizes)
    expected_vocab = sorted(PAIR_VOCAB_SIZES)
    report = {
        "schema": "samplerbridge.native/v1",
        "criterion": "S1",
        "pairs": len(results),
        "completed_pairs": completed,
        "native_execution_failures": failures,
        "transformers_execution_failures": tf_failures,
        "llama_execution_failures": llama_failures,
        "vocab_sizes": observed_vocab,
        "expected_vocab_sizes": expected_vocab,
        "missing_vocab_sizes": sorted(set(expected_vocab) - set(observed_vocab)),
        "min_vocab_size": min(observed_vocab) if observed_vocab else None,
        "max_vocab_size": max(observed_vocab) if observed_vocab else None,
        "transformers_order": list(TRANSFORMERS_ORDER),
        "llama_order": list(LLAMA_DEFAULT_ORDER),
        "runtime_versions": runtime_versions(),
        "llama_version": llama_version(),
        "results": results,
    }
    path = write_report("native.json", report)
    print(
        json.dumps(
            {
                "pairs": report["pairs"],
                "completed_pairs": completed,
                "native_execution_failures": failures,
                "min_vocab_size": report["min_vocab_size"],
                "max_vocab_size": report["max_vocab_size"],
            },
            sort_keys=True,
        )
    )
    print(f"wrote {path}")
    ok = (
        report["pairs"] == TOTAL_PAIRS
        and completed == TOTAL_PAIRS
        and failures == 0
        and report["min_vocab_size"] == 3
        and report["max_vocab_size"] == 4096
        and not report["missing_vocab_sizes"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
