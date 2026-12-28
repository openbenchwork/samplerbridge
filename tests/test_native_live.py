"""Live tests exercising real Transformers processors and compiled llama.cpp samplers."""

from __future__ import annotations

import numpy as np
import pytest

from samplerbridge.cases import (
    generate_translation_configs,
    make_logits,
    make_tie_logits,
    stable_seed,
)
from samplerbridge.config import (
    LLAMA_DEFAULT_ORDER,
    TRANSFORMERS_ORDER,
    SamplerConfig,
)
from samplerbridge.identity import verify_native_identity
from samplerbridge.metrics import max_abs_error, tv_distance, validate_distribution
from samplerbridge.native import llama_probs, transformers_probs
from samplerbridge.reference import reference_probs
from samplerbridge.translation import classify_case, translate_config

pytestmark = pytest.mark.live


def test_native_identity_checks_pass() -> None:
    report = verify_native_identity()
    assert report["all_checks_passed"] is True
    assert report["transformers"]["all_checks_passed"] is True
    assert report["llama_cpp"]["build_metadata_consistent"] is True
    assert report["llama_cpp"]["commit"] == "7b923e60af99239b876f33c192b736623ab573cf"
    assert report["llama_cpp"]["llama_version"].startswith("1.2.0")


def test_native_implementations_match_independent_reference() -> None:
    logits = make_logits("normal", 24, 20261228)
    cfg = SamplerConfig(temperature=0.7, top_k=5, top_p=0.85, min_p=0.05, min_keep=1)
    order = ("temperature", "top_p", "min_p", "top_k")
    tf = transformers_probs(logits, cfg, order)
    ll, selected = llama_probs(logits, cfg, order)
    validate_distribution(tf)
    validate_distribution(ll)
    assert 0 <= selected < logits.size
    ref_tf = reference_probs(logits, cfg, order, "transformers")
    ref_ll = reference_probs(logits, cfg, order, "llama")
    assert max_abs_error(ref_tf, tf) <= 1e-5
    assert max_abs_error(ref_ll, ll) <= 1e-5


def test_three_disagreement_mechanisms_exist() -> None:
    # temperature/top-p order
    logits_tp = make_logits("normal", 8, stable_seed("probe-tp", 0))
    cfg_tp = SamplerConfig(temperature=0.5, top_k=0, top_p=0.5, min_p=0.0)
    tv_tp = tv_distance(
        transformers_probs(logits_tp, cfg_tp, TRANSFORMERS_ORDER),
        llama_probs(logits_tp, cfg_tp, LLAMA_DEFAULT_ORDER)[0],
    )
    assert tv_tp >= 0.05

    # temperature/min-p order
    logits_tm = make_logits("heavy_tailed", 32, stable_seed("probe-tm", 9))
    cfg_tm = SamplerConfig(temperature=2.0, top_k=0, top_p=1.0, min_p=0.1)
    tv_tm = tv_distance(
        transformers_probs(logits_tm, cfg_tm, TRANSFORMERS_ORDER),
        llama_probs(logits_tm, cfg_tm, LLAMA_DEFAULT_ORDER)[0],
    )
    assert tv_tm >= 0.05

    # top-k boundary tie
    logits_tie, meta = make_tie_logits(8, 2, 2, stable_seed("probe-tie", 0), tie_level=0.5)
    cfg_tie = SamplerConfig(temperature=1.0, top_k=meta["top_k"], top_p=1.0, min_p=0.0)
    tf_tie = transformers_probs(logits_tie, cfg_tie, TRANSFORMERS_ORDER)
    ll_tie, _ = llama_probs(logits_tie, cfg_tie, LLAMA_DEFAULT_ORDER)
    assert tv_distance(tf_tie, ll_tie) >= 0.05
    assert int(np.count_nonzero(tf_tie > 0)) > int(np.count_nonzero(ll_tie > 0))


def test_translate_config_verifies_held_out_logits() -> None:
    item = generate_translation_configs(count=1)[0]
    result = translate_config(
        item["config"], item["calibration"], item["holdout"], tolerance=1e-5
    )
    assert result["verified"] is True
    assert result["holdout_cases"] == 32
    assert result["max_tv"] <= 1e-5
    assert result["selected_order_label"] in result["order_labels"]
    assert result["settings"]["samplers"]


def test_limitation_tie_case_detected_non_equivalent() -> None:
    logits, meta = make_tie_logits(8, 3, 2, stable_seed("limitation-unit"), tie_level=0.55)
    case = {
        "id": "unit-tie",
        "kind": "tie",
        "description": "tie at top-k boundary",
        "spec": {
            "temperature": 1.0,
            "top_k": meta["top_k"],
            "top_p": 1.0,
            "min_p": 0.0,
            "min_keep": 1,
        },
        "logits": logits,
    }
    result = classify_case(case, tolerance=1e-5)
    assert result["detected_non_equivalent"] is True
    assert result["equivalent"] is False
    assert result["claimed_exact"] is False
    assert result["evidence"]["tv_distance"] > 1e-5
