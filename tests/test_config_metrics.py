"""Offline tests for config validation, metrics, case generators and references."""

from __future__ import annotations

import numpy as np
import pytest

from samplerbridge.cases import (
    ALL_ORDERS,
    PAIR_VOCAB_SIZES,
    generate_reference_controls,
    generate_translation_configs,
    iter_native_pairs,
    make_limitation_cases,
    make_logits,
    make_tie_logits,
)
from samplerbridge.config import (
    LLAMA_DEFAULT_ORDER,
    TRANSFORMERS_ORDER,
    SamplerConfig,
    active_components,
    llama_order_codes,
    llama_server_settings,
    order_from_codes,
    unsupported_policy_reasons,
    validate_order,
)
from samplerbridge.metrics import (
    max_abs_error,
    support_diff,
    support_set,
    tv_distance,
    validate_distribution,
)
from samplerbridge.reference import control_margin, reference_probs
from samplerbridge.translation import classify_case, order_label


def test_config_validation_and_helpers() -> None:
    cfg = SamplerConfig(temperature=0.7, top_k=3, top_p=0.9, min_p=0.1, min_keep=2)
    assert cfg.to_dict() == {
        "temperature": 0.7,
        "top_k": 3,
        "top_p": 0.9,
        "min_p": 0.1,
        "min_keep": 2,
    }
    assert SamplerConfig.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(ValueError):
        SamplerConfig(temperature=0.0)
    with pytest.raises(ValueError):
        SamplerConfig(temperature=float("nan"))
    with pytest.raises(ValueError):
        SamplerConfig(top_k=-1)
    with pytest.raises(ValueError):
        SamplerConfig(top_p=1.5)
    with pytest.raises(ValueError):
        SamplerConfig(min_p=-0.1)
    with pytest.raises(ValueError):
        SamplerConfig(min_keep=0)
    with pytest.raises(ValueError):
        validate_order(("temperature", "temperature"))
    with pytest.raises(ValueError):
        validate_order(("temperature", "bogus"))
    assert order_from_codes(llama_order_codes(LLAMA_DEFAULT_ORDER)) == LLAMA_DEFAULT_ORDER
    assert active_components(cfg, ALL_ORDERS[0]) == ALL_ORDERS[0]
    assert set(active_components(SamplerConfig(), TRANSFORMERS_ORDER)) == set()
    settings = llama_server_settings(cfg, ("top_p", "temperature"))
    assert settings["sampler_sequence"] == "top_p;temperature"
    assert settings["min_p"] == 0.1


def test_unsupported_policy_reasons() -> None:
    assert unsupported_policy_reasons({"temperature": 0.8, "top_k": 5}) == []
    reasons = unsupported_policy_reasons(
        {
            "temperature": 0.0,
            "transformers_processors": ["typical_p"],
            "llama_samplers": ["xtc"],
            "extra": 1,
        }
    )
    assert any("unsupported_policy_key:extra" in r for r in reasons)
    assert any("transformers_processor_outside_core:typical_p" in r for r in reasons)
    assert any("llama_sampler_outside_core:xtc" in r for r in reasons)
    assert any("nonpositive" in r for r in reasons)


def test_metrics_and_distribution_validation() -> None:
    p = np.array([0.5, 0.3, 0.2])
    q = np.array([0.4, 0.3, 0.3])
    assert tv_distance(p, q) == pytest.approx(0.1)
    assert max_abs_error(p, q) == pytest.approx(0.1)
    assert support_set(p, eps=1e-6) == {0, 1, 2}
    assert support_diff(p, np.array([0.5, 0.5, 0.0]))["transformers_only"] == [2]
    validate_distribution(p)
    with pytest.raises(ValueError):
        validate_distribution(np.array([0.6, 0.6, 0.0]))
    with pytest.raises(ValueError):
        validate_distribution(np.array([0.5, float("nan"), 0.5]))
    with pytest.raises(ValueError):
        tv_distance(p, q[:2])


def test_case_generators_are_deterministic_and_cover_dimensions() -> None:
    pairs = list(iter_native_pairs(60))
    assert len(pairs) == 60
    assert {p["vocab_size"] for p in pairs} == set(PAIR_VOCAB_SIZES)
    first = next(iter_native_pairs(1))
    second = next(iter_native_pairs(1))
    assert np.array_equal(first["logits"], second["logits"])
    assert first["config"] == second["config"]

    tie_logits, meta = make_tie_logits(8, 3, 3, 1234, tie_level=0.5)
    assert meta["tie_count"] == 3
    assert int(np.sum(tie_logits == np.float32(0.5))) == 3

    controls = generate_reference_controls("transformers", count=5)
    assert len(controls) == 5
    assert all(c["margin"] >= 1e-3 for c in controls)
    margin = control_margin(
        controls[0]["logits"],
        controls[0]["config"],
        controls[0]["order"],
        "transformers",
    )
    assert margin >= 1e-3

    translation = generate_translation_configs(count=2)
    assert len(translation) == 2
    assert all(len(item["holdout"]) == 32 for item in translation)
    assert all(len(item["calibration"]) == 4 for item in translation)

    limitations = make_limitation_cases()
    assert len(limitations) == 40
    assert sum(1 for c in limitations if c["kind"] == "tie") == 20
    assert sum(1 for c in limitations if c["kind"] == "unsupported_policy") == 20
    assert order_label(TRANSFORMERS_ORDER) == "TKPM"
    assert order_label(LLAMA_DEFAULT_ORDER) == "KPMT"


def test_reference_probs_known_value() -> None:
    logits = np.array([0.0, 0.0, 0.0, -100.0], dtype=np.float32)
    cfg = SamplerConfig(temperature=1.0, top_k=0, top_p=1.0, min_p=0.0)
    probs = reference_probs(logits, cfg, TRANSFORMERS_ORDER, "transformers")
    assert probs.sum() == pytest.approx(1.0)
    assert probs[0] == pytest.approx(probs[1])
    assert probs[3] == pytest.approx(0.0, abs=1e-8)
    logits_peaked = make_logits("peaked", 16, 42)
    cfg2 = SamplerConfig(temperature=0.8, top_k=5, top_p=0.9, min_p=0.05)
    p_tf = reference_probs(logits_peaked, cfg2, TRANSFORMERS_ORDER, "transformers")
    p_ll = reference_probs(logits_peaked, cfg2, ALL_ORDERS[0], "llama")
    assert p_tf.shape == (16,)
    assert p_ll.shape == (16,)


def test_unsupported_limitation_case_detected_without_native() -> None:
    case = {
        "id": "unit-unsupported",
        "kind": "unsupported_policy",
        "spec": {"temperature": 0.8, "typical_p": 0.5, "transformers_processors": ["typical_p"]},
        "logits": make_logits("normal", 8, 1),
    }
    result = classify_case(case)
    assert result["detected_non_equivalent"] is True
    assert result["equivalent"] is False
    assert result["claimed_exact"] is False
    assert result["reason"].startswith("unsupported_policy_key:")
