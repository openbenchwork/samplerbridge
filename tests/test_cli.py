"""CLI tests: offline version/error paths and live native compare/translate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from samplerbridge.cases import generate_translation_configs
from samplerbridge.cli import main

ROOT = Path(__file__).resolve().parent.parent


def test_cli_version_and_module_entry(capsys) -> None:
    assert main(["version"]) == 0
    assert capsys.readouterr().out.strip() == "0.1.0"


def test_cli_rejects_bad_input_before_native(capsys, tmp_path: Path) -> None:
    assert main(["compare", "--input", str(tmp_path / "missing.json")]) == 2
    assert "error:" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert main(["compare", "--input", str(bad)]) == 2
    assert "invalid JSON" in capsys.readouterr().err
    bad_config = tmp_path / "bad_config.json"
    bad_config.write_text(
        json.dumps({"logits": [1.0, 2.0], "config": {"temperature": 0.0}}),
        encoding="utf-8",
    )
    assert main(["compare", "--input", str(bad_config)]) == 2
    assert "invalid config" in capsys.readouterr().err
    bad_logits = tmp_path / "bad_logits.json"
    bad_logits.write_text(json.dumps({"logits": [1.0, "x"]}), encoding="utf-8")
    assert main(["compare", "--input", str(bad_logits)]) == 2
    assert "logits" in capsys.readouterr().err


@pytest.mark.live
def test_cli_compare_json_and_text(capsys, tmp_path: Path) -> None:
    path = tmp_path / "compare.json"
    path.write_text(
        json.dumps(
            {
                "logits": [2.1, 1.4, 0.7, 0.2, -0.4, -1.2],
                "config": {"temperature": 0.6, "top_p": 0.55},
            }
        ),
        encoding="utf-8",
    )
    assert main(["compare", "--input", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["transformers_probs"]) == 6
    assert len(payload["llama_probs"]) == 6
    assert sum(payload["transformers_probs"]) == pytest.approx(1.0, abs=1e-4)
    assert sum(payload["llama_probs"]) == pytest.approx(1.0, abs=1e-4)
    assert payload["tv_distance"] >= 0.0
    assert payload["support_diff"]["symmetric_difference"] >= 0

    assert main(["compare", "--input", str(path)]) == 0
    text = capsys.readouterr().out
    assert "tv_distance:" in text
    assert "transformers_probs:" in text


@pytest.mark.live
def test_cli_translate_json(capsys, tmp_path: Path) -> None:
    item = generate_translation_configs(count=1)[0]
    payload = {
        "config": item["config"].to_dict(),
        "calibration_probes": [x.tolist() for x in item["calibration"]],
        "holdout_logits": [x.tolist() for x in item["holdout"]],
    }
    path = tmp_path / "translate.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert main(["translate", "--input", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["verified"] is True
    assert result["holdout_cases"] == 32
    assert len(result["selected_order"]) == 4
    assert result["max_tv"] <= 1e-5


@pytest.mark.live
def test_cli_identity_reports_checks(capsys) -> None:
    assert main(["identity"]) == 0
    out = capsys.readouterr().out
    assert "all_checks_passed: True" in out
    assert "transformers: 4.57.1" in out
    assert "llama.cpp:" in out
