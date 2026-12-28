"""Offline tests for checked-in evidence and pre-registered gate evaluation."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
EVIDENCE = [
    "native.json",
    "mechanisms.json",
    "reference.json",
    "translation.json",
    "limitations.json",
    "native_identity.json",
]


def _load_gate_module() -> ModuleType:
    path = ROOT / "experiments" / "check_gate.py"
    spec = importlib.util.spec_from_file_location("samplerbridge_check_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _copy_reports(tmp_path: Path) -> None:
    tmp_path.mkdir(parents=True, exist_ok=True)
    for name in EVIDENCE + ["gate.json"]:
        shutil.copy2(REPORTS / name, tmp_path / name)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_gate_fresh_and_passed() -> None:
    module = _load_gate_module()
    gate = module.build_gate()
    stored_text = (REPORTS / "gate.json").read_text(encoding="utf-8")
    assert module.render_gate(gate) == stored_text
    assert gate["gate_passed"] is True
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is False
    assert all(c["passed"] for c in gate["criteria"])
    assert all(not k["triggered"] for k in gate["kill_criteria"])
    assert module.main(["--check"]) == 0


def test_reports_are_present_and_path_free() -> None:
    for name in EVIDENCE + ["gate.json"]:
        path = REPORTS / name
        assert path.is_file(), name
        text = path.read_text(encoding="utf-8")
        assert "/home/" not in text
        assert "/tmp/" not in text
        assert 0 < len(text)


def test_tampered_s1_fails_native_criterion(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    native = _read(tmp_path / "native.json")
    native["pairs"] = 2399
    native["native_execution_failures"] = 1
    _write(tmp_path / "native.json", native)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    assert crit["S1"]["passed"] is False


def test_tampered_mechanisms_fail_s2_and_trigger_k1(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    mechanisms = _read(tmp_path / "mechanisms.json")
    for mech in mechanisms["mechanisms"]:
        if mech["name"] == "top_k_tie_breaking":
            mech["witnesses"] = mech["witnesses"][:19]
            mech["witness_count"] = 19
    _write(tmp_path / "mechanisms.json", mechanisms)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert crit["S2"]["passed"] is False
    assert kills["K1"]["triggered"] is True


def test_tampered_reference_fails_s3(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    reference = _read(tmp_path / "reference.json")
    reference["results"][0]["max_abs_error"] = 1e-3
    reference["results"][0]["passed"] = False
    _write(tmp_path / "reference.json", reference)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    assert crit["S3"]["passed"] is False


def test_tampered_translation_fails_s4_and_k2(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    translation = _read(tmp_path / "translation.json")
    for row in translation["results"][:10]:
        row["holdout_tvs"][-1] = 1.0
        row["max_tv"] = 1.0
        row["verified"] = False
    translation["verified_configs"] = 90
    _write(tmp_path / "translation.json", translation)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert crit["S4"]["passed"] is False
    assert kills["K2"]["triggered"] is True


def test_tampered_limitations_fail_s5_and_trigger_k3(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    limitations = _read(tmp_path / "limitations.json")
    limitations["results"][0]["claimed_exact"] = True
    limitations["results"][0]["equivalent"] = True
    _write(tmp_path / "limitations.json", limitations)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert crit["S5"]["passed"] is False
    assert kills["K3"]["triggered"] is True


def test_tampered_native_identity_triggers_k4(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    identity = _read(tmp_path / "native_identity.json")
    identity["all_checks_passed"] = False
    identity["llama_checks"][0]["passed"] = False
    _write(tmp_path / "native_identity.json", identity)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert kills["K4"]["triggered"] is True


def test_missing_reports_fail_closed(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    assert gate["kill_triggered"] is True
    assert all(not c["passed"] for c in gate["criteria"])
