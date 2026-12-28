"""Shared helpers for deterministic SamplerBridge evidence reports."""

from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_ROOT / "reports"


def runtime_versions() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "numpy": version("numpy"),
        "torch": version("torch"),
        "transformers": version("transformers"),
    }


def write_report(name: str, payload: dict) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / name
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
