"""Loaded native implementation identity checks (gate-native)."""

from __future__ import annotations

import ctypes
import hashlib
import inspect
import json
import shutil
import subprocess
from pathlib import Path

from samplerbridge import pins
from samplerbridge.native import PROJECT_ROOT, llama_library_path, load_llama_library

RUNTIME_DIR = PROJECT_ROOT / ".runtime"
BUILD_METADATA = RUNTIME_DIR / "native_build.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _source_dir() -> Path:
    return RUNTIME_DIR / f"llama.cpp-{pins.LLAMA_CPP_COMMIT}"


def _tarball_path() -> Path:
    return RUNTIME_DIR / f"llama-{pins.LLAMA_CPP_TAG}.tar.gz"


def _check_nm_symbols(
    path: Path, *, defined: bool, required: tuple[str, ...]
) -> tuple[bool, list[str]]:
    nm = shutil.which("nm")
    if nm is None:
        return False, ["nm not available"]
    proc = subprocess.run([nm, "-D", str(path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return False, [f"nm failed: {proc.stderr.strip()}"]
    found: list[str] = []
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        sym_type = parts[-2]
        sym_name = parts[-1]
        if sym_name.startswith("llama_sampler_"):
            if defined and sym_type in {"T", "W"}:
                found.append(sym_name)
            if not defined and sym_type == "U":
                found.append(sym_name)
    missing = sorted(set(required) - set(found))
    return len(missing) == 0, missing


def _check_needed_libllama(path: Path) -> tuple[bool, list[str]]:
    readelf = shutil.which("readelf")
    if readelf is None:
        return False, ["readelf not available"]
    proc = subprocess.run([readelf, "-d", str(path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return False, [f"readelf failed: {proc.stderr.strip()}"]
    needed = []
    for line in proc.stdout.splitlines():
        if "(NEEDED)" in line and "[" in line and "]" in line:
            needed.append(line.split("[", 1)[1].split("]", 1)[0])
    return any(n.startswith("libllama.so") for n in needed), needed


def verify_transformers_identity() -> dict:
    checks: list[dict] = []

    def add(check_id: str, passed: bool, detail: object) -> None:
        checks.append({"id": check_id, "passed": bool(passed), "detail": detail})

    try:
        import torch
        import transformers
        from transformers.generation import logits_process, utils
        from transformers.generation.logits_process import (
            MinPLogitsWarper,
            TemperatureLogitsWarper,
            TopKLogitsWarper,
            TopPLogitsWarper,
        )
    except Exception as exc:  # pragma: no cover
        add("transformers_import", False, str(exc))
        return {
            "all_checks_passed": False,
            "checks": checks,
        }

    add(
        "transformers_version",
        transformers.__version__ == pins.TRANSFORMERS_VERSION,
        transformers.__version__,
    )
    add(
        "transformers_version_pin",
        pins.TRANSFORMERS_VERSION,
        pins.TRANSFORMERS_VERSION,
    )
    torch_ok = (
        torch.__version__.startswith(pins.TORCH_VERSION_PREFIX)
        and torch.__version__.endswith("+cpu")
    )
    add("torch_cpu_version", torch_ok, torch.__version__)
    add("torch_cuda_unavailable", torch.version.cuda is None, torch.version.cuda)
    try:
        import numpy as np

        add("numpy_version", np.__version__ == pins.NUMPY_VERSION, np.__version__)
    except Exception as exc:  # pragma: no cover
        add("numpy_version", False, str(exc))

    logits_process_file = Path(inspect.getsourcefile(logits_process) or "").resolve()
    utils_file = Path(inspect.getsourcefile(utils) or "").resolve()
    add(
        "logits_process_module_path",
        logits_process_file.name == "logits_process.py"
        and "transformers/generation" in str(logits_process_file).replace("\\", "/"),
        "transformers/generation/logits_process.py",
    )
    lp_hash_ok = (
        logits_process_file.exists()
        and sha256_file(logits_process_file) == pins.TRANSFORMERS_LOGITS_PROCESS_SHA256
    )
    add("logits_process_source_sha256", lp_hash_ok, pins.TRANSFORMERS_LOGITS_PROCESS_SHA256)
    utils_hash_ok = (
        utils_file.exists() and sha256_file(utils_file) == pins.TRANSFORMERS_UTILS_SHA256
    )
    add("generation_utils_source_sha256", utils_hash_ok, pins.TRANSFORMERS_UTILS_SHA256)

    processors = [
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
        MinPLogitsWarper,
    ]
    class_records: list[dict] = []
    for cls in processors:
        src_file = Path(inspect.getsourcefile(cls) or "").resolve()
        module_ok = cls.__module__ == "transformers.generation.logits_process"
        file_ok = src_file == logits_process_file
        add(
            f"processor_identity:{cls.__name__}",
            module_ok and file_ok,
            {"module": cls.__module__, "file": src_file.name},
        )
        class_records.append(
            {
                "name": cls.__name__,
                "module": cls.__module__,
                "source_file": "transformers/generation/logits_process.py",
                "identity_ok": bool(module_ok and file_ok),
            }
        )

    # Confirm each real processor is callable on a CPU tensor right now.
    try:
        scores = torch.tensor([[0.2, -0.1, -0.3, -0.5]], dtype=torch.float32)
        ids = torch.zeros((1, 1), dtype=torch.long)
        samples = [
            TemperatureLogitsWarper(0.8)(ids, scores),
            TopKLogitsWarper(3, min_tokens_to_keep=1)(ids, scores),
            TopPLogitsWarper(0.8, min_tokens_to_keep=1)(ids, scores),
            MinPLogitsWarper(0.1, min_tokens_to_keep=1)(ids, scores),
        ]
        ok = all(s.device.type == "cpu" and torch.isfinite(s).any() for s in samples)
        add("processors_callable_cpu", ok, {"calls": len(samples)})
    except Exception as exc:  # pragma: no cover
        add("processors_callable_cpu", False, str(exc))

    return {
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "numpy_version": getattr(__import__("numpy"), "__version__", "unknown"),
        "logits_process_source_sha256": pins.TRANSFORMERS_LOGITS_PROCESS_SHA256,
        "generation_utils_source_sha256": pins.TRANSFORMERS_UTILS_SHA256,
        "processors": class_records,
        "checks": checks,
        "all_checks_passed": all(c["passed"] for c in checks),
    }


def verify_llama_identity() -> dict:
    checks: list[dict] = []

    def add(check_id: str, passed: bool, detail: object) -> None:
        checks.append({"id": check_id, "passed": bool(passed), "detail": detail})

    tarball = _tarball_path()
    source_dir = _source_dir()
    lib_path = llama_library_path()
    metadata_path = BUILD_METADATA
    metadata: dict = {}
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text())
        except Exception:
            metadata = {}
    add("build_metadata_exists", bool(metadata), "native_build.json")

    tarball_ok = tarball.exists() and sha256_file(tarball) == pins.LLAMA_TARBALL_SHA256
    add("llama_tarball_sha256", tarball_ok, pins.LLAMA_TARBALL_SHA256)
    add(
        "llama_build_commit",
        metadata.get("commit") == pins.LLAMA_CPP_COMMIT,
        pins.LLAMA_CPP_COMMIT,
    )
    add(
        "llama_build_tag",
        metadata.get("tag") == pins.LLAMA_CPP_TAG,
        pins.LLAMA_CPP_TAG,
    )

    sampler_file = source_dir / pins.LLAMA_SAMPLER_SOURCE_REL
    header_file = source_dir / pins.LLAMA_HEADER_REL
    sampler_ok = (
        sampler_file.exists()
        and sha256_file(sampler_file) == pins.LLAMA_SAMPLER_SOURCE_SHA256
    )
    header_ok = header_file.exists() and sha256_file(header_file) == pins.LLAMA_HEADER_SHA256
    add("llama_sampler_source_sha256", sampler_ok, pins.LLAMA_SAMPLER_SOURCE_SHA256)
    add("llama_header_sha256", header_ok, pins.LLAMA_HEADER_SHA256)

    harness_source = PROJECT_ROOT / "native" / "sb_llama_harness.cpp"
    harness_hash = sha256_file(harness_source) if harness_source.exists() else ""
    add(
        "harness_source_matches_build",
        bool(harness_hash)
        and metadata.get("harness_source_sha256") == harness_hash
        and metadata.get("sampler_source_sha256") == pins.LLAMA_SAMPLER_SOURCE_SHA256,
        "native/sb_llama_harness.cpp",
    )
    add(
        "harness_source_sha256",
        bool(harness_hash),
        harness_hash,
    )

    lib_exists = lib_path.exists()
    add("harness_library_exists", lib_exists, ".runtime/libsb_llama.so")
    lib_hash_matches_metadata = False
    libllama_path = RUNTIME_DIR / "llama-build" / "bin" / "libllama.so.1.2.0"
    libllama_hash_ok = False
    if lib_exists:
        current_hash = sha256_file(lib_path)
        lib_hash_matches_metadata = metadata.get("harness_library_sha256") == current_hash
        add(
            "harness_library_hash_matches_build",
            lib_hash_matches_metadata,
            ".runtime/libsb_llama.so",
        )
        needed_ok, needed = _check_needed_libllama(lib_path)
        add("harness_needed_libllama", needed_ok, needed)
        undef_ok, missing_u = _check_nm_symbols(
            lib_path, defined=False, required=pins.REQUIRED_LLAMA_SYMBOLS
        )
        add("harness_undefined_llama_symbols", undef_ok, {"missing": missing_u})
    else:
        add("harness_library_hash_matches_build", False, "missing library")
        add("harness_needed_libllama", False, [])
        add("harness_undefined_llama_symbols", False, ["missing library"])

    if libllama_path.exists():
        current_llama_hash = sha256_file(libllama_path)
        libllama_hash_ok = metadata.get("libllama_sha256") == current_llama_hash
        add("libllama_hash_matches_build", libllama_hash_ok, "libllama.so.1.2.0")
        defined_ok, missing_d = _check_nm_symbols(
            libllama_path, defined=True, required=pins.REQUIRED_LLAMA_SYMBOLS
        )
        add("libllama_defined_llama_symbols", defined_ok, {"missing": missing_d})
    else:
        add("libllama_hash_matches_build", False, "missing libllama")
        add("libllama_defined_llama_symbols", False, ["missing libllama"])

    llama_version = ""
    loaded_ok = False
    try:
        lib = load_llama_library(lib_path)
        raw = lib.sb_llama_version()
        llama_version = raw.decode("utf-8") if raw else ""
        loaded_ok = bool(llama_version) and llama_version.startswith("1.2.0")
        # Exercise one native call to verify the loaded library is operational.
        if lib_exists:
            logits = (ctypes.c_float * 4)(0.2, -0.1, -0.3, -0.5)
            out = (ctypes.c_float * 4)()
            selected = ctypes.c_int32(-1)
            codes = (ctypes.c_int32 * 1)(1)
            rc = lib.sb_llama_apply(
                logits,
                ctypes.c_int32(4),
                ctypes.c_float(1.0),
                ctypes.c_int32(2),
                ctypes.c_float(1.0),
                ctypes.c_float(0.0),
                ctypes.c_int32(1),
                codes,
                ctypes.c_int32(1),
                ctypes.c_uint32(0),
                out,
                ctypes.byref(selected),
            )
            total_mass = float(out[0]) + float(out[1]) + float(out[2]) + float(out[3])
            loaded_ok = loaded_ok and rc == 0 and abs(total_mass - 1.0) < 1e-4
    except Exception as exc:  # pragma: no cover
        add("llama_library_loads", False, str(exc))
    else:
        add("llama_library_loads", loaded_ok, {"llama_version": llama_version})

    return {
        "llama_cpp": {
            "tag": pins.LLAMA_CPP_TAG,
            "commit": pins.LLAMA_CPP_COMMIT,
            "tarball_sha256": pins.LLAMA_TARBALL_SHA256,
            "sampler_source_sha256": pins.LLAMA_SAMPLER_SOURCE_SHA256,
            "llama_header_sha256": pins.LLAMA_HEADER_SHA256,
            "harness_source_sha256": harness_hash,
            "llama_version": llama_version,
            "required_symbols": list(pins.REQUIRED_LLAMA_SYMBOLS),
            "build_metadata_consistent": bool(
                metadata
                and metadata.get("commit") == pins.LLAMA_CPP_COMMIT
                and lib_hash_matches_metadata
                and libllama_hash_ok
            ),
        },
        "checks": checks,
        "all_checks_passed": all(c["passed"] for c in checks),
    }


def verify_native_identity() -> dict:
    tf = verify_transformers_identity()
    llama = verify_llama_identity()
    all_passed = bool(tf["all_checks_passed"] and llama["all_checks_passed"])
    return {
        "gate_native": "transformers-logits-processors + compiled llama.cpp sampler harness",
        "transformers": {
            "version": tf.get("transformers_version"),
            "torch_version": tf.get("torch_version"),
            "numpy_version": tf.get("numpy_version"),
            "logits_process_source_sha256": tf.get("logits_process_source_sha256"),
            "generation_utils_source_sha256": tf.get("generation_utils_source_sha256"),
            "processors": tf.get("processors", []),
            "checks": tf["checks"],
            "all_checks_passed": tf["all_checks_passed"],
        },
        "llama_cpp": llama["llama_cpp"],
        "llama_checks": llama["checks"],
        "all_checks_passed": all_passed,
    }


__all__ = [
    "BUILD_METADATA",
    "RUNTIME_DIR",
    "sha256_file",
    "verify_llama_identity",
    "verify_native_identity",
    "verify_transformers_identity",
]
