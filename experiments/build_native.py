#!/usr/bin/env python3
"""Download, verify and build the pinned native llama.cpp sampler harness.

All downloaded sources, build trees and compiled binaries live under the ignored
``.runtime/`` directory. The llama.cpp source tarball is verified against the
pinned SHA-256 before extraction. Only the CPU llama library and a thin C ABI
harness are built.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from samplerbridge import pins  # noqa: E402

RUNTIME = PROJECT_ROOT / ".runtime"
TARBALL = RUNTIME / f"llama-{pins.LLAMA_CPP_TAG}.tar.gz"
SOURCE_DIR = RUNTIME / f"llama.cpp-{pins.LLAMA_CPP_COMMIT}"
BUILD_DIR = RUNTIME / "llama-build"
HARNESS_SOURCE = PROJECT_ROOT / "native" / "sb_llama_harness.cpp"
HARNESS_LIB = RUNTIME / "libsb_llama.so"
METADATA = RUNTIME / "native_build.json"

CMAKE_FLAGS = [
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_SHARED_LIBS=ON",
    "-DGGML_NATIVE=OFF",
    "-DGGML_OPENMP=OFF",
    "-DGGML_CUDA=OFF",
    "-DGGML_VULKAN=OFF",
    "-DGGML_SYCL=OFF",
    "-DGGML_HIP=OFF",
    "-DGGML_METAL=OFF",
    "-DGGML_CCACHE=OFF",
    "-DLLAMA_BUILD_COMMON=OFF",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_TOOLS=OFF",
    "-DLLAMA_BUILD_EXAMPLES=OFF",
    "-DLLAMA_BUILD_SERVER=OFF",
    "-DLLAMA_BUILD_APP=OFF",
    "-DLLAMA_OPENSSL=OFF",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _nice_prefix() -> list[str]:
    nice = shutil.which("nice")
    return [nice, "-n", "10"] if nice else []


def download_source(force: bool = False) -> None:
    RUNTIME.mkdir(parents=True, exist_ok=True)
    if TARBALL.exists() and not force:
        if sha256_file(TARBALL) == pins.LLAMA_TARBALL_SHA256:
            return
        TARBALL.unlink()
    print(f"downloading {pins.LLAMA_CPP_URL}")
    tmp = TARBALL.with_suffix(".part")
    with urllib.request.urlopen(pins.LLAMA_CPP_URL, timeout=120) as response, tmp.open("wb") as out:
        shutil.copyfileobj(response, out)
    got = sha256_file(tmp)
    if got != pins.LLAMA_TARBALL_SHA256:
        tmp.unlink()
        raise RuntimeError(
            f"llama.cpp tarball sha256 mismatch: got {got}, expected {pins.LLAMA_TARBALL_SHA256}"
        )
    tmp.replace(TARBALL)
    print(f"verified tarball sha256 {got}")


def extract_source(force: bool = False) -> None:
    sampler = SOURCE_DIR / pins.LLAMA_SAMPLER_SOURCE_REL
    header = SOURCE_DIR / pins.LLAMA_HEADER_REL
    if not force and sampler.exists() and header.exists():
        ok = (
            sha256_file(sampler) == pins.LLAMA_SAMPLER_SOURCE_SHA256
            and sha256_file(header) == pins.LLAMA_HEADER_SHA256
        )
        if ok:
            return
    if SOURCE_DIR.exists() and force:
        shutil.rmtree(SOURCE_DIR)
    if not SOURCE_DIR.exists():
        with tarfile.open(TARBALL, "r:gz") as tf:
            try:
                tf.extractall(RUNTIME, filter="data")
            except TypeError:  # pragma: no cover - older Python
                tf.extractall(RUNTIME)
    if sha256_file(sampler) != pins.LLAMA_SAMPLER_SOURCE_SHA256:
        raise RuntimeError("extracted llama-sampler.cpp sha256 mismatch")
    if sha256_file(header) != pins.LLAMA_HEADER_SHA256:
        raise RuntimeError("extracted llama.h sha256 mismatch")


def build_llama(force: bool = False) -> Path:
    libllama = BUILD_DIR / "bin" / "libllama.so.1.2.0"
    if libllama.exists() and not force:
        return libllama
    if not (BUILD_DIR / "CMakeCache.txt").exists() or force:
        subprocess.run(
            _nice_prefix() + ["cmake", "-S", str(SOURCE_DIR), "-B", str(BUILD_DIR), *CMAKE_FLAGS],
            check=True,
        )
    subprocess.run(
        _nice_prefix() + ["cmake", "--build", str(BUILD_DIR), "--target", "llama", "-j", "4"],
        check=True,
    )
    if not libllama.exists():
        raise RuntimeError(f"expected built library not found: {libllama}")
    return libllama


def build_harness(libllama: Path, force: bool = False) -> None:
    harness_hash = sha256_file(HARNESS_SOURCE)
    if HARNESS_LIB.exists() and METADATA.exists() and not force:
        try:
            meta = json.loads(METADATA.read_text())
        except Exception:
            meta = {}
        if (
            meta.get("harness_source_sha256") == harness_hash
            and meta.get("harness_library_sha256") == sha256_file(HARNESS_LIB)
        ):
            return
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        raise RuntimeError("no C++ compiler found (g++/c++)")
    cmd = [
        compiler,
        "-O2",
        "-std=c++17",
        "-fPIC",
        "-shared",
        str(HARNESS_SOURCE),
        "-I",
        str(SOURCE_DIR / "include"),
        "-I",
        str(SOURCE_DIR / "ggml" / "include"),
        str(libllama),
        "-Wl,-rpath,$ORIGIN/llama-build/bin",
        "-o",
        str(HARNESS_LIB),
    ]
    subprocess.run(cmd, check=True)


def main() -> int:
    force = "--force" in sys.argv
    download_source(force=force)
    extract_source(force=force)
    libllama = build_llama(force=force)
    build_harness(libllama, force=force)

    metadata = {
        "tag": pins.LLAMA_CPP_TAG,
        "commit": pins.LLAMA_CPP_COMMIT,
        "source_url": pins.LLAMA_CPP_URL,
        "tarball_sha256": pins.LLAMA_TARBALL_SHA256,
        "sampler_source_sha256": sha256_file(SOURCE_DIR / pins.LLAMA_SAMPLER_SOURCE_REL),
        "llama_header_sha256": sha256_file(SOURCE_DIR / pins.LLAMA_HEADER_REL),
        "harness_source_sha256": sha256_file(HARNESS_SOURCE),
        "harness_library_sha256": sha256_file(HARNESS_LIB),
        "libllama_sha256": sha256_file(libllama),
        "cmake_flags": CMAKE_FLAGS,
        "jobs": 4,
    }
    METADATA.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(
        "built native harness:",
        HARNESS_LIB,
        "sha256",
        metadata["harness_library_sha256"][:16],
        "libllama",
        libllama.name,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
