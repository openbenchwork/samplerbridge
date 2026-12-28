# Changelog

## [0.1.0] - 2026-12-28

Initial public release.

### Added

- `SamplerConfig` model with validation, operation-order helpers, llama.cpp
  server-style settings, and unsupported-policy classification for non-core
  Transformers processors / llama.cpp samplers / invalid domains.
- Deterministic synthetic generators for native pair matrix (2,400 pairs, vocab
  3–4096), unambiguous reference controls, tie-boundary logits, 100 translation
  configs with 4 calibration probes + 32 tie-free holdouts each, and 40 limitation
  cases (20 tie + 20 unsupported policy).
- Independent pure-NumPy float64 numerical references for both runtimes and
  TV/max-abs/support metrics.
- Real native paths: Transformers 4.57.1 logits processors on CPU PyTorch 2.7.1 and
  a thin C++ harness over compiled llama.cpp v1.2.0 `llama_sampler_*` components
  (hash-pinned tarball/source, CPU-only CMake build under `.runtime/`).
- Gate-native identity verification for both loaded implementations (versions,
  source hashes, symbols, library linkage, native call, processors on CPU).
- Exhaustive 24-order search / translation verification with raw-tolerance checks and
  limitation detection that never claims equivalence for tie or unsupported cases.
- CLI `samplerbridge compare|translate|identity|version`, examples, docs, Makefile.
- Pre-registered gate evidence: S1 2,400/2,400 pairs, 0 failures; S2 3×25 witnesses
  TV ≥0.05; S3 600/600 controls max error 2.171e-7; S4 100/100 configs, 3,200
  holdouts max TV 7.45e-8; S5 40/40 detected, 0 false equivalence claims; K1–K4
  clear; 28/28 native identity checks.
- 25 tests (17 offline + 8 live), CI offline + live jobs (native build, identity,
  regenerated gate verification, full tests), README and methodology docs.
