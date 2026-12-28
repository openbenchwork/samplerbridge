# Methodology

## Question

When Transformers generation and llama.cpp are given the same temperature, top-k, top-p, min-p config and the same logits, do they define the same categorical distribution? Where do they disagree systematically, can both be checked against independent numerical references, can Transformers configs be converted into verified llama.cpp sampler orders/settings on tie-free cases, and can unsupported/tie cases be detected instead of falsely claimed equivalent?

## Native implementations

### Transformers path (`src/samplerbridge/native.py::transformers_probs`)

- Imports the real CPU `transformers.generation.logits_process` warpers:
  `TemperatureLogitsWarper`, `TopKLogitsWarper`, `TopPLogitsWarper`,
  `MinPLogitsWarper`.
- Builds a float32 CPU `torch.Tensor` of shape `(1, vocab)`, applies each active
  warper in the requested order, and returns `torch.softmax(...)[0]` as float64 NumPy.
- Canonical Transformers order is `temperature, top_k, top_p, min_p` (inactive/no-op
  components skipped when temperature==1, top_k==0, top_p==1, min_p==0), matching
  `_get_logits_processor` composition.
- `TopKLogitsWarper` keeps all scores `>=` the kth value (ties included);
  `TopPLogitsWarper` and `MinPLogitsWarper` use `min_tokens_to_keep=cfg.min_keep`.

### llama.cpp path (`native/sb_llama_harness.cpp` + `native.py::llama_probs`)

- Pinned source: llama.cpp tag `v1.2.0`, commit
  `7b923e60af99239b876f33c192b736623ab573cf`, tarball SHA-256
  `f9de435f...a422fc0`. `experiments/build_native.py` verifies the tarball and
  extracts `llama-sampler.cpp` / `llama.h` (hash-checked), builds CPU-only
  `libllama.so` via CMake (`GGML_NATIVE=OFF`, no OpenMP/GPU/tools/tests/server),
  then compiles the thin harness shared library against it.
- The harness constructs a real `llama_sampler_chain` with real
  `llama_sampler_init_temp`, `init_top_k`, `init_top_p`, `init_min_p`, then appends
  `llama_sampler_init_dist(seed)`. It passes synthetic `llama_token_data` logits to
  `llama_sampler_apply` and copies the resulting probabilities into the caller's
  output array. No sampler semantics are reimplemented in the harness.
- Order codes: 0=temperature, 1=top_k, 2=top_p, 3=min_p. Default llama.cpp order is
  `top_k, top_p, min_p, temperature` (temperature last), matching llama.cpp server's
  default sampler list for the four core components.
- Returned probabilities are validated for non-negativity/normalisation; harness
  failures raise `NativeExecutionError`.

### Native identity (`gate-native`)

`experiments/verify_native.py` writes `reports/native_identity.json` from
`identity.py::verify_native_identity()`:

- Transformers: pinned version `4.57.1`; CPU PyTorch `2.7.1+cpu` with no CUDA;
  NumPy `2.5.5`; module path is `transformers/generation/logits_process.py`; SHA-256
  of `logits_process.py` and `generation/utils.py` matches `pins.py`; all four
  warper classes come from the expected module/source file and are callable on a CPU
  tensor right now.
- llama.cpp: build metadata exists and matches the pinned tag/commit; source tarball,
  `llama-sampler.cpp`, `llama.h`, harness source, built harness library, and
  `libllama.so.1.2.0` hashes are consistent with the build metadata/pins; `readelf`
  shows harness `NEEDED libllama.so.1`; `nm -D` shows the harness imports and
  `libllama.so` exports the required `llama_sampler_*` symbols; the library loads via
  `ctypes`, reports version starting with `1.2.0` (`1.2.0-dev`), and one native call
  returns normalised probabilities.
- `check_gate.py` treats any identity failure as **K4 triggered**.

## Independent numerical references

`src/samplerbridge/reference.py` is pure NumPy float64 and never imports torch,
transformers, or loads the llama shared library. It implements each core transform
directly:

- softmax with stable max-subtraction over finite logits;
- temperature division (llama `temperature <= 0` greedy branch exists but controls
  require positive temperature; invalid values rejected);
- top-k: Transformers keeps all tokens `>=` kth value; llama keeps exactly top-k
  (stable descending sort);
- top-p: softmax cumulative probability prefix until cumulative `>= p`, respecting
  `min_keep`;
- min-p: keep logits `>= max_logit + log(min_p)` or rank `< min_keep`.

`control_margin` measures the minimum decision margin (gap at top-k boundary, minimum
distance to top-p cumulative threshold, minimum distance of logits to min-p threshold).
Reference controls are generated until they are tie-free, margin `>= 1e-3`, and cover
varied vocab sizes, logit families, configs and all 24 orders; 300 per runtime.
`run_reference.py` compares the native distribution elementwise via max absolute error
and TV distance.

## Gate experiments

- **S1 (`run_native.py` → `reports/native.json`)**: 2,400 deterministic pairs from
  `iter_native_pairs` cycling 23 vocab sizes 3–4096, 7 logit families, and sampled
  configs (temperature 0.5–2.0, optional top-k, top-p 0.5–1.0, min-p 0–0.15,
  min_keep 1–2). Each pair runs Transformers in canonical order and llama.cpp in
  default order. Records per-pair success, TV, support sizes, sums; gate requires
  `pairs==2400`, `completed_pairs==2400`, `native_execution_failures==0`, min vocab 3,
  max vocab 4096, and all expected vocab sizes present.
- **S2 (`run_mechanisms.py` → `reports/mechanisms.json`)**: deterministic scans over
  candidate parameter grids for the three mechanisms. Only witnesses with TV `>=0.05`
  are kept until 25 per mechanism:
  - `temperature_top_p_order`: only temperature and top-p active; Transformers
    effective order `temperature→top_p`, llama.cpp effective `top_p→temperature`
    (from default `top_k→top_p→min_p→temperature` with inactive top_k/min_p no-ops).
  - `temperature_min_p_order`: only temperature and min-p active; Transformers
    `temperature→min_p`, llama.cpp `min_p→temperature`.
  - `top_k_tie_breaking`: only top-k active; logits have `top_k-1` higher tokens and
    2–4 equal tokens exactly at the boundary; Transformers keeps the tie group
    (`score >= kth`), llama.cpp keeps exactly `k`.
  Each witness records vocab/kind/seed/config/orders/TV/support diff. Gate requires
  ≥3 mechanisms, each with ≥20 witnesses at TV ≥0.05.
- **S3 (`run_reference.py` → `reports/reference.json`)**: 300 unambiguous controls
  each for Transformers and llama.cpp compared to `reference_probs` with the exact
  requested order. Gate requires `passed==600`, `max_error<=1e-5`, and 300/300 per
  runtime.
- **S4 (`run_translation.py` → `reports/translation.json`)**: 100 deterministic
  configs from `generate_translation_configs` (vocab 16–512, all four components
  active, `min_keep=1`, 4 calibration probes, 32 tie-free held-out logits each).
  For each config `translate_config` evaluates Transformers canonical output on the
  4 calibration probes, runs llama.cpp natively for all 24 permutations of the four
  components on those probes, selects the passing order closest to canonical
  Transformers order (inversion distance tie-break; else lowest TV), converts to
  llama.cpp server-style settings, then runs both natives on all 32 holdouts. Raw TV
  values are compared to `1e-5` without rounding before the threshold. Gate requires
  `configs_total==100`, `holdout_cases==3200`, each holdout set tie-free, and
  `verified_configs>=95`.
- **S5 (`run_limitations.py` → `reports/limitations.json`)**: 40 constructed cases
  from `make_limitation_cases`: 20 top-k tie-boundary logits (non-equivalent by
  construction; verified by 24-order native search TV) and 20 unsupported-policy
  cases (Transformers-only processors like typical_p/epsilon_cutoff/eta_cutoff/
  repetition/ngram/sequence_bias/encoder_repetition/suppress_tokens; llama-only
  samplers like xtc/dry/top_n_sigma/temp_ext/mirostat/adaptive_p/penalties/logit_bias;
  invalid temperature/min_p/top_p/top_k domains). `classify_case` checks policy reasons
  and config validation first (never claims equivalence), otherwise validates natively
  over 24 orders. Gate requires `cases==40`, `detected_non_equivalent==40`, and
  `incorrectly_claimed_equivalence==0`.
- **Kill criteria**: K1 fewer than 3 qualifying mechanisms; K2 fewer than 95
  verified translations; K3 any false equivalence claim on the limitation set;
  K4 native identity failure/missing identity report.

`experiments/check_gate.py` recomputes every observed value from the checked-in
reports (including per-row validation of reference/translation/limitation results
and mechanism witness TV distances), writes `reports/gate.json` with SHA-256 hashes
of evidence files, and supports `--check` freshness/exit-status checks. Missing
reports fail closed (all criteria fail, all kill checks trigger).

## Determinism and environment

- Python pinned to `3.12.13` (`.python-version`), dependencies locked in `uv.lock`:
  `numpy==2.5.5`, `torch==2.7.1+cpu` from PyTorch CPU index, `transformers==4.57.1`.
- All generators use fixed seeds via SHA-256-derived `stable_seed`; JSON is written
  sorted/indented with no timestamps, PIDs, or local paths. Native identity report
  stores pinned hashes/checks, not machine-specific built-library hashes.
- Two complete local regenerations on the pinned host (including `verify_native.py`
  and `check_gate.py`) produced byte-identical reports. Across heterogeneous CI
  runner CPUs, raw float32 probability/TV values can differ at the ~1e-8 level even
  though all counts, criterion outcomes, and thresholds are stable; therefore CI
  rebuilds the native harness, reruns every experiment script, and verifies that the
  regenerated evidence produces a fresh, passing gate (`check_gate.py` and
  `check_gate.py --check`) plus full tests, without demanding cross-runner byte
  identity of low-order float bits.

## Limitations and non-claims

- Four core samplers only; unsupported policies are detected but not translated.
- Synthetic logits only; no real model weights/tokenizers/vocabularies/serving.
- Exhaustive search covers the 24 order permutations of the four core components;
  the translation is verified on tie-free holdouts within tolerance, not proven for
  arbitrary inputs. Top-k boundary ties and invalid/unsupported policies are
  deliberately not claimed equivalent.
- Native realizations are pinned to Transformers 4.57.1 / PyTorch 2.7.1+cpu and
  llama.cpp v1.2.0 commit 7b923e6; other versions or hardware floating-point paths
  may differ. llama.cpp reports `llama_version()` as `1.2.0-dev` for the v1.2.0
  source snapshot.
- Findings are controlled comparisons/reproductions on pinned implementations, not
  upstream defect confirmations; bounded prior-art search is not exhaustive, and no
  upstream issues/PRs were filed.
