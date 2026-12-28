# samplerbridge

**Compare and translate sampling semantics between Hugging Face Transformers logits processors and llama.cpp's native sampler chain — using the real implementations, not handwritten approximations.**

`samplerbridge` runs identical synthetic logits/config pairs through both real native paths:

- **Transformers**: the actual `TemperatureLogitsWarper`, `TopKLogitsWarper`, `TopPLogitsWarper`, and `MinPLogitsWarper` from `transformers.generation.logits_process` on CPU PyTorch, in canonical order `temperature → top_k → top_p → min_p`.
- **llama.cpp**: the actual `llama_sampler_init_temp / top_k / top_p / min_p / dist` components compiled from a pinned llama.cpp source revision into a thin C++ harness (`.runtime/libsb_llama.so`), loaded via `ctypes`, in llama.cpp's default order `top_k → top_p → min_p → temperature` (temperature last).

It quantifies where distributions disagree, verifies both implementations against independent float64 numerical references, searches all 24 core-sampler orders to translate Transformers configs into verified llama.cpp settings, and refuses to claim equivalence for tie-boundary or unsupported policies.

## Gate result — PASS

Pre-registered criteria in [`GATE.md`](GATE.md) (copied from `proposals/batch-10-selected.md`, batch-10 Codex #5) are evaluated by `experiments/check_gate.py` from checked-in reports produced by real native runs. `reports/gate.json`: `gate_passed=true`, `all_success_passed=true`, `kill_triggered=false`.

| Criterion | Requirement | Observed |
|---|---|---|
| S1 | Execute 2,400 synthetic logit/config pairs through both real implementations, vocab 3–4096; `pairs==2400`, `native_execution_failures==0` | **2,400/2,400** pairs completed through both native paths (**0** failures); all **23** vocab sizes from **3 to 4096** covered, spanning 7 logit families and varied temperature/top-k/top-p/min-p configs |
| S2 | Reproduce 3 distinct disagreement mechanisms with `>=20` witnesses each at TV `>=0.05` | **3 mechanisms × 25 witnesses** (75 total), all TV **>=0.05**: temperature/top-p order (25 witnesses, TV 0.0576–0.6224), temperature/min-p order (25, TV 0.0528–0.5084), top-k ties (25, TV 0.0529–0.2892) |
| S3 | Compare both native implementations to independent numerical references on 300 unambiguous controls each; `passed==600`, `max_error<=1e-5` | **600/600** passed (300 Transformers + 300 llama.cpp); max abs error **2.171e-7** (Transformers 1.233e-7, llama.cpp 2.171e-7) on tie-free, margin-filtered controls |
| S4 | 100 order-repairable configs × 32 held-out tie-free distributions, TV `<=1e-5`; `verified_configs>=95`, `holdout_cases==3200` | **100/100** configs verified across **3,200** held-out cases (every config has 32 tie-free holdouts); worst holdout TV **7.45e-8** |
| S5 | Detect all 40 constructed non-equivalent tie/unsupported-policy cases without claiming exact translation; `incorrectly_claimed_equivalence==0`, `cases==40` | **40/40** detected as non-equivalent (20 top-k tie-boundary + 20 unsupported policy); **0** false equivalence claims |
| K1–K4 | <3 mechanisms; <95 translations; false equivalence claim; handwritten approximation replacing native | all clear: 3 qualifying mechanisms; 100 verified translations; 0 false claims; native identity **28/28 checks passed** (gate-native) |

Environment: Python **3.12.13**, CPU-only Linux x86-64, pinned `numpy==2.5.5`, `torch==2.7.1+cpu` (PyTorch CPU wheel index), `transformers==4.57.1`, and llama.cpp **v1.2.0** commit `7b923e60af99239b876f33c192b736623ab573cf` (`llama_version` reports `1.2.0-dev`). Tarball, `llama-sampler.cpp`, `llama.h`, harness source, built harness, libllama, and Transformers source files are hash-pinned in `src/samplerbridge/pins.py` and checked in `reports/native_identity.json`. No model weights, vocabulary files, inference server, GPU, or paid APIs are used.

## Install / build

Requires Python `>=3.12,<3.13`, [uv](https://docs.astral.sh/uv/), `cmake`, a C++17 compiler (`g++`/`c++`), and `nm`/`readelf` (binutils) for identity checks.

```bash
uv sync --locked
uv run python experiments/build_native.py   # downloads/verifies pinned llama.cpp, builds CPU libllama + harness under .runtime/
uv run python experiments/verify_native.py  # writes reports/native_identity.json (28 checks)
```

`build_native.py` downloads the pinned tarball to ignored `.runtime/`, verifies its SHA-256, extracts, builds `libllama.so` with native/GPU/OpenMP disabled, and compiles the thin `native/sb_llama_harness.cpp` wrapper. No downloaded or built files are committed.

## CLI

```bash
uv run samplerbridge version
uv run samplerbridge compare --input examples/compare_request.json
uv run samplerbridge compare --input examples/compare_request.json --json
uv run samplerbridge translate --input examples/translate_request.json
uv run samplerbridge identity
uv run samplerbridge identity --json --out /tmp/identity.json
```

`compare` accepts JSON `{ "logits": [...], "config": {...}, "transformers_order": [...], "llama_order": [...] }` (`transformers_order`/`llama_order` optional) from a file or `-` on stdin, runs both native paths, and prints TV distance, max abs error, support differences and probabilities. `translate` accepts `{ "config": {...}, "calibration_probes": [[...], ...], "holdout_logits": [[...], ...], "tolerance": 1e-5 }`; it searches all 24 orders and exits 0 when held-out TV is within tolerance, 1 when not, 2 on input/native errors. `identity` prints/checks the loaded native identities and exits 1 if any check fails.

## Python API

```python
from samplerbridge.config import SamplerConfig, TRANSFORMERS_ORDER, LLAMA_DEFAULT_ORDER
from samplerbridge.native import transformers_probs, llama_probs
from samplerbridge.metrics import tv_distance, support_diff
from samplerbridge.translation import translate_config, classify_case

cfg = SamplerConfig(temperature=0.7, top_k=5, top_p=0.9, min_p=0.05, min_keep=1)
logits = [2.1, 1.4, 0.7, 0.2, -0.4, -1.2]

tf = transformers_probs(logits, cfg, TRANSFORMERS_ORDER)
ll, selected = llama_probs(logits, cfg, LLAMA_DEFAULT_ORDER)
print(tv_distance(tf, ll), support_diff(tf, ll))

# Exhaustive 24-order search + held-out verification
result = translate_config(cfg, calibration_probes, holdout_logits, tolerance=1e-5)
print(result["selected_order_label"], result["settings"]["sampler_sequence"], result["verified"])

# Detect tie-boundary / unsupported policies without false equivalence claims
verdict = classify_case(case_dict)
print(verdict["detected_non_equivalent"], verdict["claimed_exact"], verdict["reason"])
```

Key modules: `config.py` (validation, orders, llama.cpp server settings, unsupported-policy reasons), `cases.py` (deterministic pair/control/translation/limitation generators), `reference.py` (independent float64 references), `metrics.py` (TV/max-abs/support), `native.py` (real Transformers processors + ctypes llama.cpp harness), `translation.py` (24-order exhaustive search, translation, limitation classification), `identity.py` (gate-native checks), `cli.py`.

## Key findings (pinned snapshot)

- **Three reproducible disagreement mechanisms** on the real native paths:
  1. **temperature/top-p order** — Transformers applies temperature before top-p; llama.cpp's default chain applies top-p before temperature. 25 witnesses, TV up to **0.6224**.
  2. **temperature/min-p order** — Transformers applies temperature before min-p; llama.cpp applies min-p before temperature. 25 witnesses, TV up to **0.5084**.
  3. **top-k tie breaking** — at equal scores spanning the top-k boundary, Transformers' `TopKLogitsWarper` keeps all tied tokens (`>=` kth value) while llama.cpp truncates to exactly k. 25 witnesses, TV up to **0.2892**.
- **Not numerical noise**: on 300 tie-free, margin-filtered controls per runtime, both native paths match independent float64 references to **<=2.17e-7** max absolute probability error (TV <=2.03e-7).
- **Order translation works on the supported interior**: 100 order-repairable configs with all four transforms active were translated by exhaustive 24-order search; all **100/100** matched Transformers to TV **<=7.45e-8** across **3,200** held-out tie-free distributions (every config had 32). Selected orders include all 24 core permutations across the matrix.
- **Limitations are detected, not papered over**: all **40** constructed non-equivalent cases (20 top-k boundary ties, 20 unsupported Transformers/llama.cpp policies or invalid domains) were flagged non-equivalent with **0** false equivalence claims.

## Prior art, scope and limitations

- **Prior art:** Hugging Face Transformers `generation/logits_process.py` warpers and llama.cpp's `src/llama-sampler.cpp` sampler chain are the reference implementations compared here. Existing documentation/community reports note parameter-ordering and tie-handling differences between frameworks; a bounded search did not find a tool that executes both native paths on controlled cases, quantifies disagreement mechanisms, and searches/verifies translated orders while rejecting unsupported/tie cases. This is bounded novelty, not maintainer confirmation; no upstream issues or PRs were filed.
- **Only four core samplers:** `temperature`, `top_k`, `top_p`, `min_p` (plus `min_keep`). Transformers-only processors (`typical_p`, epsilon/eta cutoff, repetition penalty, etc.) and llama.cpp-only samplers (`dry`, `xtc`, `top_n_sigma`, mirostat, etc.) are explicitly classified as unsupported policy, not translated.
- **Synthetic inputs only:** deterministic crafted logits (float32, vocab 3–4096), no model weights, real vocabularies, tokenizers, or server inference. Results are probability distributions over synthetic vocab indices, not generated text quality.
- **Order translation scope:** exhaustive over the 24 permutations of the four core components and verified on tie-free held-out distributions within tolerance. It is not a proof of equivalence for arbitrary logits; ties at top-k boundaries and unsupported policies are outside exact translation. `min_keep` semantics are tested only as exposed by both implementations.
- **Positive finite temperature:** greedy/zero/negative temperature policies are rejected as unsupported by the config validator/policy checker rather than compared.
- **Pinned snapshot:** results depend on the pinned Transformers/PyTorch/llama.cpp revisions and CPU float behavior; reports are deterministic on the pinned environment and regenerated in CI. Native builds live under ignored `.runtime/`; building requires network access to fetch the pinned llama.cpp tarball (verified by SHA-256).

## Development and evidence

```bash
uv sync --locked
uv run ruff check .
uv run pytest -q -m "not live"   # offline unit/gate tests
uv run python experiments/build_native.py
uv run pytest -q                 # offline + live native tests
uv run python experiments/verify_native.py
uv run python experiments/run_native.py       # reports/native.json (S1)
uv run python experiments/run_mechanisms.py   # reports/mechanisms.json (S2)
uv run python experiments/run_reference.py    # reports/reference.json (S3)
uv run python experiments/run_translation.py  # reports/translation.json (S4)
uv run python experiments/run_limitations.py  # reports/limitations.json (S5)
uv run python experiments/check_gate.py       # reports/gate.json
uv run python experiments/check_gate.py --check
uv build
# or: make gate
```

Reports contain no timestamps or local absolute paths and regenerate byte-identically on a fixed pinned host/CPU. Because raw float32 TV values can differ in low-order bits (~1e-8) across heterogeneous runner CPUs, CI builds the native harness, regenerates every report from real runs, confirms the resulting gate is fresh and passing, and runs all tests (outcomes and thresholds are stable; checked-in evidence is from the pinned local run).

Repository layout:

```text
src/samplerbridge/
  config.py       SamplerConfig, orders, llama.cpp settings, unsupported-policy reasons
  cases.py        deterministic pair/control/translation/limitation generators
  reference.py    independent float64 numerical references
  metrics.py      TV distance, max abs error, support differences
  native.py       real Transformers processors + compiled llama.cpp sampler harness loader
  translation.py  exhaustive 24-order search, translation verification, limitation classifier
  identity.py     gate-native identity checks for both implementations
  cli.py          `samplerbridge compare|translate|identity|version`
native/sb_llama_harness.cpp   thin C ABI over real llama_sampler_* API
experiments/      build_native, verify_native, run_native, run_mechanisms,
                  run_reference, run_translation, run_limitations, check_gate, common
reports/          native.json, mechanisms.json, reference.json, translation.json,
                  limitations.json, native_identity.json, gate.json
tests/            offline config/metrics/gate/CLI tests + live native tests
examples/         compare_request.json, translate_request.json
docs/methodology.md
GATE.md, Makefile
```

## License

Apache-2.0. See [LICENSE](LICENSE).
