# Gate — samplerbridge (pre-registered, copied from `proposals/batch-10-selected.md`)

Source: `proposals/batch-10-selected.md`, section `### samplerbridge` (batch-10, Codex #5).
Recorded before building. Criteria are not weakened. No criterion depends on
maintainers, upstream PRs/issues, stars, downloads, external users, or
third-party adoption; distribution/adoption is post-release only and is not
part of this gate.

## Success criteria

- **S1**: execute 2,400 synthetic logit/config pairs through both real sampler
  implementations (Transformers, llama.cpp), vocab sizes 3–4096;
  `pairs==2400`, `native_execution_failures==0`.
  - Automated check: `uv run python experiments/run_native.py` →
    `reports/native.json` records 2,400 pairs, each executed through the real
    Transformers logits processors (CPU PyTorch) and the compiled native
    llama.cpp sampler harness, with vocab sizes spanning 3–4096 and no native
    execution failures.
- **S2**: reproduce 3 distinct disagreement mechanisms (temperature/top-p
  order, temperature/min-p order, top-k ties); `>=20` witnesses each with TV
  distance `>=0.05`.
  - Automated check: `uv run python experiments/run_mechanisms.py` →
    `reports/mechanisms.json` records each mechanism's witnesses produced by
    real native Transformers and llama.cpp executions with measured total
    variation distance; `minimum_witness_count >= 20`.
- **S3**: compare both native implementations to independent numerical
  references on 300 unambiguous controls each; `passed==600`,
  `max_error<=1e-5`.
  - Automated check: `uv run python experiments/run_reference.py` →
    `reports/reference.json` records 300 unambiguous Transformers controls and
    300 unambiguous llama.cpp controls compared against independent numerical
    references; `passed == 600` and `max_error <= 0.00001`.
- **S4**: on 100 order-repairable configs generate settings with TV `<=1e-5`
  over 32 held-out tie-free distributions per config; `verified_configs>=95`,
  `holdout_cases==3200`.
  - Automated check: `uv run python experiments/run_translation.py` →
    `reports/translation.json` runs 100 order-repairable configs × 32 held-out
    tie-free distributions (`holdout_cases == 3200`) through both native
    implementations with the generated llama.cpp settings; counts configs whose
    max TV across all 32 holdouts is `<=1e-5` (`verified_configs >= 95`).
- **S5**: detect all 40 constructed non-equivalent tie or unsupported-policy
  cases without claiming exact translation;
  `incorrectly_claimed_equivalence==0`, `cases==40`.
  - Automated check: `uv run python experiments/run_limitations.py` →
    `reports/limitations.json` runs the detector/validator on 40 constructed
    non-equivalent tie or unsupported-policy cases; `cases == 40` and
    `incorrectly_claimed_equivalence == 0` (all 40 detected as non-equivalent).

## Kill criteria

- **K1**: fewer than three independently reproducible disagreement mechanisms.
- **K2**: fewer than 95 verified translations.
- **K3**: any false equivalence claim on the limitation set.
- **K4**: either native implementation replaced by a handwritten approximation
  (`gate-native` verifies loaded library/processor identities).

## Native identity check (`gate-native`)

`uv run python experiments/build_native.py` downloads the pinned llama.cpp
source tarball (verified sha256 under ignored `.runtime/`) and compiles the
minimal CPU sampler harness; `uv run python experiments/verify_native.py` →
`reports/native_identity.json` records and checks the loaded Transformers
logits processor identities/version/module hashes and the compiled llama.cpp
source revision, tarball hash, harness binary hash and linked sampler symbols.
`experiments/check_gate.py` treats an identity failure as K4 triggered.

## Automated gate check

```bash
uv run python experiments/check_gate.py
```

Reads the checked-in reports under `reports/` produced by real executions of the
`experiments/` scripts and writes `reports/gate.json` with per-criterion
observed values, kill criteria, `all_success_passed`, `kill_triggered` and
`gate_passed`. All observed values come from real runs; none are hardcoded.

Regenerate all evidence deterministically with `make gate` (builds the pinned
native harness, runs the experiment scripts and `experiments/check_gate.py`).
No model/vocabulary files, inference server or model weights are used; CPU-only
synthetic logits with bounded memory and time. Native build inputs live only
under ignored `.runtime/`.

## Post-release (not gate criteria)

Distribution, adoption, PyPI publication, GitHub Action recipes, maintainer
response and public repo visibility are post-release only and do not affect
`gate_passed`.
