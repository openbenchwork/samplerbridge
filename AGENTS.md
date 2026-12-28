# AGENTS.md — samplerbridge

## Project

Compare and translate sampling semantics between Hugging Face Transformers logits
processors and llama.cpp native samplers. Public repo `openbenchwork/samplerbridge`
(Apache-2.0), Python 3.12.13. Gate-first project (Batch 10 Codex #5).

## Rules

- Work only in this repo. CPU-only; synthetic logits/configs only; no model weights,
  vocabularies, inference servers, GPUs, paid APIs, secrets, or public listeners.
- Pre-registered gate is `GATE.md` (copied from `proposals/batch-10-selected.md`).
  Never weaken S1–S5/K1–K4. All observed values in `reports/*.json` must come from
  real executions of `experiments/*.py`; never hardcode success values.
- Do not replace either native path with a handwritten approximation. Transformers
  must call real logits processor classes; llama.cpp must load the compiled harness
  linked against real `llama-sampler.cpp`. `verify_native.py` is checked as K4.
- Keep reports deterministic and path/timestamp-free. Full regenerations on the
  same pinned host must be byte-identical. CI rebuilds native, regenerates all
  reports, and verifies the fresh gate passes plus tests; across heterogeneous CPUs
  low-order float32 TV bits (~1e-8) may differ while all thresholds/counts stay
  stable.
- Runtime downloads/builds live only under ignored `.runtime/` (pinned llama.cpp
  tarball verified by SHA-256, source/output hashes pinned in `pins.py`). Never commit
  `.runtime/`, `.venv/`, or built libraries.

## Commands

```bash
uv sync --locked
uv run ruff check .
uv run pytest -q -m "not live"       # offline config/metrics/gate/CLI tests
uv run python experiments/build_native.py
uv run python experiments/verify_native.py
uv run pytest -q                     # + live native tests
make gate                            # regenerate all evidence + gate
uv run python experiments/check_gate.py --check
uv build
```

## Snapshot

S1 2400/2400 native pairs, 0 failures, vocab 3–4096. S2 3 mechanisms × 25 witnesses,
all TV ≥0.05. S3 600/600 controls max error 2.171e-7. S4 100/100 translated configs,
3200 holdout cases max TV 7.45e-8. S5 40/40 non-equivalent cases, 0 false equivalence
claims. K1–K4 clear; gate-native 28/28 checks passed. CI main/tag evidence tracked
in the workspace ledger after release.
