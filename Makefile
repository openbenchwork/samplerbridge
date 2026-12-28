.PHONY: build-native gate test test-offline test-live build

build-native:
	uv run python experiments/build_native.py
	uv run python experiments/verify_native.py

gate: build-native
	uv run python experiments/run_native.py
	uv run python experiments/run_mechanisms.py
	uv run python experiments/run_reference.py
	uv run python experiments/run_translation.py
	uv run python experiments/run_limitations.py
	uv run python experiments/check_gate.py
	uv run python experiments/check_gate.py --check

test:
	uv run pytest -q

test-offline:
	uv run pytest -q -m "not live"

test-live:
	uv run pytest -q -m live

build:
	uv build
