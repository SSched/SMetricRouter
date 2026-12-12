# ssched — trace_replay + global_scheduler test framework.
# Entry points (see README.md):
#   make sync         install/refresh the uv-managed venv
#   make test         full pytest suite (integration tests need redis-server
#                     on PATH, SSCHED_REDIS_SERVER, or docker — else skipped)
#   make unit         schema/trace unit tests only (no redis needed)
#   make mock-e2e     scheduler/state integration against mock engines, no GPU
#   make smoke        complete local run using examples/smoke.yaml; Redis needed
#   make build        build source and wheel distributions
#   make engine-venv  reproducible engine env: pinned deps (engine/uv.lock)
#                     + ssched patch series, hash-verified. Downloads need
#                     network access.

.PHONY: sync test unit mock-e2e smoke build engine-venv

sync:
	uv sync --frozen

test:
	uv run --frozen pytest

unit:
	uv run --frozen pytest tests/unit

mock-e2e:
	uv run --frozen pytest tests/integration

smoke:
	uv run --frozen ssched run --config examples/smoke.yaml

build:
	uv build

engine-venv:
	uv sync --project engine --frozen
	uv run --frozen ssched instances apply --venv engine/.venv
	uv run --frozen ssched instances check --venv engine/.venv
