.PHONY: install format lint typecheck architecture schemas schemas-check test browser-test check pre-commit lock build package-check container-check release-tag-check

install:
	uv sync --locked
	uv run pre-commit install

format:
	uv run ruff check --fix src tests scripts examples
	uv run ruff format src tests scripts examples

lint:
	uv run ruff check src tests scripts examples
	uv run ruff format --check src tests scripts examples

typecheck:
	uv run mypy src tests scripts examples

architecture:
	uv run lint-imports --no-cache

schemas:
	uv run python scripts/generate_json_schemas.py

schemas-check:
	uv run python scripts/generate_json_schemas.py --check

test:
	uv run pytest

browser-test:
	node --check examples/browser/audio-worklets.mjs
	node --check examples/browser/media-client.mjs
	node --check examples/browser/main.mjs
	node --test tests/browser/*.test.mjs

check: lint typecheck architecture schemas-check test browser-test

pre-commit:
	uv run pre-commit run --all-files

lock:
	uv lock --check

build:
	uv build --no-sources

package-check:
	uv run twine check --strict dist/*
	uv run python scripts/check_distributions.py dist/*

container-check:
	docker compose -f examples/local/compose.yaml config --quiet
	docker compose -f examples/local/compose.yaml build

release-tag-check:
	uv run python scripts/check_release_tag.py "$(TAG)"
