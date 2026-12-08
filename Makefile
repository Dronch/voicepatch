.PHONY: install format lint typecheck test check pre-commit lock build package-check

install:
	uv sync --locked
	uv run pre-commit install

format:
	uv run ruff check --fix src tests
	uv run ruff format src tests

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

typecheck:
	uv run mypy src tests

test:
	uv run pytest

check: lint typecheck test

pre-commit:
	uv run pre-commit run --all-files

lock:
	uv lock --check

build:
	uv build --no-sources

package-check:
	uv run twine check --strict dist/*
