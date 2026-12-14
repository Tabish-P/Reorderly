.PHONY: lint typecheck test data

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

data:
	uv run python -m reorderly.data
