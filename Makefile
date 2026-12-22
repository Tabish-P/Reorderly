.PHONY: lint typecheck test data api backtest

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

data:
	uv run python -m reorderly.data

api:
	uv run uvicorn reorderly.api.app:create_app --factory --host 127.0.0.1 --port 8000 --reload

backtest:
	uv run python -m reorderly.backtest
