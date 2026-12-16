# Reorderly

[![CI](https://github.com/Tabish-P/Reorderly/actions/workflows/ci.yml/badge.svg)](https://github.com/Tabish-P/Reorderly/actions/workflows/ci.yml)

**Work in progress.** Milestone v0.1 — Foundations & Real Data — is underway.

Reorderly measures whether ML forecasting beats naive baselines on real retail data, and ships the result as a deployed decision-support tool with an evaluated LLM assistant.

Reorderly is a public applied AI project by [Tabish](https://github.com/Tabish-P). It will forecast demand, flag unusual sales, and offer a read-only LLM reorder assistant for small retailers.

## Roadmap

Work is tracked in [GitHub issues](https://github.com/Tabish-P/Reorderly/issues).

### v0.1 — Foundations & Real Data

- [#1 Repo scaffold and project layout](https://github.com/Tabish-P/Reorderly/issues/1)
- [#2 CI: lint, type-check, tests](https://github.com/Tabish-P/Reorderly/issues/2)
- [#3 Product spec and dataset decision (ADR-001)](https://github.com/Tabish-P/Reorderly/issues/3)
- [#4 `make data`: download, load and data-quality report](https://github.com/Tabish-P/Reorderly/issues/4)
- [#5 Read-only FastAPI core](https://github.com/Tabish-P/Reorderly/issues/5)

### v0.2 — Forecasting, Quantiles & Backtests

Planned. Issues will be filed under the [v0.2](https://github.com/Tabish-P/Reorderly/issues?q=label%3Av0.2) label.

### v0.3 — Anomalies & Evaluated LLM Assistant

Planned. Issues will be filed under the [v0.3](https://github.com/Tabish-P/Reorderly/issues?q=label%3Av0.3) label.

### v1.0 — Streamlit UI, Live Demo & Launch

Planned. Issues will be filed under the [v1.0](https://github.com/Tabish-P/Reorderly/issues?q=label%3Av1.0) label.

## Docs

- [Product spec](docs/SPEC.md)
- [Milestones and ticket backlog](docs/MILESTONES.md)
- [Architecture decision records](docs/adr/README.md)

## Quick start

Install [uv](https://docs.astral.sh/uv/) and Python 3.12, then:

```bash
uv sync
uv run pytest
```

## Development

CI runs these checks. Locally:

```bash
uv sync --locked
make lint
make typecheck
make test
```

`make lint` runs `uv run ruff check .` and `uv run ruff format --check .`. `make typecheck` runs `uv run mypy`. `make test` runs `uv run pytest`.

`make data` downloads and verifies the UCI Online Retail II workbook, then builds `data/reorderly.db` and `data/data_quality_report.md` (the `data/` directory is git-ignored).

## Dataset

Retail history comes from the UCI Online Retail II dataset:

> Chen, D. (2012). Online Retail II. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D

The dataset is used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is not stored in this repository. A later change will add a download script.

## AI-assisted development

AI coding agents help write code. Tabish reviews, tests, and is accountable for every change.

## License

Released under the MIT License. See [LICENSE](LICENSE).
