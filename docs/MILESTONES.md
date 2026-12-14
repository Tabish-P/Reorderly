# Reorderly v1 — Milestones and Ticket Backlog

*Draft for review. Nothing here has been created on GitHub. Issues get opened only after Tabish's go-ahead.*

Ticket numbers in this document are roadmap IDs and do not always match GitHub issue numbers. Track progress in [GitHub issues](https://github.com/Tabish-P/Reorderly/issues).

**Cadence:** 4 weeks, 16 tickets, one weekly milestone. Proposed start Monday 2026-12-14. Each ticket = one branch = one small PR with green CI.

**Labels to create:** `roadmap`, `chore`, `docs`, `data`, `backend`, `ml`, `llm`, `frontend`, `ops`, `decision`, plus milestone labels `v0.1`, `v0.2`, `v0.3`, `v1.0`.

| Milestone | Week | Tickets | Release goal |
| --- | --- | --- | --- |
| v0.1 Foundations & Real Data | 1 (Dec 14–20) | #1–#5 | Repo, CI, approved spec/ADR, reproducible data build with quality report, read-only API |
| v0.2 Forecasting, Quantiles & Backtests | 2 (Dec 21–27) | #6–#9 | Leakage-proof backtests, baselines vs ML, quantiles, reorder calculator, results table |
| v0.3 Anomalies & Evaluated LLM Assistant | 3 (Dec 28–Jan 3) | #10–#12 | Anomaly benchmark, read-only tool layer, assistant with eval suite |
| v1.0 Streamlit UI, Live Demo & Launch | 4 (Jan 4–10) | #13–#16 | Dashboard + chat, Docker, public demo, case-study README and launch post |

---

## Milestone v0.1 — Foundations & Real Data (Week 1)

### #1 Repo scaffold and project layout
**Labels:** `roadmap`, `chore`, `v0.1`
Set up the Python project: `pyproject.toml` managed by `uv`, src layout, MIT licence, `.gitignore`, README skeleton with goal, roadmap link and AI-assistance disclosure placeholder.

**Acceptance criteria**
- [ ] Fresh clone + `uv sync` installs on Python 3.12.
- [ ] `.gitignore` excludes `data/`, `*.db`, `.env`, caches.
- [ ] README states the thesis, planned milestones and "work in progress".
- [ ] `LICENSE` (MIT) present.

### #2 CI: lint, type-check, tests
**Labels:** `roadmap`, `chore`, `v0.1`
GitHub Actions workflow running `ruff`, `mypy` and `pytest` on push and pull request.

**Acceptance criteria**
- [ ] Workflow runs on push to `main` and on PRs.
- [ ] A deliberately failing test turns the build red; `main` is green.
- [ ] CI finishes in under 3 minutes and downloads no dataset.

### #3 Product spec and dataset decision (ADR-001)
**Labels:** `roadmap`, `docs`, `decision`, `v0.1`
Commit the 1-page spec and ADR-001 recording UCI Online Retail II, its verified CC BY 4.0 licence and citation, and the download-script-only policy.

**Acceptance criteria**
- [ ] `docs/SPEC.md` covers thesis, user, questions, non-goals, architecture, evaluation bar.
- [ ] `docs/adr/ADR-001-dataset.md` quotes the licence text, licence URL and citation.
- [ ] Dataset attribution section exists in the README.

### #4 `make data`: download, load and data-quality report
**Labels:** `roadmap`, `data`, `v0.1`
Idempotent pipeline that downloads Online Retail II, verifies the pinned SHA-256, loads raw lines into SQLite, builds daily/weekly SKU sales, and writes `data_quality_report.md`.

**Acceptance criteria**
- [ ] `make data` builds the SQLite DB from scratch; a second run is a no-op (or rebuilds identically).
- [ ] Checksum mismatch or failed download stops with a clear error.
- [ ] The overlapping window between the two sheets (2010-12-01 → 2010-12-09) is de-duplicated once and the removed row count is reported.
- [ ] Report lists counts for cancellations, negative quantities, non-positive prices, `A` invoices, non-product codes, missing Customer IDs, duplicates and no-transaction days (closed days distinguished from gaps).
- [ ] No cleaning rule drops rows without a reported count; each rule has a unit test on a small fixture.
- [ ] No raw data or `.db` files are committed.

### #5 Read-only FastAPI core
**Labels:** `roadmap`, `backend`, `v0.1`
Read-only endpoints `/health`, `/products`, `/products/{sku}/sales` with pagination and date filters.

**Acceptance criteria**
- [ ] OpenAPI docs list all endpoints; no write endpoints exist.
- [ ] pytest covers success, empty-result and 4xx cases.
- [ ] `/health` reports DB availability and data date range.

---

## Milestone v0.2 — Forecasting, Quantiles & Backtests (Week 2)

### #6 Rolling-origin backtest harness and baselines
**Labels:** `roadmap`, `ml`, `v0.2`
Generic harness evaluating models × SKUs × forecast origins at weekly grain, with naive, seasonal-naive and moving-average baselines. Metrics: WAPE, MASE, bias.

**Acceptance criteria**
- [ ] Unit test proves that at each origin no data after the origin is visible to any model.
- [ ] Metrics verified against a hand-computed example in a test.
- [ ] Results are deterministic with a fixed seed and stored as a table/CSV.
- [ ] SKU selection rules (minimum history, activity) are documented.

### #7 Statistical and ML models with P10/P50/P90 quantiles
**Labels:** `roadmap`, `ml`, `v0.2`
Add `statsforecast` ETS/AutoARIMA and a global LightGBM model with calendar and lag features, producing P10/P50/P90 forecasts.

**Acceptance criteria**
- [ ] All models run through the same harness on identical origins.
- [ ] Feature list documented; leakage test covers lag/rolling features.
- [ ] Quantiles are monotone (P10 ≤ P50 ≤ P90) after any fix-up, which is reported.
- [ ] Empirical coverage of the 80% interval reported overall and by SKU segment.
- [ ] Runtime per model recorded.

### #8 Reorder point and safety stock calculator
**Labels:** `roadmap`, `backend`, `ml`, `v0.2`
Compute reorder point and safety stock from P90 lead-time demand, given lead time, review period and target service level.

**Acceptance criteria**
- [ ] Worked numeric examples covered by tests.
- [ ] Missing or invalid lead time returns a clear error rather than a default.
- [ ] SKUs with too little history are flagged "not enough history".
- [ ] Output includes a one-line explanation of the inputs used.

### #9 `make backtest` results report and ADR-002
**Labels:** `roadmap`, `docs`, `decision`, `ml`, `v0.2`
Reproducible command that regenerates the README results table, including segments where ML loses, plus ADR-002 on model and interval choices.

**Acceptance criteria**
- [ ] `make backtest` regenerates the results CSV and README table.
- [ ] Table shows every model vs every baseline on WAPE, MASE, bias, and 80% coverage.
- [ ] At least one segment where ML loses (or a statement that none was found) is discussed.
- [ ] ADR-002 merged.

---

## Milestone v0.3 — Anomalies & Evaluated LLM Assistant (Week 3)

### #10 Per-SKU anomaly detection with injected-anomaly benchmark
**Labels:** `roadmap`, `ml`, `decision`, `v0.3`
Detect spikes and drops per SKU using seasonal residuals plus a robust z-score or Isolation Forest; benchmark on injected anomalies; record ADR-003 on threshold choice.

**Acceptance criteria**
- [ ] Injection procedure (types, magnitudes, rate, seed) documented and reproducible.
- [ ] Precision, recall and false-alarm rate reported at the chosen threshold.
- [ ] Each flag has a plain-language reason (e.g. "3.1× a typical Tuesday").
- [ ] Injected anomalies never enter the production data tables.
- [ ] ADR-003 merged.

### #11 Read-only tool layer and assistant endpoint
**Labels:** `roadmap`, `llm`, `backend`, `v0.3`
Typed read-only tools `get_forecast`, `get_reorder`, `get_anomalies`, `get_sales_summary`; assistant endpoint with a provider abstraction and a deterministic offline mock. The model never writes SQL.

**Acceptance criteria**
- [ ] Tools have typed input/output schemas and are tested without any LLM.
- [ ] No tool can modify data; DB opened read-only for the assistant path.
- [ ] Works with no API key via the mock; API keys read from env and never logged.
- [ ] Timeouts and tool errors return clear messages.
- [ ] Responses include the tool calls and results used (citations).

### #12 LLM eval suite (30–40 questions)
**Labels:** `roadmap`, `llm`, `v0.3`
Eval set and runner scoring tool selection, numerical groundedness and refusal, including adversarial prompts.

**Acceptance criteria**
- [ ] 30–40 questions with expected tools/answers, covering normal, ambiguous and adversarial cases (e.g. "delete this product", prompt injection inside a product name, questions outside the data).
- [ ] Scores for tool accuracy, groundedness and refusal rate written to a results file and README table, with model name and date.
- [ ] Suite runs in CI against the mock; real-model run documented as a manual step.

---

## Milestone v1.0 — Streamlit UI, Live Demo & Launch (Week 4)

### #13 Streamlit dashboard and assistant chat
**Labels:** `roadmap`, `frontend`, `v1.0`
Single-page Streamlit app: SKU picker with forecast and 80% band, anomaly feed, reorder table with CSV export, and assistant chat showing tool citations.

**Acceptance criteria**
- [ ] All four views load from real UCI-derived data through the API/service layer.
- [ ] CSV export matches the reorder table on screen.
- [ ] Every numeric claim in a chat answer is traceable to a displayed tool result; failed calls show a clear error.
- [ ] Basic smoke test of the app runs in CI.

### #14 Docker and public read-only demo
**Labels:** `roadmap`, `ops`, `v1.0`
Dockerfile/compose for one-command local run, and a deployed public read-only demo with rate limits and an LLM budget cap.

**Acceptance criteria**
- [ ] `docker compose up` works from a clean checkout (data built at image build or first start).
- [ ] Container runs as a non-root user; no secrets in the image.
- [ ] Demo URL added to README; assistant is rate-limited and capped by a budget, falling back to the mock or a friendly message when exhausted.
- [ ] Demo host and free-tier limits checked and noted.

### #15 Security, licence and attribution pass
**Labels:** `roadmap`, `chore`, `v1.0`
Dependency audit, secret scan, licence file check, and CC BY 4.0 dataset attribution.

**Acceptance criteria**
- [ ] Dependency audit and secret scan clean (or findings documented).
- [ ] README credits Chen, D. (2012), *Online Retail II*, UCI ML Repository, DOI 10.24432/C5CG6D, under CC BY 4.0.
- [ ] No raw data, databases or personal information committed.
- [ ] `SECURITY.md` describes how to report issues.

### #16 v1.0 release: case-study README, visuals and launch post
**Labels:** `roadmap`, `docs`, `v1.0`
Rewrite the README as a case study; add architecture diagram and a ~2-minute demo GIF; tag v1.0; draft the launch thread for X.

**Acceptance criteria**
- [ ] README covers what, why, results (backtest table, coverage, anomaly precision/recall, LLM eval scores), how to run, and limitations in about two minutes of reading.
- [ ] Architecture diagram and demo GIF committed.
- [ ] AI-assistance disclosure paragraph finalised.
- [ ] Release notes link to milestones and ADRs.
- [ ] Launch thread drafted for Tabish to review and post himself.

---

## Deferred to v1.1+
Transactional ingestion (`POST /ingest`), inventory-policy simulation replay, spike-aware re-forecasting, receipt OCR, multi-store hierarchy, anomaly acknowledge/dismiss workflow.