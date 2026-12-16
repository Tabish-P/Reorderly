# Reorderly — v1 Product Spec

*Status: approved · Owner: Tabish · Target: 4-week MVP (Mon 2026-12-14 → mid-January 2027)*

## Thesis

> I measured whether ML forecasting beats naive baselines on real retail data, and shipped the result as a deployed decision-support tool with an evaluated LLM assistant.

Reorderly is a read-only decision-support app for small retailers. It forecasts weekly demand per product (with uncertainty), turns those forecasts into reorder points, flags unusual sales spikes and drops, and lets the user ask questions in plain English. The assistant answers only from data returned by typed, read-only tools.

## Target user and questions answered

**Target user:** an owner or buyer at a small independent retailer or online shop who orders stock weekly and currently relies on gut feel or a spreadsheet average.

| Question | Reorderly answer | Where it shows |
| --- | --- | --- |
| How much of this product will I sell next week, and how sure are we? | Weekly forecast with P10/P50/P90 from rolling-origin-tested models | SKU forecast chart with 80% band |
| When and how much should I reorder? | Reorder point and safety stock from P90 lead-time demand, given lead time and service level | Reorder table + CSV export |
| Did anything unusual happen in sales? | Per-SKU spike/drop flags with a plain-language reason ("3.1× a typical Tuesday") | Anomaly feed |
| Why is this product flagged / what should I order? | Natural-language answer grounded in tool results, with the tool calls shown as citations | Assistant chat panel |

## Scope of v1

- Real public data: UCI Online Retail II (see [ADR-001](adr/ADR-001-dataset.md); gross-demand cleaning in [ADR-002](adr/ADR-002-returns-and-cleaning.md)), loaded by a download script into SQLite.
- Honest rolling-origin backtests: naive, seasonal-naive and moving-average baselines vs. `statsforecast` (ETS/AutoARIMA) and LightGBM.
- Probabilistic forecasts (P10/P50/P90) → reorder point and safety stock.
- Per-SKU anomaly detection benchmarked on injected anomalies.
- Read-only LLM assistant with a 30–40 question eval suite and an offline mock for CI.
- Streamlit dashboard + chat, Dockerised, with a public read-only demo.

## Non-goals for v1 (deferred to v1.1+)

- Transactional POS / sales ingestion (`POST /ingest`, idempotent writes).
- Full inventory-policy simulation (replaying history to compare stockout and holding costs).
- Spike-aware re-forecasting loop (adjusting forecasts after anomaly flags).
- Receipt / delivery-note OCR.
- Multi-store hierarchy.
- Also out of scope: authentication/multi-user accounts, write actions by the assistant, live stock-on-hand tracking (v1 asks the user for current stock or assumes a configurable input), and any claim that the models generalise beyond this dataset.

## Architecture and stack

```
 UCI Online Retail II (.xlsx, CC BY 4.0)
        │  make data  (download + checksum + schema check)
        ▼
 ┌──────────────┐     ┌────────────────────┐
 │ ETL + data-  │────▶│ SQLite             │
 │ quality      │     │ raw_lines,         │
 │ report       │     │ daily_sku_sales,   │
 └──────────────┘     │ forecasts,         │
                      │ anomalies,         │
                      │ backtest_results   │
                      └─────────┬──────────┘
                                │
        ┌───────────────────────┼────────────────────────┐
        ▼                       ▼                        ▼
 ┌──────────────┐      ┌────────────────┐      ┌─────────────────┐
 │ Forecasting  │      │ Anomaly        │      │ Reorder         │
 │ baselines,   │─────▶│ detection      │      │ P90 lead-time   │
 │ ETS/ARIMA,   │      │ (residuals +   │      │ demand → ROP,   │
 │ LightGBM     │      │ robust z / IF) │      │ safety stock    │
 │ P10/P50/P90  │      └────────────────┘      └─────────────────┘
 └──────┬───────┘               │                        │
        └───────────────┬───────┴────────────────────────┘
                        ▼
              ┌───────────────────┐        ┌──────────────────────────┐
              │ FastAPI (read-    │───────▶│ Read-only LLM tool layer │
              │ only JSON API)    │        │ get_forecast,            │
              └─────────┬─────────┘        │ get_reorder,             │
                        │                  │ get_anomalies,           │
                        ▼                  │ get_sales_summary        │
              ┌───────────────────┐        └────────────┬─────────────┘
              │ Streamlit UI      │◀────────────────────┘ assistant endpoint
              │ charts · anomalies│   (provider abstraction + offline mock)
              │ · reorder · chat  │
              └───────────────────┘
                        │  Docker
                        ▼
              Public read-only demo (rate limits, LLM budget cap)
```

| Layer | Choice |
| --- | --- |
| Language / env | Python 3.12, `uv`, `pyproject.toml`, src layout |
| Storage | SQLite (single file, rebuilt by `make data`) |
| Data / ETL | pandas + openpyxl; scripted download, checksum pinned |
| Forecasting | `statsforecast` (ETS, AutoARIMA), LightGBM (global model, quantile objective) |
| Anomalies | STL / seasonal residuals + robust z-score or Isolation Forest |
| API | FastAPI (read-only endpoints) |
| LLM | Provider abstraction; deterministic offline mock for CI and no-key demos |
| UI | Streamlit (calls FastAPI or the service layer directly) |
| Quality | pytest, ruff, mypy; GitHub Actions CI |
| Packaging | Docker / docker compose |

## Engineering and evaluation bar

1. **Leakage-proof backtests.** Rolling-origin evaluation: at each origin, models see only data up to that date. A unit test asserts no future rows are visible. Metrics: **WAPE, MASE, bias**, overall and per SKU, for every model on identical origins.
2. **Report where ML loses.** The README results table includes SKU segments (e.g. intermittent / low-volume products) where baselines win. Results are reproducible with `make backtest`.
3. **Calibrated intervals.** Empirical coverage of the nominal 80% interval (P10–P90) must fall within **70–90%** on the backtest, reported overall and per segment.
4. **Anomaly benchmark.** Precision and recall on **injected** anomalies (spikes, drops, level shifts) at a stated threshold, with the threshold choice justified in ADR-003. Injected anomalies are for evaluation only and are labelled as such.
5. **LLM evals.** A suite of **30–40 questions** scoring tool-selection accuracy, numerical groundedness (every number traceable to a tool result), and refusal of destructive or out-of-scope requests, including prompt injection via product names. CI runs the suite against the deterministic mock; real-model scores are produced manually and published in the README with model name and date.
6. **Reproducibility and hygiene.** One-command setup; no raw data, databases or secrets in git; dataset attribution per CC BY 4.0; CI green on every PR.
7. **Transparent AI-assisted development.** The README states plainly how AI coding assistants were used and what Tabish reviewed, tested and verified himself. Commit, issue and PR history is real and never backdated.

## Success criteria for v1.0

- Public demo URL works without login; every screen loads from real UCI-derived data.
- README answers *what, why, results, how to run, limitations* in about two minutes, with the backtest table, coverage figure, anomaly precision/recall and LLM eval scores.
- All 16 tickets closed through small PRs with green CI; ADRs 001–003 merged.