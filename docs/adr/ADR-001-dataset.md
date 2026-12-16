# ADR-001: Use UCI Online Retail II as the v1 dataset

- **Status:** Accepted (2026-12-13)
- **Date:** 2026-12-12
- **Deciders:** Tabish

## Context

Reorderly's core claim is that it measures forecasting quality on **real** retail data. The dataset therefore has to be (a) real transaction history, (b) clearly licensed for reuse and redistribution of derived results in a public repo and public demo, (c) downloadable without an account, and (d) small enough to process on a laptop in SQLite, but rich enough for per-SKU weekly forecasting, anomaly detection and a demo.

## Decision

Use **Online Retail II** from the UCI Machine Learning Repository (dataset ID 502).

### Verified metadata (checked 2026-12-12)

| Item | Verified value |
| --- | --- |
| Dataset page | https://archive.ics.uci.edu/dataset/502/online+retail+ii |
| Download (page button) | https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip (45,622,418 bytes; contains `online_retail_II.xlsx`, 45,622,278 bytes) |
| Legacy direct file | https://archive.ics.uci.edu/ml/machine-learning-databases/00502/online_retail_II.xlsx (HTTP 200) |
| Python loader | `from ucimlrepo import fetch_ucirepo; fetch_ucirepo(id=502)` |
| SHA-256 of `online_retail_II.xlsx` | `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980` |
| Format | One Excel workbook, two sheets: `Year 2009-2010` (525,461 rows) and `Year 2010-2011` (541,910 rows); 1,067,371 rows total |
| Date range | 2009-12-01 07:45 to 2011-12-09 12:50 (as stated on the page: 01/12/2009 to 09/12/2011) |
| Donated | 2019-09-20 |
| Description (page) | "a UK-based and registered, non-store online retail"; "mainly sells unique all-occasion gift-ware. Many customers of the company are wholesalers." |

**Licence, as stated on the UCI page:**

> "This dataset is licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license."
> "This allows for the sharing and adaptation of the datasets for any purpose, provided that the appropriate credit is given."

Licence URL linked from the page: https://creativecommons.org/licenses/by/4.0/legalcode

**Official citation, as shown on the UCI page:**

> Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D.

### Schema

The UCI page names the variables *InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country*. The downloaded workbook uses slightly different headers:

| Workbook column | UCI variable | Type in file | Meaning |
| --- | --- | --- | --- |
| `Invoice` | InvoiceNo | text | 6-digit invoice number; a leading `C` marks a cancellation |
| `StockCode` | StockCode | text | Product code (usually 5 digits, often with a letter suffix) |
| `Description` | Description | text | Product name |
| `Quantity` | Quantity | integer | Units per invoice line |
| `InvoiceDate` | InvoiceDate | datetime | Transaction timestamp |
| `Price` | UnitPrice | float | Unit price in GBP (£) |
| `Customer ID` | CustomerID | float (nullable) | Customer number |
| `Country` | Country | text | Customer country (43 distinct) |

### Known data quirks (counted on the downloaded file)

| Quirk | Count / detail |
| --- | --- |
| **Overlapping sheets** | Both sheets contain 2010-12-01 08:26 → 2010-12-09 20:01: the same 1,088 invoices and 22,523 rows appear in each sheet. Naively concatenating double-counts about 9 days. |
| Cancelled invoices (`C…`) | 19,494 rows |
| `A…` invoices | 6 rows, all `StockCode = B`, "Adjust bad debt", with very large ± prices |
| Negative quantities | 22,950 rows; 3,457 of them are **not** on `C` invoices (descriptions like "check", "damages", "damaged", "missing", "?") |
| Zero / negative prices | 6,207 rows with price ≤ 0; 5 with price < 0 (the bad-debt adjustments) |
| Missing `Customer ID` | 243,007 rows (22.8%) |
| Missing `Description` | 4,382 rows |
| Exact duplicate rows | 34,335 |
| Non-product stock codes | e.g. `POST` (postage), `DOT` (dotcom postage), `C2` (carriage), `M` (manual), `D` (discount), `S` (samples), `B` (adjust bad debt), `BANK CHARGES`, `AMAZONFEE`, `CRUK` (commission), `ADJUST`/`ADJUST2`, `TEST001`/`TEST002`, `GIFT_0001_*` (gift vouchers), `PADS`. `DCGS*` codes are real products with non-standard codes. |
| Days with no transactions | 135 of 739 calendar days; 104 are Saturdays (only 2009-12-05 has Saturday sales). The rest are mostly Christmas/New Year closures and UK bank holidays. |
| Code variants | 3,371 rows have stock codes ending in a lowercase letter; descriptions are not consistent per code (5,305 codes vs 5,698 descriptions). |

## Data handling policy

1. **Download script only. No raw data in git.** `make data` downloads the zip, checks the pinned SHA-256, extracts `online_retail_II.xlsx` into `data/raw/` (git-ignored), and builds the SQLite database. `.gitignore` excludes `data/` and `*.db`. CI uses a tiny synthetic fixture with the same schema, never the real file.
2. **Attribution.** README and demo footer credit the dataset with the citation above and link to CC BY 4.0. Derived tables we publish (e.g. backtest CSVs) carry the same attribution.
3. **Report, don't silently drop.** Every cleaning rule produces a row in a generated `data_quality_report.md` with counts before and after, and each rule has a unit test on a small fixture:
   - De-duplicate the overlapping sheet window explicitly and report how many rows were removed.
   - **Cancellations and returns** ( `C` invoices, negative quantities): kept in the raw table with a flag; excluded from gross demand with counts reported. The net-vs-gross choice is documented in [ADR-002](ADR-002-returns-and-cleaning.md).
   - **Negative or zero prices, `A` invoices, bad-debt adjustments:** flagged and reported.
   - **Non-product codes** (postage, fees, discounts, vouchers, test products, manual adjustments): flagged via an explicit, reviewed list in config, reported, and excluded from SKU demand. Unrecognised non-standard codes are listed for review rather than dropped automatically.
   - **Missing `Customer ID`:** reported only. It does not matter for SKU-level demand, so those rows are kept.
   - **Missing days:** the daily SKU series is built on a full calendar. Closed days (Saturdays, holidays) are recorded as *closed* rather than treated as zero demand or as missing data, and the list of no-transaction days is in the report.
   - **Duplicate rows:** counted and reported. Exact duplicates are dropped (first row kept); the risk that some are genuine repeat scans is recorded in [ADR-002](ADR-002-returns-and-cleaning.md).
4. **Stock-code normalisation.** Codes are upper-cased and trimmed for grouping; the mapping is recorded in the report.

## Alternatives considered

| Option | Why not for v1 |
| --- | --- |
| **Synthetic data** | Easy and licence-free, but the generator plants the patterns the models then find, so backtests prove little. It also undercuts the "real retail data" claim. Used only for tiny test fixtures. |
| **Kaggle M5 (Walmart)** | Large, hierarchical daily sales for 10 stores, which suits a multi-store scope that is explicitly out of v1. Requires a Kaggle account to download, and use is governed by competition rules rather than an open licence, which complicates redistribution in a public demo. Possible v1.1+ extension. |
| **Kaggle Corporación Favorita** | Real grocery sales, but very large, account-gated, and likewise under competition rules. Too heavy for a 4-week laptop-scale MVP. |

*Note: Kaggle rules pages render client-side and were not re-verified line by line for this ADR; check them before any future use of M5 or Favorita.*

## Consequences

- **Positive:** open CC BY 4.0 licence, no account needed, reproducible download with a pinned checksum, two years of real transactions, and realistic messiness that makes the data-quality report a visible engineering asset.
- **Negative / risks:**
  - It is one UK online gift wholesaler, not a corner shop; results are framed as "on this dataset", not general retail truth.
  - No stock-on-hand, lead-time or cost data, so reorder points use user-supplied or configurable lead time and service level, and inventory simulation stays out of v1.
  - Wholesale bulk orders create spikes; this is useful for anomaly detection but must be handled honestly in evaluation.
  - Many SKUs are intermittent, so ML may lose to baselines on part of the catalogue. This will be reported, not hidden.
  - The Saturday-closed pattern means weekly aggregation is the natural grain; daily models must respect closed days.