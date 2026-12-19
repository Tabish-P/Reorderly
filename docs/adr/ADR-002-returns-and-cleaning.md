# ADR-002: Exclude returns from demand and record cleaning limits

- **Status:** Accepted
- **Date:** 2026-12-15
- **Deciders:** Tabish

## Context

[ADR-001](ADR-001-dataset.md) chose UCI Online Retail II and required every cleaning rule to be counted in a data-quality report. It left two choices to be written down once the pipeline existed: whether cancellations and returns count as demand (net vs gross), and whether exact duplicate lines are kept or dropped. `src/reorderly/data/` now implements those choices. This ADR records the decision, the trade-off against netting, and limits that downstream forecasting must not ignore.

## Decision

**Use gross demand.** Returns and cancellations are excluded from demand and reported separately.

- Lines on `C` invoices, and lines with a negative quantity, stay in `raw_lines` and are omitted from `sales_lines`.
- `CleaningConfig.returns_policy` defaults to `"exclude"`. `C`-invoice rows and units, and non-`C` non-positive quantities, are counted in `data/data_quality_report.md`.
- Daily and weekly series sum the remaining sale lines. They measure gross customer orders, not net sales.

`returns_policy="net"` is implemented so the alternative can be compared. It keeps `C` invoices in `sales_lines`, so a later sum nets each return against sales. `make data` does not use it.

### Trade-off against netting

| | Gross demand (`exclude`, chosen) | Netting (`net`) |
| --- | --- | --- |
| What the series is | Demand signal: units customers ordered | Net sales: orders minus returns |
| Timing | The sale week keeps the order | The return often lands in a later week |
| Bias | Mistaken orders reversed within the matching window are flagged and removed from demand (see (d)) | Lagged returns create artificial dips and understate the week the order was placed |

A reorder point needs the demand signal. Net sales answer a different question. Because returns lag the original sale, subtracting them in the return week biases weekly models: the sale week stays high and a later week goes negative or near zero for a reason that is not a change in ordering. Gross demand keeps that signal intact and leaves return volume in the quality report.

## Further notes

### (a) Exact duplicate lines

Exact duplicate lines (the same eight business columns) are dropped, keeping the first row in `(source_sheet, source_row)` order. ADR-001 required this keep-or-drop choice to be explicit, because identical lines can be legitimate repeat scans rather than file errors. On this dataset the rule removes 11,731 rows, 1.10% of raw lines, so some genuine repeat scans may be under-counted. The cross-sheet overlap rule does not drop within-sheet duplicates; only this later rule does.

### (b) Closed days and "0 unexplained gaps"

The closed-day holiday list in `src/reorderly/data/config.py` (`CleaningConfig.known_closed_holidays`) was set from the observed no-sales days: UK bank holidays and the Christmas / New Year shutdowns. A report of 0 unexplained gaps is partly by construction. A silent day that was added to that list is classified as `closed_holiday`, not `unexplained_gap`.

### (c) Weekly series are not a gap-free index

`weekly_sku_sales` uses Monday–Sunday weeks, but the weeks are not a uniform sequence:

- the first and last weeks are partial (sales run from Tuesday 2009-12-01 through Friday 2011-12-09);
- holiday weeks are short;
- 2 fully closed weeks are skipped and do not appear as rows.

Downstream code must use `open_days` and `week_start`. It must not treat row order as consecutive calendar weeks, and it must not assume every week has the same number of selling days.

### (d) Mistaken order/cancel pairs are flagged before demand aggregates

Excluding cancellations would otherwise leave a mistaken order in gross demand. After `sales_lines` is built, and before daily and weekly aggregates, the pipeline flags a sale when all of the following hold:

- same normalized SKU and the same present customer ID (two missing IDs do not match);
- a `C`-invoice cancellation whose absolute quantity is at least **80%** of the order quantity;
- the cancellation timestamp is strictly after the order and within **60 minutes**;
- the order quantity is at least **1** (every order size is in scope).

Identical cancellation lines in `raw_lines` are collapsed before matching. Each remaining cancel line and each sale line is used at most once. If several earlier orders qualify, the cancel takes the nearest earlier order; equal timestamps use the earlier `(source_sheet, source_row)`.

Matched sales stay in `sales_lines` with `mistaken_order = 1` and the matched cancellation invoice and timestamp. Aggregates skip those rows. A partial cancel that meets the 80% bar excludes the whole order. A SKU whose every sale is flagged, including SKU `23843`, is omitted from `daily_sku_sales` and `weekly_sku_sales`. `raw_lines` is unchanged.

The 60-minute window covers the two known mistakes (12 and 16 minutes) and a same-morning correction, while leaving lagged returns such as SKU `84347` (28 days) in the sale week. The step runs only under the default `returns_policy="exclude"`. Under `"net"`, cancellations already remain in `sales_lines`.

The two known cases are flagged and removed from demand:

- SKU `23843`, 80,995 units, invoice `581483`, cancelled by `C581484` after 12 minutes
- SKU `23166`, 74,215 units, invoice `541431`, cancelled by `C541433` after 16 minutes

## Consequences

- Forecasting and reorder points see gross order demand. Return volume is reported beside the series, not subtracted in the week the return was booked.
- The `"net"` policy remains available for comparison. It is not the default. Mistaken-order flagging is not applied under `"net"`.
- Backtests can now use the cleaned daily and weekly series. Weekly models must respect `open_days` as described in (c), and readers of "0 unexplained gaps" should remember (b).
