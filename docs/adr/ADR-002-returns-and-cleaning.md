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
| Bias | One-off mistaken orders stay in demand until handled separately (see below) | Lagged returns create artificial dips and understate the week the order was placed |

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

### (d) Large mistaken orders remain in demand

Excluding the cancellation means a large order entered by mistake stays in gross demand. Two examples already in this dataset:

- SKU `23843`, 80,995 units, invoice `581483`
- SKU `23166`, 74,215 units, invoice `541431`

These spikes are a known limitation. They will be handled in a follow-up before backtests. Until then, forecasts and error metrics on those SKUs are not trustworthy.

## Consequences

- Forecasting and reorder points see gross order demand. Return volume is reported beside the series, not subtracted in the week the return was booked.
- The `"net"` policy remains available for comparison. It is not the default.
- Backtests should wait until the mistaken-order spikes in (d) are handled. Weekly models must respect `open_days` as described in (c), and readers of "0 unexplained gaps" should remember (b).
