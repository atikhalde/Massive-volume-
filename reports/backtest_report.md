# Backtest Report — SIGACHI 5m Sample (18 Dec 2026)

Generated from `data/sigachi_sample_5m.csv` using the updated execution rules (`volscan backtest --csv data/sigachi_sample_5m.csv --timeframe 5m --out reports/sigachi_sample_5m`).

**Deliverables:**
- **PDF Report:** `reports/sigachi_sample_5m/backtest_report.pdf` (includes KPI cards, charts, accuracy diagnostics, MFE/MAE analysis, granular breakdowns, and trade log)
- **Raw Metrics:** `reports/sigachi_sample_5m/metrics.json`
- **Trade Log:** `reports/sigachi_sample_5m/trades.csv`

## Strategy & Execution Rules

| Parameter | Value |
| --- | --- |
| Timeframe | `5m` |
| Entry Rule | Completed 5-minute massive-volume breakout candle **close** |
| Stop Loss (SL) | Entry candle low − `0.02%` buffer (`--sl-buffer 0.02`) |
| TP1 Target | `1:2` Risk-to-Reward (`--tp1-rr 2.0`), `50%` partial booked (`--tp1-partial 0.5`) |
| Trailing Target | Trail remaining position until any 5m candle **closes below EMA9** (`--trail-ema 9`) |
| EOD Exit | Exit remaining position at session close if SL / EMA9 trail not hit |
| Minimum RVOL | `3.0x` median baseline (`--rvol 3`, current bar excluded) |
| Breakout Lookback | `12` prior bars + `0.1%` buffer (`--lookback 12`) |
| Session VWAP Filter | Required (`close > session VWAP`) |
| Round-Trip Cost | `20 bps` (`0.20%`) |

## Summary Metrics

| Metric | Value |
| --- | --- |
| Total Signals / Executed Trades | `5` / `1` |
| Net Win Rate (Gross Win Rate) | `100.00%` (`100.00%`) |
| TP1 (1:2) Accuracy / Hit Rate | `100.00%` (`1 / 1`) |
| Directional Accuracy (MFE ≥ 0.5R) | `100.00%` |
| Total Gross / Net Return | `+5.98%` / `+5.78%` |
| Expectancy per Trade | `+5.78%` (`+2.74R`) |
| Avg MFE / Avg MAE | `+10.59% (+5.02R)` / `0.00% (0.00R)` |
| Capture Efficiency | `54.59%` |
| Exit Mix | `1` EOD (after TP1 hit; 5m close never dropped below EMA9), `0` EMA9 trail, `0` SL |

## Trade Log

| Symbol | Entry (IST) | Exit (IST) | Entry (₹) | SL (₹) | TP1 (₹) | Runner Exit (₹) | Blended Exit (₹) | TP1 Hit | Exit Reason | RVOL | Net Return | Net R | MFE / MAE (R) | Bars |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SIGACHI | 2026-12-18 14:20 | 2026-12-18 15:30 | 27.75 | 27.16 | 28.92 | 29.90 | 29.41 | Yes (14:30) | `eod` | 20.5x | +5.78% | +2.74R | +5.02 / 0.00 | 14 |

## Optimizing Further on Your Full Dataset

Use `volscan optimize` locally after downloading multi-session NSE data to test SL buffers, TP1 multiples, partial booking fractions, RVOL tiers, and trailing EMA periods:

```bash
volscan optimize --csv data/nse_5m.csv --timeframe 5m \
  --rvol-grid 2,3,4,5 \
  --sl-buffer-grid 0.02,0.05,0.10 \
  --tp1-rr-grid 1.5,2.0,3.0 \
  --tp1-partial-grid 0.0,0.5,1.0 \
  --trail-ema-grid 9,15,20 \
  --rank-by expectancy_r \
  --out runs/optimize-5m
```
