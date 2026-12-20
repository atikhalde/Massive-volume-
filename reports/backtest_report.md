# Backtest Report — SIGACHI 5m Sample (18 Dec 2026)

Generated from `data/sigachi_sample_5m.csv` using the default research configuration (`volscan backtest --csv data/sigachi_sample_5m.csv --timeframe 5m --out reports/sigachi_sample_5m --rvol 3`).

Raw artifacts:
- `reports/sigachi_sample_5m/metrics.json`
- `reports/sigachi_sample_5m/trades.csv`

## Strategy & Backtest Parameters

| Parameter | Value |
| --- | --- |
| Timeframe | `5m` |
| Minimum RVOL (`--rvol`) | `3.0x` median baseline (current bar excluded) |
| Breakout lookback (`--lookback`) | `12` prior bars |
| Breakout buffer (`--breakout-buffer`) | `0.1%` above prior range high |
| Volume baseline (`--baseline-bars`) | `20` bars (same-clock-slot prior-session baseline when available, rolling fallback) |
| Session VWAP filter | Required (`close > session VWAP`) |
| Minimum price (`--min-price`) | `₹5.00` |
| Entry rule | Next bar open after completed signal candle |
| ATR period / Stop / Target | `14` / `1.5x ATR` / `3.0x ATR` (stop-first if both touched in same bar) |
| Max holding bars | `12` bars (one open trade per symbol/timeframe) |
| Round-trip cost (`--cost-bps`) | `20 bps` (`0.20%`) |

## Summary Metrics

| Metric | Value |
| --- | --- |
| Trades | `2` |
| Win rate | `100.0%` (`2 / 2`) |
| Average gross return | `+1.84%` |
| Average net return (after 20 bps cost) | `+1.64%` |
| Total net return (sum of trade returns) | `+3.28%` |
| Median net return | `+1.64%` |
| Best trade net return | `+2.50%` |
| Worst trade net return | `+0.78%` |
| Average holding period | `6.0 bars` (`30 min`) |
| Exits | `1` target, `1` timeout, `0` stop |

## Trade Log

| # | Symbol | Signal Time (IST) | Entry Time (IST) | Exit Time (IST) | Entry (₹) | Exit (₹) | Stop (₹) | Target (₹) | RVOL | Breakout Line (₹) | VWAP (₹) | Exit Reason | Gross Return | Net Return | Bars Held |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | SIGACHI | 2026-12-18 14:20:00 | 2026-12-18 14:25:00 | 2026-12-18 14:30:00 | 27.85 | 28.60 | 27.47 | 28.60 | 20.5x | 27.13 | 27.37 | `target` | +2.70% | +2.50% | 2 |
| 2 | SIGACHI | 2026-12-18 14:40:00 | 2026-12-18 14:45:00 | 2026-12-18 15:30:00 | 29.61 | 29.90 | 28.97 | 30.88 | 622.6x | 29.43 | 29.00 | `timeout` | +0.98% | +0.78% | 10 |

## Replay Alerts Fired

Running `volscan replay --csv data/sigachi_sample_5m.csv --timeframe 5m --delay 0` fires 5 completed-candle breakout alerts (the backtester takes 2 non-overlapping trades because only one open position per symbol/timeframe is allowed):

| Time (IST) | Close (₹) | RVOL | Breakout Level (₹) | Session VWAP (₹) |
| --- | --- | --- | --- | --- |
| 2026-12-18 14:20:00 | 27.75 | 20.5x | 27.13 | 27.37 |
| 2026-12-18 14:25:00 | 28.43 | 149.0x | 27.94 | 28.08 |
| 2026-12-18 14:30:00 | 28.75 | 200.6x | 28.46 | 28.36 |
| 2026-12-18 14:40:00 | 29.60 | 622.6x | 29.43 | 29.00 |
| 2026-12-18 14:50:00 | 30.35 | 1252.8x | 29.89 | 29.52 |

## RVOL Sensitivity Sweep (Sample Dataset)

Because the first breakout bar on this sample already exceeds `20x` relative volume, thresholds from `2x` to `20x` produce the exact same 2 trades:

| `--rvol` | Trades | Win Rate | Avg Net Return | Total Net Return | Target / Stop / Timeout |
| --- | --- | --- | --- | --- | --- |
| 2x | 2 | 100.0% | +1.64% | +3.28% | 1 / 0 / 1 |
| 3x | 2 | 100.0% | +1.64% | +3.28% | 1 / 0 / 1 |
| 4x | 2 | 100.0% | +1.64% | +3.28% | 1 / 0 / 1 |
| 5x | 2 | 100.0% | +1.64% | +3.28% | 1 / 0 / 1 |
| 10x | 2 | 100.0% | +1.64% | +3.28% | 1 / 0 / 1 |
| 20x | 2 | 100.0% | +1.64% | +3.28% | 1 / 0 / 1 |

## Caveats & Next Steps

- **Sample size**: This report verifies the scanner and backtest pipeline on a single synthetic-baseline + 18 Dec 2026 SIGACHI session (`2` trades). It is **not** statistical proof of live profitability.
- **Multi-session research**: Yahoo Finance downloads are blocked in the build sandbox. Run the Yahoo downloader locally across multiple NSE symbols and sessions, keeping later dates as a strict out-of-sample test:
  ```bash
  pip install -e '.[yahoo,dev]'
  volscan download-yahoo --tickers SIGACHI,RELIANCE,TCS,SBIN --start 2026-11-01 --end 2026-12-20 --interval 5m --out data/nse_5m.csv
  volscan backtest --csv data/nse_5m.csv --timeframe 5m --out runs/nse_5m --rvol 3
  ```
- **Live alerts**: Do not use Yahoo Finance for live alerts (delayed NSE quotes, unofficial access). Implement a licensed broker/data feed adapter against `volscan.feeds.MarketDataProvider` before running `volscan live`.
