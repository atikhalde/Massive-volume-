# NSE Volume Breakout Scanner

Configurable 1-minute/5-minute volume-breakout scanner, OHLCV CSV backtester, replay mode and Telegram alert sender. This project sends alerts only; it does not submit orders.

Current scope

Historical CSV replay and backtesting are usable now. Yahoo Finance download is included for initial backtest research. Live scanning is adapter-based. A live NSE-wide feed needs a broker/data vendor that permits the required live subscriptions and historical candle access. No live-data provider or Telegram credentials are bundled. Choose a provider before enabling production alerts.

No exchange/broker order placement is implemented.

Signal definition (defaults; all configurable)

On a completed 1m or 5m candle, alert when:

- Candle volume is at least 3× the median baseline. The preferred baseline is that instrument/timeframe's same clock-slot across prior sessions; if the history is too short, it falls back to the previous 20 bars. The current candle is excluded.
- Candle close clears the prior 12-bar high by 0.1%.
- Close is above that session's cumulative VWAP and is at least ₹5.

These are initial research settings, not optimized parameters or investment advice. For NSE names, a production configuration should additionally apply instrument eligibility, liquidity/turnover, circuit/auction, bad-tick and corporate-action filters.

CSV schema

UTF-8 CSV with columns:

```text
timestamp,symbol,timeframe,open,high,low,close,volume
2026-12-18 14:20:00,SIGACHI,5m,27.17,27.91,27.17,27.75,102309
```

`timestamp` is the candle start in Asia/Kolkata local time. If `timeframe` is omitted, the CLI treats all rows as 5m. Do not mix 1m and 5m rows without setting the timeframe column.

Install

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e '.[yahoo,dev]'
```

Yahoo download (backtest research only)

Yahoo Finance is a starting source for historical testing, not for live breakout alerts. Its NSE quotes are reported as delayed (often ~15 minutes), the public interface is unofficial, and intraday history is limited (roughly 30 days for 1m, 60 days for 5m). Save downloaded data locally if you want to build a longer history.

```bash
# Last 5 years of NSE daily (1d) history
volscan download-yahoo \
  --tickers SIGACHI,RELIANCE,TCS,SBIN,INFY \
  --years 5 \
  --interval 1d \
  --out data/nse_5yr_1d.csv

# Recent 5-minute intraday history (Yahoo caps 5m at ~60 days)
volscan download-yahoo \
  --tickers SIGACHI,RELIANCE \
  --start 2026-12-01 \
  --end 2026-12-20 \
  --interval 5m \
  --out data/nse_5m.csv
```

A bundled sample `data/sigachi_sample_5m.csv` reproduces the 18 Dec 2026 14:20–15:10 SIGACHI 5-minute bars from the session analysis, preceded by a quiet baseline, so you can run the workflow without network access:

```bash
volscan backtest --csv data/sigachi_sample_5m.csv --timeframe 5m --out runs/sigachi-sample
volscan replay --csv data/sigachi_sample_5m.csv --timeframe 5m --delay 0.05
```

See `reports/backtest_report.md` (with `reports/sigachi_sample_5m/trades.csv` and `metrics.json`) for the committed sample backtest report.

Backtest & PDF Report

```bash
volscan backtest --csv data/nse_5m.csv --timeframe 5m --out runs/5m --rvol 3
```

Backtest execution rules (all configurable via CLI flags):

- **Entry**: At the **close** of the completed 5-minute massive-volume breakout candle.
- **Stop Loss (SL)**: Entry candle low minus `0.02%` buffer (`--sl-buffer 0.02`).
- **TP1 Target**: `1:2` risk-to-reward (`--tp1-rr 2.0`), booking `50%` partial by default (`--tp1-partial 0.5`; use `0.0` to trail 100% or `1.0` to exit 100% at TP1).
- **Trailing Target**: Hold the runner until any subsequent 5-minute candle **closes below EMA9** (`--trail-ema 9`). Use `--trail-before-tp1` to test EMA9 exit before TP1, or `--be-after-tp1` to move SL to breakeven once TP1 is hit.
- **EOD Exit**: Exit any remaining position at session end (or `--eod-time HH:MM`) if neither SL nor EMA9 trail is triggered.
- **Risk & Costs**: One open trade per symbol/timeframe, conservative stop-first rule if SL and TP1 are both touched in the same bar, and configurable round-trip costs (`--cost-bps 20`).

Every backtest writes `trades.csv`, `metrics.json`, and a multi-page **`backtest_report.pdf`** containing KPI cards, win rates, TP1 accuracy, directional accuracy, profit factor, expectancy, MFE/MAE excursion charts, SL shakeout diagnostics, exit/session/RVOL/symbol breakdowns, and the trade log (pass `--no-pdf` to skip PDF generation).

Strategy Optimization (`volscan optimize`)

Grid-search parameters directly and generate a ranked `optimization_results.csv` plus `optimization_report.pdf`:

```bash
volscan optimize --csv data/nse_5m.csv --timeframe 5m \
  --rvol-grid 2,3,4,5 \
  --lookback-grid 6,12,20 \
  --sl-buffer-grid 0.02,0.05,0.10 \
  --tp1-rr-grid 1.5,2.0,3.0 \
  --tp1-partial-grid 0.0,0.5,1.0 \
  --trail-ema-grid 9,15,20 \
  --rank-by expectancy_r \
  --out runs/opt-5m
```

Use multiple years/sessions where possible; reserve later dates as a true out-of-sample period. Do not pick settings using the test period. Ensure data has realistic timestamps, zero-volume bars where appropriate, splits/corporate-action adjustments, and brokerage/tax/slippage costs.

Replay and Telegram

To replay a CSV without sending messages:

```bash
volscan replay --csv data/nse_ohlcv.csv --timeframe 5m --delay 0.05
```

Create a Telegram bot with BotFather, start a private chat with it, and obtain your chat ID through Telegram's documented bot flow. Keep both values private. Copy .env.example to .env, fill in the values locally, then run:

```bash
set -a; source .env; set +a       # Linux/macOS
volscan replay --csv data/nse_ohlcv.csv --timeframe 5m --delay 0.5 --telegram
```

Never commit .env; it is ignored by git. For production, use the hosting provider's encrypted secrets facility instead of a checked-in env file.

Live data adapter

The provider interface is in src/volscan/feeds/base.py. An adapter must implement:

```text
load_history(symbols, timeframe, sessions) -> pandas.DataFrame
stream_completed_candles(symbols, timeframes) -> Iterator[Candle]
```

The adapter must emit completed candles, normalized NSE symbols, and timestamps in IST. It should reconnect safely, respect subscription/rate limits, and deduplicate provider retransmissions. The app warms indicators from history, evaluates only the newly closed bar, and can notify Telegram.

After adding an adapter (example class myfeed.DhanProvider), create config/symbols.txt with one supported symbol per line and run:

```bash
export VOLSCAN_PROVIDER=myfeed:DhanProvider
volscan live --provider "$VOLSCAN_PROVIDER" --symbols config/symbols.txt --timeframes 1m,5m --telegram
```

A full NSE universe requires the vendor's instrument master plus permissions/subscription capacity for the actual number of instruments. This must be confirmed with the chosen vendor; a public website scrape is not a production live feed.

Cloud template

Dockerfile and compose.yml are deployment scaffolding. They need a selected provider adapter and cloud secrets before live mode can run. Keep the worker in the same region/network as the provider when possible, and add a restart policy, persistent alert log, health monitoring and clock sync for production.

GitHub Actions workflows

- **5-Year NSE Backtest Report** (`.github/workflows/backtest-5yr.yml`): runs automatically on push, weekly, or via manual **Run workflow**. Downloads the last **5 years** of NSE `1d` history from Yahoo Finance (or uses a custom `csv_path` if you supply a 5-year `5m` broker CSV), runs the backtester, publishes overall + **Year-by-Year** metrics in the Job Summary, and uploads `backtest_report_5yr.pdf`, `trades.csv`, `metrics.json`, and `nse_5yr.csv` as the `backtest-5yr-report` artifact.
- **CI Tests & Sample Backtest** (`.github/workflows/ci.yml`): runs automatically on every push and PR, executes `pytest`, generates the SIGACHI 5m sample PDF report, prints summary metrics in the job summary, and uploads `backtest_report.pdf`, `trades.csv`, and `metrics.json` as workflow artifacts.
- **Yahoo Backtest & Strategy Optimizer** (`.github/workflows/backtest-yahoo.yml`): manual **Run workflow** trigger in the GitHub **Actions** tab (defaults to 5 years on `1d`, or supports `5m`/`15m`/`1h`/`1m` within Yahoo's history limits). Runs either `backtest` or `optimize` with your chosen tickers/parameters and uploads the generated PDF report and CSV/JSON outputs as downloadable artifacts.

Tests

```bash
pip install -e '.[dev]'
pytest
```

Risk and limitations

Volume is the number of shares traded, not net buying. A high-volume breakout can fail, be caused by news/auction effects, or be distorted by bad or stale vendor bars. Backtests cannot guarantee live fills. Review alerts independently and test in paper mode before relying on them.
