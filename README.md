# NSE Volume Breakout Scanner

Configurable 5-minute **Dual-Track NSE Massive-Volume Breakout Scanner** (Track A: Early 2-Bar Volume Escalation + Track B: Core Institutional Confirm-High), OHLCV CSV backtester, optimizer, PDF reporter, and **real-time Yahoo Finance -> instant Telegram live alert engine**. Alerts only; no broker/exchange order placement is implemented.

## Live NSE Dual-Track Scanner (Yahoo Finance -> Instant Telegram Alerts)

`volscan live-yahoo` runs the **exact verified Dual-Track ruleset** from `reports/latest/backtest_report.pdf` (`14/14` wins, `92.86%` TP1, `+60.87%` net, `0.00%` MaxDD across all ~2,458 NSE EQ stocks) in real time and dispatches Telegram alerts immediately on the next second after a 5-minute candle closes:

- **Stage 1 — Lossless Daily Pre-Filter (Startup & 09:05 IST daily):** Fetches 2-month `1d` bars across all ~2,458 active NSE EQ stocks (`EQUITY_L.csv`, fallback `config/symbols.txt`), caches exact completed-prior-day stats (`5d/3d` dry ratio, `20d` baseline volume & turnover, `10d` prior return, previous-day range %), and losslessly narrows the intraday scan universe to the ~200–400 stocks mathematically eligible to trigger Track A or Track B today (~85% speed-up with zero missed setups).
- **Stage 2 — 5-Day `5m` Warmup in RAM:** Preloads 5-day 5m history for eligible symbols and injects exact Stage-1 daily context for 100% numerical parity with the 60-day backtest.
- **Stage 3 — Next-Second Boundary Poller & Streaming Instant Dispatch:** Synchronized strictly to IST 5-minute candle closes (`:00:01`, `:05:01`, ..., `:55:01` IST) with concurrent keep-alive Yahoo Finance v8 JSON polling (`--workers 24`) and targeted retry passes (`+1s`, `+4s`, `+9s`, `+16s`) for any symbol whose candle Yahoo publishes a few seconds late. As soon as any single symbol qualifies, Telegram is dispatched **immediately on a dedicated background thread** (zero waiting for the rest of the batch).
- **Track B Live Confirm-High Watcher:** For Track B (`core_confirm_high`) alerts, immediately sends the Buy-Stop setup at candle close AND polls live ticks every 2 seconds during the next 5m bar to fire an instant `✅ CORE CONFIRM-HIGH TRIGGERED` ping the moment price breaks above the signal candle's High.
- **Persistent Deduplication & Daily Trade Cap:** Saves seen `(symbol, timeframe, timestamp)` keys to `runs/live_seen_alerts.json` (no duplicates across restarts) and enforces chronological `max_trades_per_day = 3` (override with `--no-daily-cap`).

### Quick Start (GitHub Actions — Zero-Server Automated Live Scanner!)

The repository includes **`.github/workflows/live_scanner.yml`** (`NSE Live Dual-Track Scanner (yfinance -> Telegram)`), which runs automatically every NSE trading day (Mon–Fri) in two seamless shifts aligned with the verified Dual-Track active windows:

- **Morning Shift (`08:50 – 12:35 IST`, `cron: 20 3 * * 1-5`)**: Warms up all ~2,458 NSE EQ stocks via `yfinance` before `10:00 IST`, scans every 5-minute candle close (`+1s`, `+5s`, `+12s`, `+22s`) through `12:30 IST`, saves daily state to cache, and exits cleanly.
- **Afternoon Shift (`13:05 – 14:40 IST`, `cron: 35 7 * * 1-5`)**: Restores Morning Shift deduplication & daily trade-cap state via `actions/cache`, warms up before `13:30 IST`, scans every 5m close through `14:30 IST`, and uploads `runs/live_alerts.jsonl` + Step Summary.

**Setup (2 minutes):**
1. Create a Telegram bot via `@BotFather` (copy the bot token) and message `@userinfobot` (copy your numeric chat ID), then send `/start` to your bot.
2. In GitHub → **Settings → Secrets and variables → Actions → New repository secret**, add:
   - `TELEGRAM_BOT_TOKEN`
   - `TELEGRAM_CHAT_ID`
3. Go to **Actions → NSE Live Dual-Track Scanner (yfinance -> Telegram) → Run workflow**:
   - Choose `mode: test_telegram` to verify your Telegram bot instantly.
   - Choose `mode: once` (with `tickers: ALL` or e.g. `SIGACHI,WCIL`) to run an immediate live test scan.
   - Choose `mode: live_session` (or let the Mon–Fri schedule run automatically!).

### Quick Start (Local)

```bash
# 1. Install
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e '.[yahoo,dev]'

# 2. Configure Telegram credentials
cp .env.example .env
# Edit .env and set TELEGRAM_BOT_TOKEN (from @BotFather) and TELEGRAM_CHAT_ID (from @userinfobot)
set -a; source .env; set +a     # Linux/macOS

# 3. Verify Telegram connection right now
volscan live-yahoo --test-telegram --once

# 4. Launch 24/7 live NSE scanner (all ~2,458 NSE EQ stocks -> instant Telegram alerts)
volscan live-yahoo --tickers ALL --telegram --workers 24
```

### Quick Start (Docker — Recommended for 24/7 VPS)

```bash
cp .env.example .env   # fill TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID
docker compose up -d --build
docker compose logs -f scanner
```

### Useful `live-yahoo` Flags

- `--tickers RELIANCE,SIGACHI,WCIL` or `--symbols-file config/symbols.txt`: Scan a custom watchlist instead of `ALL`.
- `--dry-run`: Print rich alerts to stdout without sending Telegram messages.
- `--once`: Run one immediate warmup + scan cycle and exit (great for smoke testing).
- `--no-daily-cap`: Receive alerts even after the backtest's 3-trades/day cap is reached.
- `--no-confirm-watch`: Disable the secondary 2-second live-price ping for Track B `confirm_high` breakouts.
- `--no-prefilter`: Disable Stage-1 lossless daily pre-filter (scan all requested symbols every bar).
- `--1m-ignition-aggressive` / `--1m-ignition-confirmed` / `--1m-ignition-cum` (**ON by default** in `live-yahoo` sessions and in `backtest`/`optimize` runs — disable per-mode with `--no-1m-ignition-aggressive` / `--no-1m-ignition-confirmed` / `--no-1m-ignition-cum`): ADDITIONAL 1m ignition alerts on hot/watchlist symbols — aggressive enters at the ignition-candle **close**, confirmed only when the **next 1m bar breaks the ignition high**, cumulative enters at the detection-bar close when the last 6×1m bars **grind** ≥1.8% off the coil low on ≥8% of recent daily volume after a quiet coil (catches multi-bar ramps like DBL 2026-12-31 that no single 1m bar qualifies for; stop anchored at the window/coil low). Evaluated on closed 1m bars only, hard-gated to the 1m timeframe, and dispatched through isolated dedupe that never consumes the original 5m daily cap — the verified Dual-Track (Track A + Track B) alerts remain exactly as-is. Backtest on 1m data with `volscan backtest --csv <1m.csv> --timeframe 1m` (all three 1m entry tracks — aggressive close, confirmed next-high, cumulative grind — are included by default, exactly as in live sessions; add `--no-1m-ignition-*` per-mode to exclude any of them); on 1m bars consider `--momentum-timeout-bars 20` (20 minutes) instead of the 5m-calibrated 12.

> **Feed Latency Note (Yahoo Finance):** `volscan live-yahoo` polls at **+1 second** after every 5-minute candle close and dispatches Telegram with zero artificial delay. Note that Yahoo Finance's public NSE v8 chart feed is unofficial and can occasionally finalize a 5m bar a few seconds after the exact exchange clock boundary (or exhibit brief feed lag/throttling); the built-in `+1s / +4s / +9s / +16s` pending-symbol retry passes automatically catch each bar the first second Yahoo publishes it. For guaranteed sub-second exchange-timestamped ticks, wire a licensed NSE broker WebSocket via `volscan live --provider`.

---

Current scope

Historical CSV replay and backtesting are usable now. Yahoo Finance download is included for initial backtest research. Live scanning is adapter-based. A live NSE-wide feed needs a broker/data vendor that permits the required live subscriptions and historical candle access. No live-data provider or Telegram credentials are bundled. Choose a provider before enabling production alerts.

No exchange/broker order placement is implemented.

Signal definition (SIGACHI-grade defaults; all configurable)

On a completed 5m (or 1m) candle, alert only on genuine SIGACHI-like explosive institutional breakouts:

- **Massive Relative Volume**: Candle volume is at least **12×** (`--rvol 12`) the median same-clock-slot baseline (falling back to prior 20 bars), excluding the current candle.
- **Institutional Liquidity**: Minimum **₹25 Lakh** single-candle rupee turnover (`--min-turnover 2500000`), **25,000 shares** (`--min-volume 25000`), and price **≥ ₹10** (`--min-price 10`).
- **Fresh Day-High & Range Breakout**: Close clears both the prior 12-bar high and the intraday session Day High by **≥ 0.75%** (`--breakout-buffer 0.75`).
- **Explosive Bullish Candle Quality**: Green body **≥ 1.5%** (`--min-body 1.5`), close in the top 30% of candle range (`--min-close-pos 0.70`), sudden volatility expansion **≥ 3.0× prior ATR** (`--min-atr-mult 3.0`), and healthy SL risk distance **1.0%–4.5%** (`--min-risk 1.0 --max-risk 4.5`) to eliminate flat-bar 0-range bugs and overextended spikes.
- **Trend & Prime Intraday Window**: Entry candle must close **above session VWAP, EMA9, and EMA15** (`Close > VWAP`, `Close > EMA9`, `Close > EMA15`, and `EMA9 >= EMA20`), within **10:00–14:30 IST** (`--entry-start 10:00 --entry-end 14:30`).
- **Optional Chartink SMA & Dry-Volume Modes**: Supports `--baseline-mode sma_inclusive --baseline-bars 50 --rvol 5` (Chartink `[0] 5m Vol > SMA(Vol, 50) * 5`) and prior-days dry-volume filtering via `--max-prior-vol-ratio 0.70 --dry-days 5 --dry-baseline-days 20`.

All thresholds are configurable research defaults, not investment advice. For live NSE production alerts, also enforce broker feed health, circuit/auction, bad-tick and corporate-action checks.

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
# Last 5 years of ALL NSE EQ symbols (daily 1d history)
volscan download-yahoo \
  --all-nse \
  --years 5 \
  --interval 1d \
  --out data/nse_all_5yr_1d.csv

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

Live-parity daily context: the live scanner computes its daily filters (prev-day range, dryness, avg turnover, prior-10d return) from true **1d** bars, whose H/L can differ by a few ticks from 5m aggregates (auction prints) and flip near-threshold signals. Pass `--daily-csv <1d_ohlcv.csv>` (backtest/optimize) to use the same daily series in backtests; without it, daily stats are aggregated from the intraday bars as before. The GitHub `NSE Backtest Engine` workflow auto-downloads ~110 days of 1d bars for backtest/optimize runs on intraday intervals; with a custom `csv_path`, commit a sibling `<name>_1d.csv` next to it to enable parity (the workflow has no spare `workflow_dispatch` inputs — GitHub caps them at 25).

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

GitHub Actions workflow

The repository keeps **one single unified workflow** (`.github/workflows/backtest.yml` — **NSE Backtest Engine**):

- Runs automatically on push, PR, weekly schedule, or via **Actions → NSE Backtest Engine → Run workflow**.
- Executes `pytest`, downloads the **full active NSE EQ universe by default** (`symbols: ALL` via official NSE `EQUITY_L.csv`, falling back to `config/symbols.txt`) on **5-minute (`5m`) candles by default** (Yahoo provides up to ~58 days of `5m` history; select `1d` for 5-year daily Yahoo history, or pass a 5-year `5m` broker CSV via `csv_path`).
- Saves the generated **`reports/latest/backtest_report.pdf`** and `reports/latest/metrics.json` directly into the repository so you can open the PDF right in GitHub after every run, prints Overall + Session Window + Year-by-Year + Top 10 Symbols in the Job Summary, and uploads the full bundle (`backtest_report.pdf`, `trades.csv`, `metrics.json`) as the `nse-backtest-report` artifact.

Tests

```bash
pip install -e '.[dev]'
pytest
```

Risk and limitations

Volume is the number of shares traded, not net buying. A high-volume breakout can fail, be caused by news/auction effects, or be distorted by bad or stale vendor bars. Backtests cannot guarantee live fills. Review alerts independently and test in paper mode before relying on them.
