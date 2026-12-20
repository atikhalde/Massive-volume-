from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import pandas as pd

from .backtest import run_backtest
from .config import StrategyConfig
from .feeds import CsvReplayProvider
from .notifier import TelegramNotifier
from .scanner import AlertDeduplicator, format_alert, scan_bars

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("volscan")


def config_from_args(args) -> StrategyConfig:
    return StrategyConfig(
        rvol_threshold=args.rvol,
        breakout_lookback=args.lookback,
        baseline_bars=args.baseline_bars,
        min_close=args.min_price,
        breakout_buffer_pct=args.breakout_buffer / 100.0,
        require_above_vwap=not args.no_vwap,
        atr_period=args.atr_period,
        stop_atr=args.stop_atr,
        target_atr=args.target_atr,
        max_holding_bars=args.max_holding_bars,
        round_trip_cost_bps=args.cost_bps,
    )


def add_strategy_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--rvol", type=float, default=3.0, help="Minimum relative volume; default 3x")
    parser.add_argument("--lookback", type=int, default=12, help="Prior bars required for range breakout")
    parser.add_argument("--baseline-bars", type=int, default=20, help="Lookback for volume baseline")
    parser.add_argument("--min-price", type=float, default=5.0, help="Ignore prices below this value")
    parser.add_argument("--breakout-buffer", type=float, default=0.1, help="Breakout margin in percent")
    parser.add_argument("--no-vwap", action="store_true", help="Do not require close above session VWAP")
    parser.add_argument("--atr-period", type=int, default=14)
    parser.add_argument("--stop-atr", type=float, default=1.5)
    parser.add_argument("--target-atr", type=float, default=3.0)
    parser.add_argument("--max-holding-bars", type=int, default=12)
    parser.add_argument("--cost-bps", type=float, default=20.0, help="Round-trip costs in basis points")


def read_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "timeframe" not in df:
        df["timeframe"] = "5m"
    return df


def cmd_backtest(args) -> int:
    data = read_csv(args.csv)
    if args.timeframe:
        data = data[data.timeframe.astype(str) == args.timeframe]
    trades, metrics = run_backtest(data, config_from_args(args))
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    trades_path = outdir / "trades.csv"
    metrics_path = outdir / "metrics.json"
    trades.to_csv(trades_path, index=False)
    metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=True))
    print(json.dumps(metrics, indent=2, allow_nan=True))
    print(f"Trades: {trades_path}\nMetrics: {metrics_path}")
    return 0


def cmd_replay(args) -> int:
    provider = CsvReplayProvider(args.csv, delay_seconds=args.delay)
    frame = provider.load()
    if args.timeframe:
        frame = frame[frame.timeframe.astype(str) == args.timeframe]
    config = config_from_args(args)
    notifier = TelegramNotifier() if args.telegram else None
    dedupe = AlertDeduplicator()
    # Re-evaluate the history up to each candle, so replay uses only information available then.
    per_group = {key: group.reset_index(drop=True) for key, group in frame.groupby(["symbol", "timeframe"], sort=False)}
    for (_, _), group in per_group.items():
        for end in range(1, len(group) + 1):
            prefix = group.iloc[:end]
            current_ts = prefix.iloc[-1].timestamp
            for signal in scan_bars(prefix, config):
                if signal.timestamp == current_ts and dedupe.first_time(signal):
                    message = format_alert(signal)
                    print(message, flush=True)
                    if notifier:
                        notifier.send(message)
            if args.delay:
                time.sleep(args.delay)
    return 0


def cmd_download_yahoo(args) -> int:
    from .yahoo_data import download_yahoo_history

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    if not tickers:
        print("No tickers supplied", file=sys.stderr)
        return 2
    try:
        frame = download_yahoo_history(
            tickers=tickers, start=args.start, end=args.end, interval=args.interval, out_path=args.out
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Saved {len(frame)} bars for {', '.join(tickers)} to {args.out}")
    print(frame.head(10).to_string(index=False))
    return 0


def load_provider(spec: str):
    """Load provider class using module:Class notation supplied by a provider plugin."""
    if ":" not in spec:
        raise ValueError("Provider must use module.path:ClassName syntax")
    module_name, class_name = spec.split(":", 1)
    cls = getattr(importlib.import_module(module_name), class_name)
    return cls()


def cmd_live(args) -> int:
    if not args.provider:
        print(
            "No live market-data adapter is configured. Choose a licensed broker/data API, "
            "then implement its adapter against volscan.feeds.MarketDataProvider. See README.",
            file=sys.stderr,
        )
        return 2
    symbols = [s.strip().upper() for s in Path(args.symbols).read_text().splitlines() if s.strip() and not s.startswith("#")]
    if not symbols:
        raise ValueError("Symbols file is empty")
    provider = load_provider(args.provider)
    timeframes = tuple(args.timeframes.split(","))
    config = config_from_args(args)
    notifier = TelegramNotifier() if args.telegram else None
    dedupe = AlertDeduplicator()
    buffers: dict[tuple[str, str], pd.DataFrame] = {}

    # Warm each instrument/timeframe with historical bars for breakout and volume context.
    for timeframe in timeframes:
        hist = provider.load_history(symbols, timeframe, args.warmup_sessions)
        if not hist.empty:
            if "timeframe" not in hist:
                hist["timeframe"] = timeframe
            for key, group in hist.groupby(["symbol", "timeframe"], sort=False):
                buffers[key] = group.tail(args.max_buffer_bars).copy().reset_index(drop=True)

    for candle in provider.stream_completed_candles(symbols, timeframes):
        key = (candle.symbol.upper(), candle.timeframe)
        new = pd.DataFrame([{
            "timestamp": candle.timestamp, "symbol": candle.symbol.upper(), "timeframe": candle.timeframe,
            "open": candle.open, "high": candle.high, "low": candle.low, "close": candle.close,
            "volume": candle.volume,
        }])
        old = buffers.get(key, pd.DataFrame(columns=new.columns))
        buf = pd.concat([old, new], ignore_index=True).drop_duplicates(["timestamp", "symbol", "timeframe"], keep="last")
        buf = buf.sort_values("timestamp").tail(args.max_buffer_bars).reset_index(drop=True)
        buffers[key] = buf
        for signal in scan_bars(buf, config):
            if signal.timestamp == candle.timestamp and dedupe.first_time(signal):
                message = format_alert(signal)
                print(message, flush=True)
                if notifier:
                    notifier.send(message)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="volscan", description="Volume-breakout scanner and backtest CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    backtest = sub.add_parser("backtest", help="Backtest completed-bar signals from OHLCV CSV")
    backtest.add_argument("--csv", required=True)
    backtest.add_argument("--out", default="runs/backtest")
    backtest.add_argument("--timeframe", default=None)
    add_strategy_args(backtest)
    backtest.set_defaults(func=cmd_backtest)

    replay = sub.add_parser("replay", help="Replay historical bars and optionally send Telegram alerts")
    replay.add_argument("--csv", required=True)
    replay.add_argument("--timeframe", default=None)
    replay.add_argument("--delay", type=float, default=0.0)
    replay.add_argument("--telegram", action="store_true")
    add_strategy_args(replay)
    replay.set_defaults(func=cmd_replay)

    download = sub.add_parser("download-yahoo", help="Download Yahoo Finance history to CSV (backtest research only)")
    download.add_argument("--tickers", required=True, help="Comma-separated NSE symbols, e.g. SIGACHI,RELIANCE")
    download.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    download.add_argument("--end", required=True, help="End date YYYY-MM-DD (exclusive)")
    download.add_argument("--interval", default="5m", help="Yahoo interval: 1m, 5m, 15m, 30m, 60m, 1h, 1d")
    download.add_argument("--out", required=True, help="Output CSV path")
    download.set_defaults(func=cmd_download_yahoo)

    live = sub.add_parser("live", help="Run a provider adapter on completed live candles")
    live.add_argument("--provider", default=os.getenv("VOLSCAN_PROVIDER", ""), help="module.path:ClassName adapter")
    live.add_argument("--symbols", default="config/symbols.txt")
    live.add_argument("--timeframes", default="1m,5m")
    live.add_argument("--warmup-sessions", type=int, default=20)
    live.add_argument("--max-buffer-bars", type=int, default=5000)
    live.add_argument("--telegram", action="store_true")
    add_strategy_args(live)
    live.set_defaults(func=cmd_live)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        raise SystemExit(args.func(args))
    except KeyboardInterrupt:
        print("Stopped", file=sys.stderr)
        raise SystemExit(130)


if __name__ == "__main__":
    main()
