from __future__ import annotations

import argparse
import dataclasses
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
from .live_yahoo import YahooLiveScanner, now_ist
from .notifier import TelegramNotifier
from .optimize import VALID_RANK_METRICS, run_optimization
from .report import generate_pdf_report
from .scanner import AlertDeduplicator, format_alert, scan_bars

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("volscan")


def config_from_args(args) -> StrategyConfig:
    return StrategyConfig(
        rvol_threshold=args.rvol,
        max_rvol=(args.max_rvol if (args.max_rvol and args.max_rvol > 0) else None),
        breakout_lookback=args.lookback,
        baseline_bars=args.baseline_bars,
        volume_baseline_mode=args.baseline_mode,
        dry_days=args.dry_days,
        dry_baseline_days=args.dry_baseline_days,
        max_prior_vol_ratio=(args.max_prior_vol_ratio if (args.max_prior_vol_ratio and args.max_prior_vol_ratio > 0) else None),
        min_close=args.min_price,
        min_volume=args.min_volume,
        min_turnover=args.min_turnover,
        min_avg_daily_turnover_cr=(args.min_avg_daily_turnover if (args.min_avg_daily_turnover and args.min_avg_daily_turnover > 0) else None),
        max_day_gain_from_prev_close_pct=round(args.max_day_gain / 100.0, 8) if (args.max_day_gain and args.max_day_gain > 0) else None,
        intraday_only_universe=not args.include_non_intraday,
        min_circuit_band_pct=args.min_circuit_band,
        breakout_buffer_pct=args.breakout_buffer / 100.0,
        min_body_pct=args.min_body / 100.0,
        max_body_pct=(args.max_body / 100.0) if (args.max_body and args.max_body > 0) else None,
        max_candle_range_pct=round(args.max_candle_range / 100.0, 8) if (args.max_candle_range and args.max_candle_range > 0) else None,
        min_body_to_range=(args.min_body_to_range if (args.min_body_to_range and args.min_body_to_range > 0) else None),
        min_close_pos=args.min_close_pos,
        min_risk_pct=args.min_risk / 100.0,
        max_risk_pct=args.max_risk / 100.0,
        min_atr_mult=args.min_atr_mult,
        min_prior_atr_pct=(args.min_prior_atr_pct / 100.0) if (args.min_prior_atr_pct and args.min_prior_atr_pct > 0) else None,
        min_prior_10d_return_pct=(None if args.no_core_trend_guard else args.min_prior_10d_return / 100.0),
        require_session_high_break=not args.no_day_high,
        session_high_buffer_pct=(args.session_high_buffer / 100.0) if args.session_high_buffer is not None else None,
        max_session_high_ext_pct=(args.max_day_high_ext / 100.0) if (args.max_day_high_ext and args.max_day_high_ext > 0) else None,
        require_above_vwap=not args.no_vwap,
        require_above_ema9_ema15=not args.no_ema9_15,
        require_ema_trend=not args.no_ema_trend,
        require_first_cross_all3=bool(args.first_cross and not args.no_first_cross),
        first_cross_max_bars=args.first_cross_max_bars,
        max_coil_spread_pct=(args.max_coil_spread / 100.0) if (args.max_coil_spread and args.max_coil_spread > 0) else None,
        max_prior_range_pct=(args.max_prior_range / 100.0) if (args.max_prior_range and args.max_prior_range > 0) else None,
        min_local_rvol=(args.min_local_rvol if (args.min_local_rvol and args.min_local_rvol > 0) else None),
        min_prev_day_range_pct=(args.min_prev_day_range / 100.0) if (args.min_prev_day_range and args.min_prev_day_range > 0) else None,
        enable_early_escalation_track=not args.no_early_track,
        enable_bar1_ignition=bool(args.bar1_ignition),
        enable_1m_ignition_aggressive=bool(getattr(args, "ignition_1m_aggressive", False)),
        enable_1m_ignition_confirmed=bool(getattr(args, "ignition_1m_confirmed", False)),
        enable_1m_ignition_cum=bool(getattr(args, "ignition_1m_cum", False)),
        entry_start_time=args.entry_start or None,
        entry_end_time=args.entry_end or None,
        skip_lunch_window=not args.include_lunch,
        max_vwap_ext_pct=(args.max_vwap_ext / 100.0) if (args.max_vwap_ext and args.max_vwap_ext > 0) else None,
        atr_period=args.atr_period,
        entry_mode=args.entry_mode,
        sl_mode=args.sl_mode,
        sl_buffer_pct=args.sl_buffer / 100.0,
        max_sl_pct=round(args.max_sl / 100.0, 8) if (args.max_sl and args.max_sl > 0) else None,
        max_entry_slippage_pct=round(max(0.0, args.max_entry_slippage / 100.0), 8),
        tp1_rr=args.tp1_rr,
        tp1_partial_pct=args.tp1_partial,
        trail_ema_period=args.trail_ema,
        trail_after_tp1_only=not args.trail_before_tp1,
        trail_trigger_r=args.trail_trigger_r,
        be_trigger_r=(args.be_trigger_r if (args.be_trigger_r is not None and args.be_trigger_r > 0) else None),
        move_sl_to_breakeven_after_tp1=args.be_after_tp1,
        momentum_timeout_bars=(args.momentum_timeout_bars if (args.momentum_timeout_bars and args.momentum_timeout_bars > 0) else None),
        momentum_min_r=args.momentum_min_r,
        max_hold_bars=(args.max_hold_bars if (args.max_hold_bars and args.max_hold_bars > 0) else None),
        max_trades_per_day=(args.max_trades_per_day if (args.max_trades_per_day and args.max_trades_per_day > 0) else None),
        enforce_entry_risk_cap=not args.no_enforce_entry_risk_cap,
        eod_time=(args.eod_time or None),
        round_trip_cost_bps=args.cost_bps,
    )


def add_strategy_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--rvol", type=float, default=15.0, help="Minimum relative volume; default 15x SMA(50) (uncapped)")
    parser.add_argument("--max-rvol", type=float, default=0.0, help="Optional max relative volume cap (default 0 = disabled/uncapped)")
    parser.add_argument("--lookback", type=int, default=12, help="Prior bars required for range breakout")
    parser.add_argument("--baseline-bars", type=int, default=50, help="Lookback for volume baseline (default 50 for SMA50)")
    parser.add_argument(
        "--baseline-mode",
        choices=["median", "sma", "sma_inclusive"],
        default="sma",
        help="Volume baseline mode: sma (prior N bars, default), sma_inclusive (Chartink), or median (same-slot)",
    )
    parser.add_argument("--dry-days", type=int, default=5, help="Recent completed trading days to measure dry volume (default 5)")
    parser.add_argument("--dry-baseline-days", type=int, default=20, help="Reference daily volume window for dryness check (default 20)")
    parser.add_argument(
        "--max-prior-vol-ratio",
        type=float,
        default=0.65,
        help="Dry-base filter: prior dry-days avg daily vol <= ratio * 20d avg (default 0.65; 0 to disable)",
    )
    parser.add_argument("--min-price", type=float, default=20.0, help="Ignore prices below this value (default ₹20; avoids wide tick-spread penny traps)")
    parser.add_argument("--min-volume", type=float, default=0.0, help="Min candle share volume (default 0; liquidity enforced via --min-turnover)")
    parser.add_argument("--min-turnover", type=float, default=10000000.0, help="Min candle rupee turnover (default ₹1.0 Crore)")
    parser.add_argument("--min-avg-daily-turnover", type=float, default=0.50, help="Min 20d avg daily turnover in ₹ Cr (default 0.50 Cr; 0 to disable)")
    parser.add_argument("--max-day-gain", type=float, default=14.0, help="Max intraday gain %% vs prior completed close (default 14.0%%; avoids upper-circuit MIS blocks; 0 to disable)")
    parser.add_argument("--min-circuit-band", type=float, default=10.0, help="Min NSE daily price band %% for intraday universe (default 10.0%%; drops 2%% & 5%% band stocks)")
    parser.add_argument("--include-non-intraday", action="store_true", help="Include non-intraday/T2T/ASM/tight-band stocks in universe (not recommended for algo)")
    parser.add_argument("--breakout-buffer", type=float, default=1.5, help="Breakout margin in percent (default 1.5%%)")
    parser.add_argument("--min-body", type=float, default=1.5, help="Min explosive green candle body %% (default 1.5%%)")
    parser.add_argument("--max-body", type=float, default=0.0, help="Optional max candle body %% cap (default 0 = disabled)")
    parser.add_argument("--max-candle-range", type=float, default=5.0, help="Max single-candle (high-low)/low range %% on intraday bars (default 5.0%%; blocks climax blowoffs like FINEORG 6.3%%; 0 to disable)")
    parser.add_argument("--min-body-to-range", type=float, default=0.50, help="Min (close-open)/(high-low) candle purity ratio (default 0.50; 0 to disable)")
    parser.add_argument("--min-close-pos", type=float, default=0.70, help="Min (close-low)/(high-low) ratio (default 0.70)")
    parser.add_argument("--min-risk", type=float, default=1.0, help="Min SL distance in %% (default 1.0%%)")
    parser.add_argument("--max-risk", type=float, default=3.2, help="Max SL distance in %% (default 3.2%%)")
    parser.add_argument("--min-atr-mult", type=float, default=5.0, help="Min candle range / prior ATR multiple (default 5.0x)")
    parser.add_argument("--min-prior-atr-pct", type=float, default=0.20, help="Min prior 14-bar ATR as %% of price (default 0.20%%; 0 to disable)")
    parser.add_argument("--min-prior-10d-return", type=float, default=0.0, help="Track B Core only: min prior completed 10-day return in %% (default 0.0%%)")
    parser.add_argument("--no-core-trend-guard", action="store_true", help="Disable Track B Core prior 10-day trend guard")
    parser.add_argument("--no-day-high", action="store_true", help="Do not require breaking fresh intraday Day High")
    parser.add_argument("--no-vwap", action="store_true", help="Do not require entry candle close above session VWAP")
    parser.add_argument("--no-ema9-15", action="store_true", help="Do not require entry candle close above EMA9 and EMA15")
    parser.add_argument("--ema-trend", action="store_true", default=True, help="Require EMA9 >= EMA20 trend alignment (default ON)")
    parser.add_argument("--no-ema-trend", action="store_true", help="Disable EMA9 >= EMA20 trend alignment")
    parser.add_argument("--first-cross", action="store_true", help="Optional: require strict first candle crossing above EMA9, EMA15 & VWAP")
    parser.add_argument("--no-first-cross", action="store_true", help="Allow explosive bar #2/#3 confirmations above EMA9, EMA15 & VWAP (default)")
    parser.add_argument("--first-cross-max-bars", type=int, default=1, help="Max bars since crossing above all 3 when --first-cross is set (default 1)")
    parser.add_argument("--max-coil-spread", type=float, default=0.8, help="Max prior-bar spread %% of (EMA9, EMA15, VWAP) (default 0.8%%; 0 to disable)")
    parser.add_argument("--max-prior-range", type=float, default=0.0, help="Optional max prior consolidation range %% (default 0 = disabled)")
    parser.add_argument("--min-local-rvol", type=float, default=0.0, help="Optional min volume vs prior 12-bar coil average (default 0 = disabled)")
    parser.add_argument("--min-prev-day-range", type=float, default=2.0, help="Min prior-day (H-L)/C elasticity %% (default 2.0%%; 0 to disable)")
    parser.add_argument("--no-early-track", action="store_true", help="Disable Track A (Early 2-Bar Coiled Escalation T0+1 CLOSE entry) and run Core only")
    parser.add_argument("--bar1-ignition", action="store_true", help="Enable Track 0 (Bar-1 Accumulation Ignition on 1st candle out of tight coil, VWAP <= 2.5%%)")
    parser.add_argument("--1m-ignition-aggressive", dest="ignition_1m_aggressive", action="store_true", help="ADDITIONAL entry: enter at the 1m ignition-candle CLOSE (1m bars only; original 5m tracks & daily cap untouched; ON by default in live-yahoo/backtest/optimize — disable with --no-1m-ignition-aggressive)")
    parser.add_argument("--1m-ignition-confirmed", dest="ignition_1m_confirmed", action="store_true", help="ADDITIONAL entry: enter only when the NEXT 1m bar breaks the ignition high (1m bars only; original 5m tracks & daily cap untouched; ON by default in live-yahoo/backtest/optimize — disable with --no-1m-ignition-confirmed)")
    parser.add_argument("--1m-ignition-cum", dest="ignition_1m_cum", action="store_true", help="ADDITIONAL entry: enter at detection-bar CLOSE when the last 6x1m bars cumulatively gain >=1.8%% off the coil low on >=8%% of recent daily volume after a quiet coil (multi-bar 'grind' ignition, 1m bars only; original 5m tracks & daily cap untouched; ON by default in live-yahoo/backtest/optimize — disable with --no-1m-ignition-cum)")
    parser.add_argument("--no-1m-ignition-aggressive", dest="no_ignition_1m_aggressive", action="store_true", help="Disable the ADDITIONAL 1m aggressive ignition-close entries (ON by default in live-yahoo/backtest/optimize commands)")
    parser.add_argument("--no-1m-ignition-confirmed", dest="no_ignition_1m_confirmed", action="store_true", help="Disable the ADDITIONAL 1m confirmed next-1m-high-break entries (ON by default in live-yahoo/backtest/optimize commands)")
    parser.add_argument("--no-1m-ignition-cum", dest="no_ignition_1m_cum", action="store_true", help="Disable the ADDITIONAL 1m cumulative-grind ignition entries (ON by default in live-yahoo/backtest/optimize commands)")
    parser.add_argument("--session-high-buffer", type=float, default=None, help="Optional Day High breakout buffer %% (default None = uses --breakout-buffer)")
    parser.add_argument("--max-day-high-ext", type=float, default=0.0, help="Optional max close extension above prior Day High %% (default 0 = disabled)")
    parser.add_argument("--entry-start", default="10:00", help="Earliest intraday entry HH:MM IST (default 10:00; empty to disable)")
    parser.add_argument("--entry-end", default="14:30", help="Latest intraday entry HH:MM IST (default 14:30; empty to disable)")
    parser.add_argument("--include-lunch", action="store_true", help="Include 12:30-13:30 IST lunchtime window (skipped by default)")
    parser.add_argument("--max-vwap-ext", type=float, default=3.5, help="Max (close - vwap)/vwap %% (default 3.5%%; 0 to disable)")
    parser.add_argument("--atr-period", type=int, default=14)
    parser.add_argument(
        "--entry-mode",
        choices=["confirm_high", "close", "pullback_mid"],
        default="confirm_high",
        help="Entry fill rule: confirm_high (next-bar high break, default), close, or pullback_mid",
    )
    parser.add_argument(
        "--sl-mode",
        choices=["candle_low", "candle_mid", "ema9"],
        default="candle_low",
        help="Initial SL placement: candle_low (default), candle_mid, or ema9",
    )
    parser.add_argument(
        "--sl-buffer",
        type=float,
        default=0.02,
        help="Stop-loss buffer below entry candle low in percent (default 0.02%%)",
    )
    parser.add_argument(
        "--max-sl",
        type=float,
        default=2.5,
        help="Hybrid SL cap in percent: keep structural candle_low when <= cap, smoothly cap oversized candles at cap (default 2.5%%; 0 to disable)",
    )
    parser.add_argument(
        "--max-entry-slippage",
        type=float,
        default=0.35,
        help="Protective buy-limit cap %% above signal entry price for live orders/alerts (default 0.35%%)",
    )
    parser.add_argument(
        "--tp1-rr",
        type=float,
        default=2.0,
        help="TP1 risk-to-reward multiple (default 2.0 for 1:2)",
    )
    parser.add_argument(
        "--tp1-partial",
        type=float,
        default=0.0,
        help="Fraction booked at TP1 (default 0.0 = trail 100%% on EMA9 after TP1; 0.5 = book 50%%; 1.0 = exit 100%%)",
    )
    parser.add_argument(
        "--trail-ema",
        type=int,
        default=9,
        help="EMA period for 5m close-below trailing target exit (default 9)",
    )
    parser.add_argument(
        "--trail-before-tp1",
        action="store_true",
        help="Allow 5m close below EMA trail exit even before TP1 is hit",
    )
    parser.add_argument(
        "--trail-trigger-r",
        type=float,
        default=None,
        help="Optional R-multiple to arm EMA trailing (e.g. 0.0 = bar 1, 1.0 = after +1R)",
    )
    parser.add_argument(
        "--be-trigger-r",
        type=float,
        default=1.0,
        help="R-multiple to move SL to net breakeven (default 1.0R; 0 to disable)",
    )
    parser.add_argument(
        "--be-after-tp1",
        action="store_true",
        help="Move hard stop-loss to entry price (breakeven) once TP1 is hit",
    )
    parser.add_argument(
        "--momentum-timeout-bars",
        type=int,
        default=12,
        help="Fast-move filter: exit stalled trades if MFE < --momentum-min-r after N bars (default 12; 0 to disable)",
    )
    parser.add_argument(
        "--momentum-min-r",
        type=float,
        default=1.0,
        help="Minimum favorable excursion in R required within --momentum-timeout-bars (default 1.0R)",
    )
    parser.add_argument(
        "--max-hold-bars",
        type=int,
        default=0,
        help="Optional hard max holding bars cap (default 0 = disabled)",
    )
    parser.add_argument(
        "--max-trades-per-day",
        type=int,
        default=3,
        help="Max chronological trades per session across all symbols (default 3 = 1-3 max daily; 0 to disable)",
    )
    parser.add_argument(
        "--no-enforce-entry-risk-cap",
        action="store_true",
        help="Do not re-check actual (entry_price - stop_price)/entry_price <= --max-risk on confirm_high fills",
    )
    parser.add_argument(
        "--eod-time",
        default="15:10",
        help="Mandatory intraday EOD exit HH:MM IST (default 15:10, 5m before Dhan 15:15 RMS square-off & NSE CAS; empty to use last bar)",
    )
    parser.add_argument("--cost-bps", type=float, default=20.0, help="Round-trip costs in basis points")


def _parse_float_list(spec: str | None) -> list[float]:
    if not spec:
        return []
    return [float(x.strip()) for x in spec.split(",") if x.strip()]


def _parse_int_list(spec: str | None) -> list[int]:
    if not spec:
        return []
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def read_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "timeframe" not in df:
        df["timeframe"] = "5m"
    return df


def cmd_backtest(args) -> int:
    data = read_csv(args.csv)
    if args.timeframe:
        data = data[data.timeframe.astype(str) == args.timeframe]
    config = config_from_args(args)
    # Same defaults as live-yahoo: all three ADDITIONAL 1m entry tracks ON by
    # default (hard-gated to 1m bars, so 5m backtests are byte-identical);
    # disable per-mode with --no-1m-ignition-*.
    _agg, _conf, _cum = live_1m_ignition_enabled(args)
    config = dataclasses.replace(
        config,
        enable_1m_ignition_aggressive=_agg,
        enable_1m_ignition_confirmed=_conf,
        enable_1m_ignition_cum=_cum,
    )
    daily_bars = read_csv(args.daily_csv) if getattr(args, "daily_csv", None) else None
    trades, metrics = run_backtest(data, config, daily_bars=daily_bars)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    trades_path = outdir / "trades.csv"
    metrics_path = outdir / "metrics.json"
    trades.to_csv(trades_path, index=False)
    metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=True))

    pdf_path = None
    if not args.no_pdf:
        pdf_target = Path(args.pdf_out) if args.pdf_out else (outdir / "backtest_report.pdf")
        tf_label = args.timeframe or (str(data["timeframe"].iloc[0]) if len(data) else "5m")
        pdf_path = generate_pdf_report(
            trades_df=trades,
            metrics=metrics,
            config=config,
            out_path=pdf_target,
            dataset_label=Path(args.csv).name,
            timeframe=tf_label,
        )

    print(json.dumps(metrics, indent=2, allow_nan=True))
    print(f"Trades: {trades_path}\nMetrics: {metrics_path}")
    if pdf_path:
        print(f"PDF Report: {pdf_path}")
    return 0


def cmd_optimize(args) -> int:
    data = read_csv(args.csv)
    if args.timeframe:
        data = data[data.timeframe.astype(str) == args.timeframe]
    base_config = config_from_args(args)
    # 1m entry tracks ON by default (see cmd_backtest); hard-gated to 1m bars.
    _agg, _conf, _cum = live_1m_ignition_enabled(args)
    base_config = dataclasses.replace(
        base_config,
        enable_1m_ignition_aggressive=_agg,
        enable_1m_ignition_confirmed=_conf,
        enable_1m_ignition_cum=_cum,
    )

    param_grid: dict[str, list] = {}
    if args.rvol_grid:
        param_grid["rvol_threshold"] = _parse_float_list(args.rvol_grid)
    if args.lookback_grid:
        param_grid["breakout_lookback"] = _parse_int_list(args.lookback_grid)
    if args.sl_buffer_grid:
        param_grid["sl_buffer_pct"] = [v / 100.0 for v in _parse_float_list(args.sl_buffer_grid)]
    if args.tp1_rr_grid:
        param_grid["tp1_rr"] = _parse_float_list(args.tp1_rr_grid)
    if args.tp1_partial_grid:
        param_grid["tp1_partial_pct"] = _parse_float_list(args.tp1_partial_grid)
    if args.trail_ema_grid:
        param_grid["trail_ema_period"] = _parse_int_list(args.trail_ema_grid)

    daily_bars = read_csv(args.daily_csv) if getattr(args, "daily_csv", None) else None
    results_df, best_config, best_trades, best_metrics = run_optimization(
        bars=data,
        base_config=base_config,
        param_grid=param_grid,
        rank_by=args.rank_by,
        min_trades=args.min_trades,
        daily_bars=daily_bars,
    )

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    opt_csv = outdir / "optimization_results.csv"
    trades_path = outdir / "trades.csv"
    metrics_path = outdir / "metrics.json"
    results_df.to_csv(opt_csv, index=False)
    best_trades.to_csv(trades_path, index=False)
    metrics_path.write_text(json.dumps(best_metrics, indent=2, allow_nan=True))

    pdf_path = None
    if not args.no_pdf:
        pdf_target = Path(args.pdf_out) if args.pdf_out else (outdir / "optimization_report.pdf")
        tf_label = args.timeframe or (str(data["timeframe"].iloc[0]) if len(data) else "5m")
        pdf_path = generate_pdf_report(
            trades_df=best_trades,
            metrics=best_metrics,
            config=best_config,
            out_path=pdf_target,
            dataset_label=f"{Path(args.csv).name} (Optimized, {len(results_df)} combos)",
            timeframe=tf_label,
            optimization_df=results_df,
        )

    print(results_df.head(10).to_string(index=False))
    print(f"\nOptimization Grid: {opt_csv}\nBest Trades: {trades_path}\nBest Metrics: {metrics_path}")
    if pdf_path:
        print(f"PDF Report: {pdf_path}")
    return 0


def cmd_research_sweep(args) -> int:
    from .research import run_research_sweep

    bars = pd.read_csv(args.csv)
    if args.timeframe:
        if "timeframe" in bars.columns:
            bars = bars[bars["timeframe"].astype(str) == args.timeframe]
        else:
            bars["timeframe"] = args.timeframe
    res = run_research_sweep(bars, args.out)
    print(f"Research sweep saved to {args.out} ({res['candidate_symbols']} candidate symbols)")
    return 0


def cmd_first_cross_study(args) -> int:
    from .research import run_first_cross_study

    bars = pd.read_csv(args.csv)
    if args.timeframe:
        if "timeframe" in bars.columns:
            bars = bars[bars["timeframe"].astype(str) == args.timeframe]
        else:
            bars["timeframe"] = args.timeframe
    res = run_first_cross_study(bars, args.out)
    print(f"First-cross study saved to {args.out} ({res['total_symbols']} symbols, {len(res['experiments'])} variants)")
    return 0


def cmd_forensic_study(args) -> int:
    from .forensic import run_forensic_study

    bars = pd.read_csv(args.csv)
    if args.timeframe:
        if "timeframe" in bars.columns:
            bars = bars[bars["timeframe"].astype(str) == args.timeframe]
        else:
            bars["timeframe"] = args.timeframe
    res = run_forensic_study(bars, args.out)
    print(
        f"Forensic study saved to {args.out} ({res['total_symbols']} symbols, "
        f"pool={res['pool_size']}, rockets={res['pool_rockets']} [{res['pool_rocket_rate_pct']}%])"
    )
    return 0


def cmd_early_edge_sweep(args) -> int:
    from .forensic import run_early_edge_sweep

    bars = pd.read_csv(args.csv)
    if args.timeframe:
        if "timeframe" in bars.columns:
            bars = bars[bars["timeframe"].astype(str) == args.timeframe]
        else:
            bars["timeframe"] = args.timeframe
    res = run_early_edge_sweep(bars, args.out)
    print(
        f"Early-edge sweep saved to {args.out} ({res['total_symbols']} symbols, "
        f"{len(res['variants'])} variants)"
    )
    return 0


def cmd_failed_trade_audit(args) -> int:
    from .forensic import run_failed_trade_audit

    bars = pd.read_csv(args.csv)
    if args.timeframe:
        if "timeframe" in bars.columns:
            bars = bars[bars["timeframe"].astype(str) == args.timeframe]
        else:
            bars["timeframe"] = args.timeframe
    res = run_failed_trade_audit(bars, args.out)
    print(
        f"Failed-trade audit saved to {args.out} ({res['total_trades']} trades: "
        f"{res['negative_count']} negative, {res['non_tp1_count']} non-TP1, {res['winner_count']} TP1 winners)"
    )
    return 0


def cmd_anti_failure_sweep(args) -> int:
    from .forensic import run_anti_failure_sweep

    bars = pd.read_csv(args.csv)
    if args.timeframe:
        if "timeframe" in bars.columns:
            bars = bars[bars["timeframe"].astype(str) == args.timeframe]
        else:
            bars["timeframe"] = args.timeframe
    res = run_anti_failure_sweep(bars, args.out)
    print(f"Anti-failure sweep saved to {args.out} ({len(res['variants'])} variants)")
    return 0


def cmd_monster_override_sweep(args) -> int:
    from .forensic import run_monster_override_sweep

    bars = pd.read_csv(args.csv)
    if args.timeframe:
        if "timeframe" in bars.columns:
            bars = bars[bars["timeframe"].astype(str) == args.timeframe]
        else:
            bars["timeframe"] = args.timeframe
    res = run_monster_override_sweep(bars, args.out)
    print(f"Monster override sweep saved to {args.out} ({len(res['variants'])} variants across {res['symbols_evaluated']} symbols)")
    return 0


def cmd_extension_study(args) -> int:
    from .forensic import run_extension_study

    bars = pd.read_csv(args.csv)
    if args.timeframe:
        if "timeframe" in bars.columns:
            bars = bars[bars["timeframe"].astype(str) == args.timeframe]
        else:
            bars["timeframe"] = args.timeframe
    res = run_extension_study(bars, args.out)
    print(
        f"Extension study saved to {args.out} "
        f"(coiled={res['coiled_uncapped_pool']['total_trades']}, broad={res['broad_breakout_pool']['total_trades']} across {res['symbols_evaluated']} symbols)"
    )
    return 0


def cmd_pullback_study(args) -> int:
    from .forensic import run_pullback_reclaim_study

    bars = pd.read_csv(args.csv)
    if args.timeframe:
        if "timeframe" in bars.columns:
            bars = bars[bars["timeframe"].astype(str) == args.timeframe]
        else:
            bars["timeframe"] = args.timeframe
    res = run_pullback_reclaim_study(bars, args.out)
    print(
        f"Pullback-reclaim study saved to {args.out} "
        f"({len(res['variants'])} variants across {res['symbols_evaluated']} symbols)"
    )
    return 0


def cmd_volscan_pullback_study(args) -> int:
    from .forensic import run_volscan_pullback_study

    bars = pd.read_csv(args.csv)
    if args.timeframe:
        if "timeframe" in bars.columns:
            bars = bars[bars["timeframe"].astype(str) == args.timeframe]
        else:
            bars["timeframe"] = args.timeframe
    res = run_volscan_pullback_study(bars, args.out)
    print(
        f"Volscan-only pullback study saved to {args.out} "
        f"(pools={list(res['pools'].keys())} across {res['symbols_evaluated']} symbols)"
    )
    return 0


def cmd_diagnose_symbol(args) -> int:
    from .forensic import diagnose_symbol_session

    bars = pd.read_csv(args.csv)
    if args.timeframe:
        if "timeframe" in bars.columns:
            bars = bars[bars["timeframe"].astype(str) == args.timeframe]
        else:
            bars["timeframe"] = args.timeframe
    res = diagnose_symbol_session(
        bars,
        symbol=args.symbol,
        session_date=args.date,
        start_slot=args.start,
        end_slot=args.end,
        out_json=args.out,
    )
    print(
        f"Diagnosis for {res['symbol']} saved to {args.out} "
        f"(in_nse_all={res.get('in_nse_all')}, rows={res.get('rows_loaded')}, "
        f"last_session={res.get('last_session')}, audited={res.get('audited_session')})"
    )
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
    from datetime import date, timedelta

    from .nse_universe import fetch_nse_all_symbols, load_symbols_file
    from .yahoo_data import stream_yahoo_history_to_csv

    tickers: list[str] = []
    if args.all_nse or (args.tickers and args.tickers.strip().upper() == "ALL"):
        all_syms, source = fetch_nse_all_symbols(
            fallback_file=args.symbols_file or "config/symbols.txt",
            intraday_only=not args.include_non_intraday,
            min_price_band_pct=args.min_circuit_band,
        )
        print(f"Loaded NSE universe from {source}", flush=True)
        tickers.extend(all_syms)
    else:
        if args.tickers:
            tickers.extend(t.strip().upper() for t in args.tickers.split(",") if t.strip())
        if args.symbols_file:
            tickers.extend(load_symbols_file(args.symbols_file))

    # Preserve order while deduplicating.
    tickers = list(dict.fromkeys(tickers))
    if args.max_symbols and args.max_symbols > 0:
        tickers = tickers[: args.max_symbols]
    if not tickers:
        print("No tickers supplied (pass --all-nse, --tickers, or --symbols-file)", file=sys.stderr)
        return 2

    if args.years is not None:
        days = max(1, int(round(args.years * 365.25)))
        if args.interval in ("5m", "15m", "30m") and days > 58:
            print(
                f"Warning: Yahoo Finance caps {args.interval} history at ~60 days; clamping lookback to 58 days. "
                "Use --interval 1d for full 5-year Yahoo history, or supply a broker 5m CSV for 5-year intraday backtests.",
                file=sys.stderr,
            )
            days = 58
        elif args.interval == "1m" and days > 7:
            print(
                "Warning: Yahoo Finance caps 1m requests at ~7 days; clamping lookback to 7 days.",
                file=sys.stderr,
            )
            days = 7
        elif args.interval in ("60m", "1h") and days > 720:
            print(
                "Warning: Yahoo Finance caps 1h history at ~730 days; clamping lookback to 720 days.",
                file=sys.stderr,
            )
            days = 720
        end_str = (date.today() + timedelta(days=1)).isoformat()
        start_str = (date.today() - timedelta(days=days)).isoformat()
    else:
        if not args.start or not args.end:
            print("Supply either --years N or both --start and --end", file=sys.stderr)
            return 2
        start_str, end_str = args.start, args.end

    try:
        info = stream_yahoo_history_to_csv(
            tickers=tickers,
            start=start_str,
            end=end_str,
            interval=args.interval,
            out_path=args.out,
            batch_size=args.batch_size if args.batch_size > 0 else None,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(
        f"Saved {info['rows']} bars ({start_str} to {end_str}, {args.interval}) "
        f"for {info['symbols']} symbols to {args.out}"
    )
    if not info["sample"].empty:
        print(info["sample"].to_string(index=False))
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


def live_1m_ignition_enabled(args) -> tuple[bool, bool, bool]:
    """Resolve ADDITIONAL 1m ignition entries for live-yahoo + backtest/optimize.

    ON by default (aggressive + confirmed + cumulative-grind) so every live session
    and every backtest automatically runs: Track A (Early) -> Track B (Core) ->
    1m Aggressive -> 1m Confirmed -> 1m Cumulative. The 1m tracks are hard-gated
    to 1m bars, so 5m sessions/backtests are completely unchanged. Opt out per-mode
    with --no-1m-ignition-aggressive / --no-1m-ignition-confirmed /
    --no-1m-ignition-cum. (Generic live/replay remain opt-in via the
    --1m-ignition-* flags through config_from_args; library defaults stay OFF.)
    """

    agg = bool(getattr(args, "ignition_1m_aggressive", False)) or not bool(
        getattr(args, "no_ignition_1m_aggressive", False)
    )
    conf = bool(getattr(args, "ignition_1m_confirmed", False)) or not bool(
        getattr(args, "no_ignition_1m_confirmed", False)
    )
    cum = bool(getattr(args, "ignition_1m_cum", False)) or not bool(
        getattr(args, "no_ignition_1m_cum", False)
    )
    return agg, conf, cum


def cmd_live_yahoo(args) -> int:
    config = config_from_args(args)
    use_telegram = bool(args.telegram and not args.dry_run)
    notifier = TelegramNotifier() if (use_telegram or args.test_telegram) else None

    if args.test_telegram:
        cur = now_ist().strftime("%Y-%m-%d %H:%M:%S IST")
        ping = (
            f"✅ volscan Telegram Connection Verified ({cur})\n"
            f"Dual-Track NSE Live Scanner ready (feed={args.feed} | Track A Early 2-Bar Close + Track B Core Confirm-High).\n"
            f"Max alerts/day: {config.max_trades_per_day} | Window: {config.entry_start_time}-{config.entry_end_time} IST."
        )
        notifier.send(ping)
        notifier.close()
        print("Sent Telegram verification message successfully.")
        return 0

    explicit_symbols: list[str] | None = None
    if args.tickers and args.tickers.strip().upper() != "ALL":
        explicit_symbols = [s.strip().upper() for s in args.tickers.split(",") if s.strip()]
    elif args.symbols_file:
        explicit_symbols = [
            s.strip().upper()
            for s in Path(args.symbols_file).read_text(encoding="utf-8").splitlines()
            if s.strip() and not s.strip().startswith("#")
        ]

    _ign_agg, _ign_conf, _ign_cum = live_1m_ignition_enabled(args)
    scanner = YahooLiveScanner(
        config=config,
        symbols=explicit_symbols,
        notifier=notifier,
        dry_run=args.dry_run,
        feed=args.feed,
        workers=args.workers,
        batch_size=args.batch_size,
        live_intrabar=not args.no_live_intrabar,
        bar1_ignition=bool(getattr(args, "bar1_ignition", False)) and (not bool(getattr(args, "no_bar1_ignition", False))),
        ignition_1m_aggressive=_ign_agg,
        ignition_1m_confirmed=_ign_conf,
        ignition_1m_cum=_ign_cum,
        pullback_reclaim_alerts=not bool(getattr(args, "no_pullback_reclaim_alerts", False)),
        min_forming_elapsed_s=args.intrabar_min_elapsed,
        prefilter=not args.no_prefilter,
        confirm_watch=not args.no_confirm_watch,
        strict_daily_cap=not args.no_daily_cap,
        state_path=None if args.no_state else args.state_file,
        alert_log_path=args.alert_log if args.alert_log else None,
    )

    if args.once:
        scanner.load_universe()
        scanner.prepare_session()
        fired, pending = scanner.scan_once()
        # Also exercise the 1m ignition path so --once --dry-run truly smoke-tests
        # every alert type (aggressive / confirmed / cumulative) on the watchlist.
        fired_1m, targets_1m = scanner.scan_ignition_1m_once()
        print(
            f"One-shot scan complete ({args.feed}): {len(scanner.eligible_symbols)} eligible / {len(scanner.universe)} total | "
            f"alerts={len(fired)} | pending={len(pending)} | alerts_1m={len(fired_1m)} (1m targets={len(targets_1m)})"
        )
        if notifier:
            notifier.close()
        return 0

    scanner.run_forever(
        send_startup_ping=not args.no_startup_ping,
        stop_after_ist=(args.stop_after_ist or None),
        max_runtime_minutes=(args.max_runtime_minutes if args.max_runtime_minutes > 0 else None),
        exit_when_closed=not args.wait_for_open,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="volscan", description="Volume-breakout scanner, backtest & optimizer CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    backtest = sub.add_parser("backtest", help="Backtest completed-bar signals from OHLCV CSV and generate PDF report")
    backtest.add_argument("--csv", required=True)
    backtest.add_argument(
        "--daily-csv",
        default=None,
        help="Optional 1d OHLCV CSV: daily-context filters (prev-day range, dryness, avg turnover) are computed from true daily bars for exact live-scanner parity instead of 5m-aggregated daily stats",
    )
    backtest.add_argument("--out", default="runs/backtest")
    backtest.add_argument("--timeframe", default=None)
    backtest.add_argument("--pdf-out", default=None, help="Custom PDF output path (default: <out>/backtest_report.pdf)")
    backtest.add_argument("--no-pdf", action="store_true", help="Skip PDF report generation")
    add_strategy_args(backtest)
    backtest.set_defaults(func=cmd_backtest)

    optimize = sub.add_parser("optimize", help="Grid-search strategy parameters and generate PDF optimization report")
    optimize.add_argument("--csv", required=True)
    optimize.add_argument(
        "--daily-csv",
        default=None,
        help="Optional 1d OHLCV CSV for live-parity daily-context filters (same as backtest --daily-csv)",
    )
    optimize.add_argument("--out", default="runs/optimize")
    optimize.add_argument("--timeframe", default=None)
    optimize.add_argument("--rvol-grid", default=None, help="Comma-separated RVOL thresholds, e.g. 2,3,4,5")
    optimize.add_argument("--lookback-grid", default=None, help="Comma-separated breakout lookbacks, e.g. 6,12,20")
    optimize.add_argument("--sl-buffer-grid", default=None, help="Comma-separated SL buffers in %%, e.g. 0.02,0.05,0.1")
    optimize.add_argument("--tp1-rr-grid", default=None, help="Comma-separated TP1 R:R values, e.g. 1.5,2.0,2.5")
    optimize.add_argument("--tp1-partial-grid", default=None, help="Comma-separated TP1 partial fractions, e.g. 0.0,0.5,1.0")
    optimize.add_argument("--trail-ema-grid", default=None, help="Comma-separated trailing EMA periods, e.g. 9,15,20")
    optimize.add_argument(
        "--rank-by",
        default="expectancy_r",
        choices=sorted(VALID_RANK_METRICS),
        help="Metric used to rank parameter combinations (default: expectancy_r)",
    )
    optimize.add_argument("--min-trades", type=int, default=1, help="Minimum trades preferred when ranking")
    optimize.add_argument("--pdf-out", default=None, help="Custom PDF output path (default: <out>/optimization_report.pdf)")
    optimize.add_argument("--no-pdf", action="store_true", help="Skip PDF report generation")
    add_strategy_args(optimize)
    optimize.set_defaults(func=cmd_optimize)

    research = sub.add_parser("research-sweep", help="Benchmark Entry, SL, Breakeven & Trailing variants on OHLCV CSV")
    research.add_argument("--csv", required=True)
    research.add_argument("--timeframe", default="5m")
    research.add_argument("--out", required=True, help="Output JSON path")
    research.set_defaults(func=cmd_research_sweep)

    fc = sub.add_parser("first-cross-study", help="Diagnose late entries & sweep First-Cross (EMA9+EMA15+VWAP) variants")
    fc.add_argument("--csv", required=True)
    fc.add_argument("--timeframe", default="5m")
    fc.add_argument("--out", required=True, help="Output JSON path")
    fc.set_defaults(func=cmd_first_cross_study)

    forensic = sub.add_parser("forensic-study", help="Deep forensic analysis of 8 gold early-entries, H25 trades & full-NSE background edge")
    forensic.add_argument("--csv", required=True)
    forensic.add_argument("--timeframe", default="5m")
    forensic.add_argument("--out", required=True, help="Output JSON path")
    forensic.set_defaults(func=cmd_forensic_study)

    early = sub.add_parser("early-edge-sweep", help="Benchmark Round 3 Early-Ignition Background-Edge variants (I00-I35)")
    early.add_argument("--csv", required=True)
    early.add_argument("--timeframe", default="5m")
    early.add_argument("--out", required=True, help="Output JSON path")
    early.set_defaults(func=cmd_early_edge_sweep)

    replay = sub.add_parser("replay", help="Replay historical bars and optionally send Telegram alerts")
    replay.add_argument("--csv", required=True)
    replay.add_argument("--timeframe", default=None)
    replay.add_argument("--delay", type=float, default=0.0)
    replay.add_argument("--telegram", action="store_true")
    add_strategy_args(replay)
    replay.set_defaults(func=cmd_replay)

    faudit = sub.add_parser("failed-trade-audit", help="Run 75+ feature forensic audit comparing failed/negative trades vs TP1 winners")
    faudit.add_argument("--csv", required=True, help="Historical OHLCV CSV path")
    faudit.add_argument("--timeframe", default="5m")
    faudit.add_argument("--out", default="reports/latest/failed_trade_audit.json")
    faudit.set_defaults(func=cmd_failed_trade_audit)

    afsweep = sub.add_parser("anti-failure-sweep", help="Run Round 7 full-NSE ablation sweep of structurally causal anti-failure guards")
    afsweep.add_argument("--csv", required=True, help="Historical OHLCV CSV path")
    afsweep.add_argument("--timeframe", default="5m")
    afsweep.add_argument("--out", default="reports/latest/anti_failure_sweep.json")
    afsweep.set_defaults(func=cmd_anti_failure_sweep)

    msweep = sub.add_parser("monster-override-sweep", help="Full-NSE sweep of News/Monster Reversal dry-ratio overrides & Bar-1 Ignition")
    msweep.add_argument("--csv", required=True, help="Historical OHLCV CSV path")
    msweep.add_argument("--timeframe", default="5m")
    msweep.add_argument("--out", default="reports/latest/monster_override_sweep.json")
    msweep.set_defaults(func=cmd_monster_override_sweep)

    estudy = sub.add_parser("extension-study", help="Full-NSE empirical study of oversized / over-extended entry candles")
    estudy.add_argument("--csv", required=True, help="Historical OHLCV CSV path")
    estudy.add_argument("--timeframe", default="5m")
    estudy.add_argument("--out", default="reports/latest/extension_study.json")
    estudy.set_defaults(func=cmd_extension_study)

    pstudy = sub.add_parser("pullback-study", help="Full-NSE backtest study of intraday Impulse -> Pullback (Fib/EMA/VWAP) -> Reclaim")
    pstudy.add_argument("--csv", required=True, help="Historical OHLCV CSV path")
    pstudy.add_argument("--timeframe", default="5m")
    pstudy.add_argument("--out", default="reports/latest/pullback_study.json")
    pstudy.set_defaults(func=cmd_pullback_study)

    vpstudy = sub.add_parser("volscan-pullback-study", help="Backtest Pullback (Fib/EMA/VWAP) + Reclaim STRICTLY on actual Volscan signal stocks")
    vpstudy.add_argument("--csv", required=True, help="Historical OHLCV CSV path")
    vpstudy.add_argument("--timeframe", default="5m")
    vpstudy.add_argument("--out", default="reports/latest/volscan_pullback_study.json")
    vpstudy.set_defaults(func=cmd_volscan_pullback_study)

    diag = sub.add_parser("diagnose-symbol", help="Per-bar, per-filter Track A & Track B audit for a specific symbol and session")
    diag.add_argument("--csv", required=True, help="Historical OHLCV CSV path")
    diag.add_argument("--symbol", required=True, help="NSE symbol (e.g. WCIL)")
    diag.add_argument("--date", default=None, help="Target session YYYY-MM-DD (default: latest session)")
    diag.add_argument("--start", default="11:45", help="Window start HH:MM (default 11:45)")
    diag.add_argument("--end", default="13:15", help="Window end HH:MM (default 13:15)")
    diag.add_argument("--timeframe", default="5m")
    diag.add_argument("--out", default="reports/latest/symbol_diagnosis.json")
    diag.set_defaults(func=cmd_diagnose_symbol)

    download = sub.add_parser("download-yahoo", help="Download Yahoo Finance history to CSV (backtest research only)")
    download.add_argument("--all-nse", action="store_true", help="Download intraday-supported NSE EQ symbols (excludes T2T/BE/BZ/ASM/GSM/2-5%% bands)")
    download.add_argument("--tickers", default="", help="Comma-separated NSE symbols, or 'ALL' for full intraday-safe NSE universe")
    download.add_argument("--symbols-file", default=None, help="Optional file with one NSE symbol per line")
    download.add_argument("--min-circuit-band", type=float, default=10.0, help="Min NSE daily price band %% (default 10.0%%; drops 2%% & 5%% circuit stocks)")
    download.add_argument("--include-non-intraday", action="store_true", help="Include non-intraday/T2T/ASM/tight-band stocks in download")
    download.add_argument("--max-symbols", type=int, default=0, help="Optional cap on number of symbols (0 = no cap)")
    download.add_argument("--batch-size", type=int, default=0, help="Yahoo download batch size (0 = auto: 40 intraday, 80 daily)")
    download.add_argument("--years", type=float, default=None, help="Lookback years from today (e.g. 5 for 5-year 1d history)")
    download.add_argument("--start", default=None, help="Start date YYYY-MM-DD (required unless --years is set)")
    download.add_argument("--end", default=None, help="End date YYYY-MM-DD exclusive (required unless --years is set)")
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

    ly = sub.add_parser(
        "live-yahoo",
        help="Run 24/7 or shift-bounded next-second NSE Dual-Track live scanner on yfinance with instant Telegram alerts",
    )
    ly.add_argument("--tickers", default="ALL", help="Comma-separated NSE symbols or 'ALL' for full ~2,458 NSE EQ universe")
    ly.add_argument("--symbols-file", default=None, help="Optional file with one NSE symbol per line (overrides --tickers ALL)")
    ly.add_argument("--feed", choices=["yfinance", "yahoo_v8"], default="yfinance", help="Datafeed backend: yfinance (default, CI-safe) or yahoo_v8 (direct JSON)")
    ly.add_argument("--batch-size", type=int, default=80, help="Batch size for cold symbols during live 5m yfinance polling (default 80; hot symbols always polled first)")
    ly.add_argument("--no-live-intrabar", action="store_true", help="Disable live running-candle alerts before 5m close (alert only after candle closes)")
    ly.add_argument("--no-bar1-ignition", action="store_true", help="Disable Bar-1 Accumulation Ignition alerts on the 1st running candle out of a tight coil")
    # (--no-1m-ignition-* opt-outs come from add_strategy_args, shared with backtest/optimize)
    ly.add_argument(
        "--pullback-reclaim-alerts",
        action="store_true",
        default=True,
        help="Enable informational Telegram '2nd-Chance Pullback Watch / Reclaim' (VP12) alerts strictly for Volscan stocks (ON by default; never consumes V00 daily cap)",
    )
    ly.add_argument(
        "--no-pullback-reclaim-alerts",
        action="store_true",
        help="Disable informational Telegram '2nd-Chance Pullback Watch / Reclaim' (VP12) alerts",
    )
    ly.add_argument("--intrabar-min-elapsed", type=float, default=45.0, help="Min seconds elapsed into a running 5m bar before live intrabar alerts can fire (default 45s)")
    ly.add_argument("--telegram", action="store_true", help="Send instant Telegram alerts via TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID")
    ly.add_argument("--test-telegram", action="store_true", help="Send an immediate Telegram test ping and exit")
    ly.add_argument("--dry-run", action="store_true", help="Print formatted alerts to console without sending Telegram messages")
    ly.add_argument("--once", action="store_true", help="Run one immediate warmup + scan cycle and exit")
    ly.add_argument("--stop-after-ist", default="", help="Optional HH:MM IST cutoff to exit cleanly (e.g. 12:35 or 14:40 for GitHub Actions shifts)")
    ly.add_argument("--max-runtime-minutes", type=int, default=0, help="Optional max runtime in minutes before clean exit (0 = run indefinitely)")
    ly.add_argument("--wait-for-open", action="store_true", help="Keep sleeping overnight when NSE market is closed (for 24/7 Docker daemons; default exits immediately when closed)")
    ly.add_argument("--workers", type=int, default=24, help="Concurrent HTTP polling workers for yahoo_v8 mode (default 24)")
    ly.add_argument("--no-prefilter", action="store_true", help="Disable Stage-1 lossless daily pre-filter (scan all symbols every bar)")
    ly.add_argument("--no-confirm-watch", action="store_true", help="Disable 2s live-price watcher for Track B confirm-high breakouts")
    ly.add_argument("--no-daily-cap", action="store_true", help="Alert on all signals even after max_trades_per_day (3) is reached")
    ly.add_argument("--no-startup-ping", action="store_true", help="Do not send the online startup status message to Telegram")
    ly.add_argument("--state-file", default="runs/live_seen_alerts.json", help="Persistent JSON deduplication state file")
    ly.add_argument("--alert-log", default="runs/live_alerts.jsonl", help="Append-only JSONL audit log of fired alerts")
    ly.add_argument("--no-state", action="store_true", help="Disable persistent deduplication state file")
    add_strategy_args(ly)
    ly.set_defaults(func=cmd_live_yahoo)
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
