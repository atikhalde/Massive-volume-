from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .backtest import run_backtest
from .config import StrategyConfig


def _split_half_stats(trades: pd.DataFrame) -> dict:
    if len(trades) == 0:
        return {"nov_trades": 0, "nov_wr": 0.0, "nov_pf": 0.0, "dec_trades": 0, "dec_wr": 0.0, "dec_pf": 0.0}
    ts = pd.to_datetime(trades["entry_time"])
    nov = trades[ts.dt.month == 11]
    dec = trades[ts.dt.month == 12]

    def _sub(df: pd.DataFrame) -> tuple[int, float, float]:
        if len(df) == 0:
            return 0, 0.0, 0.0
        wr = float((df["net_return"] > 0).mean())
        w = float(df.loc[df["net_return"] > 0, "net_return"].sum())
        l = float(-df.loc[df["net_return"] < 0, "net_return"].sum())
        pf = round(w / l, 2) if l > 0 else (99.0 if w > 0 else 0.0)
        return int(len(df)), round(wr * 100, 1), pf

    n_n, n_wr, n_pf = _sub(nov)
    d_n, d_wr, d_pf = _sub(dec)
    return {
        "nov_trades": n_n,
        "nov_wr": n_wr,
        "nov_pf": n_pf,
        "dec_trades": d_n,
        "dec_wr": d_wr,
        "dec_pf": d_pf,
    }


def _eval_variant(bars: pd.DataFrame, name: str, cfg: StrategyConfig) -> dict:
    trades, m = run_backtest(bars, cfg)
    sig = trades[trades["symbol"] == "SIGACHI"] if len(trades) else trades
    sig_ret = round(float(sig["net_return"].sum()) * 100, 2) if len(sig) else None
    sig_cnt = int(len(sig))
    row = {
        "name": name,
        "trades": int(m["trades"]),
        "win_rate_pct": round(float(m["win_rate"]) * 100, 2),
        "tp1_hit_pct": round(float(m["tp1_hit_rate"]) * 100, 2),
        "dir_acc_pct": round(float(m["directional_accuracy"]) * 100, 2),
        "profit_factor": None if m["profit_factor"] is None else round(float(m["profit_factor"]), 2),
        "payoff_ratio": None if m["payoff_ratio"] is None else round(float(m["payoff_ratio"]), 2),
        "expectancy_r": round(float(m["expectancy_r"]), 3),
        "avg_net_pct": round(float(m["avg_net_return"]) * 100, 2),
        "total_net_pct": round(float(m["total_net_return"]) * 100, 2),
        "total_gross_pct": round(float(m["total_gross_return"]) * 100, 2),
        "max_dd_pct": round(float(m["max_drawdown"]) * 100, 2),
        "capture_eff_pct": round(float(m["capture_efficiency"]) * 100, 1),
        "avg_win_pct": round(float(m["avg_win_return"]) * 100, 2),
        "avg_loss_pct": round(float(m["avg_loss_return"]) * 100, 2),
        "stop_exits": int(m["stop_exits"]),
        "be_exits": int(m["be_stop_exits"]),
        "trail_exits": int(m["ema9_trail_exits"]),
        "eod_exits": int(m["eod_exits"]),
        "sigachi_trades": sig_cnt,
        "sigachi_net_pct": sig_ret,
    }
    row.update(_split_half_stats(trades))
    return row


def run_research_sweep(bars: pd.DataFrame, out_json: str | Path) -> dict:
    """Systematically benchmark Entry, SL/Breakeven, Trailing/Targets, and Joint Accuracy Champions."""

    base = StrategyConfig()

    # Pre-filter to symbols that trigger at least 1 loose candidate signal (keeps sweep under 30s on 2,374 NSE stocks).
    loose = replace(
        base,
        rvol_threshold=10.0,
        max_prior_vol_ratio=0.75,
        breakout_buffer_pct=0.010,
        min_turnover=2_500_000.0,
    )
    loose_trades, _ = run_backtest(bars, loose)
    cand_syms = set(loose_trades["symbol"].astype(str).unique().tolist()) | {"SIGACHI"}
    sym_col = bars["symbol"].astype(str).str.upper().str.strip()
    sub_bars = bars.loc[sym_col.isin(cand_syms)].copy()

    # 1. Best Entry Point & Accuracy Filters
    entry_variants: list[tuple[str, StrategyConfig]] = [
        ("baseline_close", base),
        ("entry_confirm_high", replace(base, entry_mode="confirm_high")),
        ("entry_pullback_mid", replace(base, entry_mode="pullback_mid")),
        ("skip_lunch_1230_1330", replace(base, skip_lunch_window=True)),
        ("window_1000_1230", replace(base, entry_end_time="12:30")),
        ("max_vwap_ext_3.5pct", replace(base, max_vwap_ext_pct=0.035)),
        ("max_vwap_ext_3.0pct", replace(base, max_vwap_ext_pct=0.030)),
        ("min_turnover_50L", replace(base, min_turnover=5_000_000.0)),
        ("min_turnover_1Cr", replace(base, min_turnover=10_000_000.0)),
        ("min_price_50", replace(base, min_close=50.0)),
        ("min_price_100", replace(base, min_close=100.0)),
        ("rvol_20x_sma50", replace(base, rvol_threshold=20.0)),
        ("rvol_10x_sma50", replace(base, rvol_threshold=10.0)),
        ("rvol_5x_chartink_sma50", replace(base, volume_baseline_mode="sma_inclusive", rvol_threshold=5.0)),
        ("dry_0.55", replace(base, max_prior_vol_ratio=0.55)),
        ("dry_0.75", replace(base, max_prior_vol_ratio=0.75)),
        ("confirm_high+skip_lunch", replace(base, entry_mode="confirm_high", skip_lunch_window=True)),
        ("confirm_high+vwap3.5+skip_lunch", replace(base, entry_mode="confirm_high", skip_lunch_window=True, max_vwap_ext_pct=0.035)),
    ]

    # 2. Best Stop Loss & Breakeven Protection
    sl_variants: list[tuple[str, StrategyConfig]] = [
        ("sl_candle_low_0.02pct", base),
        ("sl_candle_low_0.15pct", replace(base, sl_buffer_pct=0.0015)),
        ("sl_candle_low_0.30pct", replace(base, sl_buffer_pct=0.0030)),
        ("sl_candle_mid", replace(base, sl_mode="candle_mid")),
        ("sl_ema9", replace(base, sl_mode="ema9")),
        ("sl_low+be_at_0.5R", replace(base, be_trigger_r=0.5)),
        ("sl_low+be_at_0.75R", replace(base, be_trigger_r=0.75)),
        ("sl_low+be_at_1.0R", replace(base, be_trigger_r=1.0)),
        ("sl_low+be_at_1.5R", replace(base, be_trigger_r=1.5)),
        ("sl_mid+be_at_1.0R", replace(base, sl_mode="candle_mid", be_trigger_r=1.0)),
        ("sl_ema9+be_at_1.0R", replace(base, sl_mode="ema9", be_trigger_r=1.0)),
    ]

    # 3. Best Trailing & Target Mix (Capture Max Move)
    trail_variants: list[tuple[str, StrategyConfig]] = [
        ("trail_ema9_after_tp1_50pct", base),
        ("trail_ema9_100pct_runner", replace(base, tp1_partial_pct=0.0)),
        ("trail_ema9_30pct_tp1", replace(base, tp1_partial_pct=0.3)),
        ("trail_ema9_fixed_tp1_1.5R", replace(base, tp1_rr=1.5, tp1_partial_pct=1.0)),
        ("trail_ema9_fixed_tp1_2.0R", replace(base, tp1_rr=2.0, tp1_partial_pct=1.0)),
        ("trail_ema9_tp1_1.5R_50pct", replace(base, tp1_rr=1.5, tp1_partial_pct=0.5)),
        ("trail_ema9_tp1_2.5R_50pct", replace(base, tp1_rr=2.5, tp1_partial_pct=0.5)),
        ("trail_ema9_from_bar1_0pct", replace(base, trail_trigger_r=0.0, tp1_partial_pct=0.0)),
        ("trail_ema9_from_bar1_50pct", replace(base, trail_trigger_r=0.0, tp1_partial_pct=0.5)),
        ("trail_ema9_after_0.75R_0pct", replace(base, trail_trigger_r=0.75, tp1_partial_pct=0.0)),
        ("trail_ema9_after_1.0R_0pct", replace(base, trail_trigger_r=1.0, tp1_partial_pct=0.0)),
        ("trail_ema9_after_1.0R_50pct", replace(base, trail_trigger_r=1.0, tp1_partial_pct=0.5)),
        ("trail_ema5_after_tp1_0pct", replace(base, trail_ema_period=5, tp1_partial_pct=0.0)),
        ("trail_ema15_from_bar1_0pct", replace(base, trail_ema_period=15, trail_trigger_r=0.0, tp1_partial_pct=0.0)),
        ("trail_ema15_after_1.0R_0pct", replace(base, trail_ema_period=15, trail_trigger_r=1.0, tp1_partial_pct=0.0)),
        ("trail_ema15_after_tp1_0pct", replace(base, trail_ema_period=15, tp1_partial_pct=0.0)),
        ("trail_ema20_from_bar1_0pct", replace(base, trail_ema_period=20, trail_trigger_r=0.0, tp1_partial_pct=0.0)),
        ("trail_ema20_after_1.0R_0pct", replace(base, trail_ema_period=20, trail_trigger_r=1.0, tp1_partial_pct=0.0)),
    ]

    # 4. Joint Accuracy-First & Max-Move Candidates
    joint_variants: list[tuple[str, StrategyConfig]] = [
        ("J1_skipLunch+vwap3.5+be1R+ema9_from_bar1", replace(base, skip_lunch_window=True, max_vwap_ext_pct=0.035, be_trigger_r=1.0, trail_trigger_r=0.0, tp1_partial_pct=0.0)),
        ("J2_skipLunch+vwap3.5+be0.75R+ema9_from1R", replace(base, skip_lunch_window=True, max_vwap_ext_pct=0.035, be_trigger_r=0.75, trail_trigger_r=1.0, tp1_partial_pct=0.0)),
        ("J3_skipLunch+vwap3.5+be1R+ema15_from0R", replace(base, skip_lunch_window=True, max_vwap_ext_pct=0.035, be_trigger_r=1.0, trail_ema_period=15, trail_trigger_r=0.0, tp1_partial_pct=0.0)),
        ("J4_skipLunch+vwap3.5+be1R+ema9_tp1.5_50p", replace(base, skip_lunch_window=True, max_vwap_ext_pct=0.035, be_trigger_r=1.0, tp1_rr=1.5, tp1_partial_pct=0.5)),
        ("J5_skipLunch+vwap3.5+slMid+be1R+ema9_0p", replace(base, skip_lunch_window=True, max_vwap_ext_pct=0.035, sl_mode="candle_mid", be_trigger_r=1.0, tp1_partial_pct=0.0)),
        ("J6_skipLunch+vwap3.5+slEma9+be1R+ema9_0p", replace(base, skip_lunch_window=True, max_vwap_ext_pct=0.035, sl_mode="ema9", be_trigger_r=1.0, tp1_partial_pct=0.0)),
        ("J7_confirmHi+skipLunch+vwap3.5+be1R+ema9_0p", replace(base, entry_mode="confirm_high", skip_lunch_window=True, max_vwap_ext_pct=0.035, be_trigger_r=1.0, tp1_partial_pct=0.0)),
        ("J8_confirmHi+skipLunch+vwap3.5+be1R+ema15_0R", replace(base, entry_mode="confirm_high", skip_lunch_window=True, max_vwap_ext_pct=0.035, be_trigger_r=1.0, trail_ema_period=15, trail_trigger_r=0.0, tp1_partial_pct=0.0)),
        ("J9_confirmHi+skipLunch+vwap3.5+be0.75R+tp1.5_50p", replace(base, entry_mode="confirm_high", skip_lunch_window=True, max_vwap_ext_pct=0.035, be_trigger_r=0.75, tp1_rr=1.5, tp1_partial_pct=0.5)),
        ("J10_win10_1230+vwap3.5+be1R+ema9_0p", replace(base, entry_end_time="12:30", max_vwap_ext_pct=0.035, be_trigger_r=1.0, tp1_partial_pct=0.0)),
        ("J11_skipLunch+vwap3.5+turn50L+be1R+ema9_0p", replace(base, skip_lunch_window=True, max_vwap_ext_pct=0.035, min_turnover=5_000_000.0, be_trigger_r=1.0, tp1_partial_pct=0.0)),
        ("J12_confirmHi+skipLunch+turn50L+be1R+ema9_0p", replace(base, entry_mode="confirm_high", skip_lunch_window=True, min_turnover=5_000_000.0, be_trigger_r=1.0, tp1_partial_pct=0.0)),
    ]

    results = {
        "candidate_symbols": len(cand_syms),
        "entry_experiments": [_eval_variant(sub_bars, n, c) for n, c in entry_variants],
        "sl_experiments": [_eval_variant(sub_bars, n, c) for n, c in sl_variants],
        "trailing_experiments": [_eval_variant(sub_bars, n, c) for n, c in trail_variants],
        "joint_experiments": [_eval_variant(sub_bars, n, c) for n, c in joint_variants],
    }

    out = Path(out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
