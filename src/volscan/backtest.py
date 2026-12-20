from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import StrategyConfig
from .indicators import add_features, prepare_bars

TRADE_COLUMNS = [
    "symbol",
    "timeframe",
    "session",
    "signal_time",
    "entry_time",
    "exit_time",
    "entry_price",
    "entry_candle_low",
    "stop_price",
    "risk",
    "risk_pct",
    "tp1_price",
    "tp1_hit",
    "tp1_time",
    "tp1_bars",
    "tp1_partial_pct",
    "runner_exit_price",
    "exit_price",
    "entry_ema9",
    "exit_ema9",
    "atr",
    "rvol",
    "breakout_line",
    "vwap",
    "exit_reason",
    "gross_return",
    "net_return",
    "gross_r",
    "net_r",
    "mfe_pct",
    "mae_pct",
    "mfe_r",
    "mae_r",
    "stopped_then_tp1",
    "holding_bars",
]


MULTIDAY_TIMEFRAMES = {"1d", "1wk", "1mo", "d", "daily"}


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame(columns=TRADE_COLUMNS)


def _session_window(ts: pd.Timestamp) -> str:
    hm = ts.strftime("%H:%M")
    if hm < "10:15":
        return "09:15-10:15 (Open)"
    if hm < "13:00":
        return "10:15-13:00 (Mid)"
    if hm < "14:30":
        return "13:00-14:30 (Afternoon)"
    return "14:30-15:30 (Late)"


def _rvol_bucket(rvol: float) -> str:
    if rvol < 5.0:
        return "3x-5x"
    if rvol < 10.0:
        return "5x-10x"
    if rvol < 50.0:
        return "10x-50x"
    return "50x+"


def _max_streak(flags: list[bool]) -> int:
    best = 0
    cur = 0
    for f in flags:
        if f:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def _group_breakdown(df: pd.DataFrame, col: str) -> list[dict]:
    rows: list[dict] = []
    if len(df) == 0:
        return rows
    total = len(df)
    for key, grp in df.groupby(col, sort=False):
        n = len(grp)
        wins = int((grp["net_return"] > 0).sum())
        tp1_hits = int(grp["tp1_hit"].sum())
        rows.append(
            {
                "bucket": str(key),
                "trades": n,
                "share_pct": float(n / total),
                "win_rate": float(wins / n),
                "tp1_hit_rate": float(tp1_hits / n),
                "avg_net_return": float(grp["net_return"].mean()),
                "total_net_return": float(grp["net_return"].sum()),
                "avg_net_r": float(grp["net_r"].mean()),
            }
        )
    return rows


def compute_metrics(
    trades_df: pd.DataFrame,
    total_signals: int = 0,
    config: StrategyConfig | None = None,
) -> dict:
    """Compute comprehensive performance, accuracy and diagnostic metrics for optimization."""

    config = config or StrategyConfig()
    if len(trades_df) == 0:
        return {
            "total_signals": int(total_signals),
            "trades": 0,
            "signal_conversion_rate": 0.0,
            "wins": 0,
            "losses": 0,
            "breakeven": 0,
            "win_rate": 0.0,
            "gross_win_rate": 0.0,
            "tp1_hits": 0,
            "tp1_hit_rate": 0.0,
            "directional_accuracy": 0.0,
            "profit_factor": 0.0,
            "payoff_ratio": 0.0,
            "expectancy_pct": 0.0,
            "expectancy_r": 0.0,
            "avg_gross_return": 0.0,
            "avg_net_return": 0.0,
            "avg_win_return": 0.0,
            "avg_loss_return": 0.0,
            "total_gross_return": 0.0,
            "total_net_return": 0.0,
            "compounded_net_return": 0.0,
            "cost_drag_total": 0.0,
            "median_net_return": 0.0,
            "best_net_return": 0.0,
            "worst_net_return": 0.0,
            "avg_gross_r": 0.0,
            "avg_net_r": 0.0,
            "total_net_r": 0.0,
            "max_drawdown": 0.0,
            "sharpe_trade": 0.0,
            "sortino_trade": 0.0,
            "max_consecutive_wins": 0,
            "max_consecutive_losses": 0,
            "avg_holding_bars": 0.0,
            "avg_risk_pct": 0.0,
            "avg_mfe_pct": 0.0,
            "avg_mae_pct": 0.0,
            "avg_mfe_r": 0.0,
            "avg_mae_r": 0.0,
            "capture_efficiency": 0.0,
            "stop_exits": 0,
            "tp1_exits": 0,
            "ema9_trail_exits": 0,
            "eod_exits": 0,
            "end_of_data_exits": 0,
            "be_stop_exits": 0,
            "stop_after_tp1_exits": 0,
            "stop_rate": 0.0,
            "ema9_trail_rate": 0.0,
            "eod_rate": 0.0,
            "stopped_then_tp1_count": 0,
            "stopped_then_tp1_rate": 0.0,
            "start_date": None,
            "end_date": None,
            "by_year": [],
            "by_exit_reason": [],
            "by_session_window": [],
            "by_rvol_bucket": [],
            "by_symbol": [],
        }

    df = trades_df.sort_values("entry_time").reset_index(drop=True)
    n = len(df)
    net = df["net_return"]
    gross = df["gross_return"]

    win_mask = net > 0
    loss_mask = net < 0
    wins = int(win_mask.sum())
    losses = int(loss_mask.sum())
    breakeven = int((net == 0).sum())

    gross_wins = int((gross > 0).sum())
    tp1_hits = int(df["tp1_hit"].sum())
    # Directional accuracy: trade moved favorably by at least +0.5R before exit.
    dir_hits = int((df["mfe_r"] >= 0.5).sum())

    win_sum = float(net[win_mask].sum()) if wins else 0.0
    loss_sum = float(abs(net[loss_mask].sum())) if losses else 0.0
    if loss_sum > 0:
        profit_factor = float(win_sum / loss_sum)
    elif win_sum > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    avg_win = float(net[win_mask].mean()) if wins else 0.0
    avg_loss = float(net[loss_mask].mean()) if losses else 0.0
    if losses > 0 and avg_loss < 0:
        payoff_ratio = float(avg_win / abs(avg_loss))
    elif wins > 0:
        payoff_ratio = float("inf")
    else:
        payoff_ratio = 0.0

    # Compounded equity curve and max drawdown (100% allocated sequentially per trade).
    equity = (1.0 + net).cumprod()
    peak = equity.cummax()
    drawdown = (equity - peak) / peak
    max_dd = float(abs(drawdown.min())) if len(drawdown) else 0.0
    compounded = float(equity.iloc[-1] - 1.0) if len(equity) else 0.0

    std_net = float(net.std(ddof=1)) if n >= 2 else 0.0
    sharpe_trade = float(net.mean() / std_net) if std_net > 0 else 0.0

    downside = net[net < 0]
    down_std = float(np.sqrt((downside**2).mean())) if len(downside) else 0.0
    sortino_trade = float(net.mean() / down_std) if down_std > 0 else 0.0

    stop_exits = int((df["exit_reason"] == "stop").sum())
    tp1_exits = int((df["exit_reason"] == "tp1").sum())
    ema9_trail_exits = int((df["exit_reason"] == "ema9_trail").sum())
    eod_exits = int((df["exit_reason"] == "eod").sum())
    end_of_data_exits = int((df["exit_reason"] == "end_of_data").sum())
    be_stop_exits = int((df["exit_reason"] == "be_stop").sum())
    stop_after_tp1_exits = int((df["exit_reason"] == "stop_after_tp1").sum())

    stopped_then_tp1_count = int(df["stopped_then_tp1"].sum())
    stopped_then_tp1_rate = float(stopped_then_tp1_count / stop_exits) if stop_exits > 0 else 0.0

    avg_mfe = float(df["mfe_pct"].mean())
    avg_net = float(net.mean())
    capture_eff = float(avg_net / avg_mfe) if avg_mfe > 0 else 0.0

    enriched = df.copy()
    entry_ts = pd.to_datetime(enriched["entry_time"])
    exit_ts = pd.to_datetime(enriched["exit_time"])
    enriched["year"] = entry_ts.dt.year.astype(str)
    enriched["session_window"] = entry_ts.map(_session_window)
    enriched["rvol_bucket"] = enriched["rvol"].map(_rvol_bucket)

    by_year = sorted(_group_breakdown(enriched, "year"), key=lambda r: r["bucket"])

    return {
        "total_signals": int(total_signals),
        "trades": int(n),
        "signal_conversion_rate": float(n / total_signals) if total_signals > 0 else 0.0,
        "wins": wins,
        "losses": losses,
        "breakeven": breakeven,
        "win_rate": float(wins / n),
        "gross_win_rate": float(gross_wins / n),
        "tp1_hits": tp1_hits,
        "tp1_hit_rate": float(tp1_hits / n),
        "directional_accuracy": float(dir_hits / n),
        "profit_factor": None if math.isinf(profit_factor) else profit_factor,
        "payoff_ratio": None if math.isinf(payoff_ratio) else payoff_ratio,
        "expectancy_pct": avg_net,
        "expectancy_r": float(df["net_r"].mean()),
        "avg_gross_return": float(gross.mean()),
        "avg_net_return": avg_net,
        "avg_win_return": avg_win,
        "avg_loss_return": avg_loss,
        "total_gross_return": float(gross.sum()),
        "total_net_return": float(net.sum()),
        "compounded_net_return": compounded,
        "cost_drag_total": float(gross.sum() - net.sum()),
        "median_net_return": float(net.median()),
        "best_net_return": float(net.max()),
        "worst_net_return": float(net.min()),
        "avg_gross_r": float(df["gross_r"].mean()),
        "avg_net_r": float(df["net_r"].mean()),
        "total_net_r": float(df["net_r"].sum()),
        "max_drawdown": max_dd,
        "sharpe_trade": sharpe_trade,
        "sortino_trade": sortino_trade,
        "max_consecutive_wins": _max_streak(win_mask.tolist()),
        "max_consecutive_losses": _max_streak(loss_mask.tolist()),
        "avg_holding_bars": float(df["holding_bars"].mean()),
        "avg_risk_pct": float(df["risk_pct"].mean()),
        "avg_mfe_pct": avg_mfe,
        "avg_mae_pct": float(df["mae_pct"].mean()),
        "avg_mfe_r": float(df["mfe_r"].mean()),
        "avg_mae_r": float(df["mae_r"].mean()),
        "capture_efficiency": capture_eff,
        "stop_exits": stop_exits,
        "tp1_exits": tp1_exits,
        "ema9_trail_exits": ema9_trail_exits,
        "eod_exits": eod_exits,
        "end_of_data_exits": end_of_data_exits,
        "be_stop_exits": be_stop_exits,
        "stop_after_tp1_exits": stop_after_tp1_exits,
        "stop_rate": float(stop_exits / n),
        "ema9_trail_rate": float(ema9_trail_exits / n),
        "eod_rate": float((eod_exits + end_of_data_exits) / n),
        "stopped_then_tp1_count": stopped_then_tp1_count,
        "stopped_then_tp1_rate": stopped_then_tp1_rate,
        "start_date": entry_ts.min().strftime("%Y-%m-%d"),
        "end_date": exit_ts.max().strftime("%Y-%m-%d"),
        "by_year": by_year,
        "by_exit_reason": _group_breakdown(enriched, "exit_reason"),
        "by_session_window": _group_breakdown(enriched, "session_window"),
        "by_rvol_bucket": _group_breakdown(enriched, "rvol_bucket"),
        "by_symbol": sorted(
            _group_breakdown(enriched, "symbol"),
            key=lambda r: (r["total_net_return"], r["trades"]),
            reverse=True,
        ),
    }


def run_backtest(
    bars: pd.DataFrame, config: StrategyConfig | None = None
) -> tuple[pd.DataFrame, dict]:
    """Backtest completed 5m massive-volume breakout signals.

    Execution rules (all configurable via StrategyConfig):
    - Entry: at the close of the completed signal candle.
    - Stop Loss: entry candle low minus sl_buffer_pct (default 0.02%).
    - TP1: entry + tp1_rr * risk (default 1:2 R:R). Books tp1_partial_pct (default 50%)
      at TP1 and trails the remaining position.
    - Trail Target: hold until any subsequent 5m candle closes below EMA9 (trail_ema_period).
      By default trailing activates once TP1 is hit (trail_after_tp1_only=True); set
      trail_after_tp1_only=False to exit on any 5m close below EMA9.
    - EOD Exit: exit remaining position at session close (or eod_time cutoff) if neither SL
      nor EMA9 trail is hit.
    - One open trade per symbol/timeframe. Conservative stop-first rule if both SL and TP1
      are touched in the same candle. Costs charged as round_trip_cost_bps on return.
    """

    config = config or StrategyConfig()
    if not (0.0 <= config.tp1_partial_pct <= 1.0):
        raise ValueError("tp1_partial_pct must be between 0.0 and 1.0")
    if config.tp1_rr <= 0:
        raise ValueError("tp1_rr must be > 0")
    if config.sl_buffer_pct < 0:
        raise ValueError("sl_buffer_pct must be >= 0")

    features = add_features(prepare_bars(bars), config)

    valid = (
        features["rvol"].ge(config.rvol_threshold)
        & features["is_breakout"]
        & features["close"].ge(config.min_close)
    )
    if config.require_above_vwap:
        valid &= features["above_vwap"]
    features["is_signal"] = valid & features["rvol"].notna()

    total_signals = int(features["is_signal"].sum())
    cost_frac = config.round_trip_cost_bps / 10000.0
    trades: list[dict] = []

    for (symbol, timeframe), group in features.groupby(["symbol", "timeframe"], sort=False):
        g = group.sort_values("timestamp").reset_index(drop=True)
        n = len(g)
        is_multiday = str(timeframe).lower() in MULTIDAY_TIMEFRAMES

        # Precompute last bar index of each trading session for intraday EOD exits.
        session_end_map: dict = {}
        if not is_multiday:
            for sess, sgrp in g.groupby("session", sort=False):
                if config.eod_time:
                    eligible = sgrp[sgrp["clock_slot"] <= config.eod_time]
                    end_idx = int(eligible.index[-1]) if len(eligible) else int(sgrp.index[-1])
                else:
                    end_idx = int(sgrp.index[-1])
                session_end_map[sess] = end_idx

        next_available_idx = 0
        for i in range(n):
            if not bool(g.at[i, "is_signal"]):
                continue
            if i < next_available_idx:
                continue

            sess = g.at[i, "session"]
            horizon_end_idx = (n - 1) if is_multiday else session_end_map[sess]
            # Need at least one subsequent bar after entry close.
            if i >= horizon_end_idx:
                continue

            entry_price = float(g.at[i, "close"])
            entry_low = float(g.at[i, "low"])
            stop_price = entry_low * (1.0 - config.sl_buffer_pct)
            risk = entry_price - stop_price
            if entry_price <= 0 or risk <= 0:
                continue

            tp1_price = entry_price + config.tp1_rr * risk
            active_stop = stop_price
            tp1_hit = False
            tp1_time = pd.NaT
            tp1_bars = None
            realized_frac = 0.0

            exit_idx = None
            runner_exit_price = None
            exit_reason = None

            max_high = entry_price
            min_low = entry_price

            for j in range(i + 1, horizon_end_idx + 1):
                hi = float(g.at[j, "high"])
                lo = float(g.at[j, "low"])
                cl = float(g.at[j, "close"])
                ema_val = g.at[j, "trail_ema"]

                max_high = max(max_high, hi)
                min_low = min(min_low, lo)

                # 1) Hard stop-loss check first (conservative if SL and TP1 both touched in bar j).
                if lo <= active_stop:
                    exit_idx = j
                    runner_exit_price = active_stop
                    if tp1_hit and config.move_sl_to_breakeven_after_tp1:
                        exit_reason = "be_stop"
                    elif tp1_hit:
                        exit_reason = "stop_after_tp1"
                    else:
                        exit_reason = "stop"
                    break

                # 2) TP1 (1:2 R:R) check.
                if not tp1_hit and hi >= tp1_price:
                    tp1_hit = True
                    tp1_time = g.at[j, "timestamp"]
                    tp1_bars = int(j - i)
                    if config.tp1_partial_pct >= 1.0:
                        exit_idx = j
                        runner_exit_price = tp1_price
                        exit_reason = "tp1"
                        break
                    if config.tp1_partial_pct > 0.0:
                        realized_frac = config.tp1_partial_pct
                    if config.move_sl_to_breakeven_after_tp1:
                        active_stop = max(active_stop, entry_price)

                # 3) EMA9 trailing target exit: any candle close below EMA9.
                can_trail = tp1_hit or (not config.trail_after_tp1_only)
                if can_trail and pd.notna(ema_val) and cl < float(ema_val):
                    exit_idx = j
                    runner_exit_price = cl
                    exit_reason = "ema9_trail"
                    break

            # 4) EOD exit (intraday) or end-of-data exit (multi-day) if neither SL nor trail hit.
            if exit_idx is None:
                exit_idx = horizon_end_idx
                runner_exit_price = float(g.at[exit_idx, "close"])
                exit_reason = "end_of_data" if is_multiday else "eod"

            # Blend partial TP1 booking + runner exit.
            if realized_frac > 0.0 and exit_reason != "tp1":
                exit_price = realized_frac * tp1_price + (1.0 - realized_frac) * runner_exit_price
            else:
                exit_price = float(runner_exit_price)

            # Diagnostic: if stopped out before TP1, would TP1 have been reached shortly after?
            stopped_then_tp1 = False
            if exit_reason == "stop" and exit_idx < horizon_end_idx:
                lookahead_end = min(exit_idx + 10, horizon_end_idx) if is_multiday else horizon_end_idx
                later_high = float(g.loc[exit_idx + 1 : lookahead_end, "high"].max())
                stopped_then_tp1 = later_high >= tp1_price

            gross_ret = (exit_price - entry_price) / entry_price
            net_ret = gross_ret - cost_frac
            gross_r = (exit_price - entry_price) / risk
            net_r = (net_ret * entry_price) / risk

            mfe_pct = (max_high - entry_price) / entry_price
            mae_pct = (min_low - entry_price) / entry_price
            mfe_r = (max_high - entry_price) / risk
            mae_r = (min_low - entry_price) / risk

            atr_val = g.at[i, "atr"]
            trades.append(
                {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "session": str(sess),
                    "signal_time": g.at[i, "timestamp"],
                    "entry_time": g.at[i, "timestamp"],
                    "exit_time": g.at[exit_idx, "timestamp"],
                    "entry_price": entry_price,
                    "entry_candle_low": entry_low,
                    "stop_price": stop_price,
                    "risk": risk,
                    "risk_pct": risk / entry_price,
                    "tp1_price": tp1_price,
                    "tp1_hit": bool(tp1_hit),
                    "tp1_time": tp1_time,
                    "tp1_bars": tp1_bars,
                    "tp1_partial_pct": float(config.tp1_partial_pct),
                    "runner_exit_price": float(runner_exit_price),
                    "exit_price": float(exit_price),
                    "entry_ema9": float(g.at[i, "trail_ema"]) if pd.notna(g.at[i, "trail_ema"]) else np.nan,
                    "exit_ema9": float(g.at[exit_idx, "trail_ema"]) if pd.notna(g.at[exit_idx, "trail_ema"]) else np.nan,
                    "atr": float(atr_val) if pd.notna(atr_val) else np.nan,
                    "rvol": float(g.at[i, "rvol"]),
                    "breakout_line": float(g.at[i, "breakout_line"]),
                    "vwap": float(g.at[i, "vwap"]),
                    "exit_reason": exit_reason,
                    "gross_return": gross_ret,
                    "net_return": net_ret,
                    "gross_r": gross_r,
                    "net_r": net_r,
                    "mfe_pct": mfe_pct,
                    "mae_pct": mae_pct,
                    "mfe_r": mfe_r,
                    "mae_r": mae_r,
                    "stopped_then_tp1": bool(stopped_then_tp1),
                    "holding_bars": int(exit_idx - i),
                }
            )
            next_available_idx = exit_idx + 1

    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS) if trades else _empty_trades()
    metrics = compute_metrics(trades_df, total_signals=total_signals, config=config)
    return trades_df, metrics
