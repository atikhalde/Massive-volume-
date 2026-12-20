from __future__ import annotations

import pandas as pd

from .config import StrategyConfig
from .indicators import add_features, prepare_bars


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "symbol", "timeframe", "signal_time", "entry_time", "exit_time",
            "entry_price", "exit_price", "stop_price", "target_price", "atr",
            "rvol", "breakout_line", "vwap", "exit_reason",
            "gross_return", "net_return", "holding_bars",
        ]
    )


def run_backtest(
    bars: pd.DataFrame, config: StrategyConfig | None = None
) -> tuple[pd.DataFrame, dict]:
    """Backtest completed-bar volume-breakout signals.

    A signal is evaluated only after its candle closes. Entry is at the next bar's
    open. Stop/target are ATR multiples from entry. One open trade per
    symbol/timeframe. If a bar touches both stop and target, stop is assumed first.
    Costs are charged as round_trip_cost_bps on return.
    """

    config = config or StrategyConfig()
    features = add_features(prepare_bars(bars), config)

    valid = (
        features["rvol"].ge(config.rvol_threshold)
        & features["is_breakout"]
        & features["close"].ge(config.min_close)
    )
    if config.require_above_vwap:
        valid &= features["above_vwap"]
    features["is_signal"] = valid & features["rvol"].notna()

    cost_frac = config.round_trip_cost_bps / 10000.0
    trades: list[dict] = []

    for (symbol, timeframe), group in features.groupby(["symbol", "timeframe"], sort=False):
        g = group.sort_values("timestamp").reset_index(drop=True)
        n = len(g)
        next_available_idx = 0
        for i in range(n):
            if not bool(g.at[i, "is_signal"]):
                continue
            if i < next_available_idx:
                continue
            entry_idx = i + 1
            if entry_idx >= n:
                continue
            atr_val = g.at[i, "atr"]
            if pd.isna(atr_val) or float(atr_val) <= 0:
                continue
            atr = float(atr_val)
            entry_price = float(g.at[entry_idx, "open"])
            if entry_price <= 0:
                continue
            stop_price = entry_price - config.stop_atr * atr
            target_price = entry_price + config.target_atr * atr

            exit_idx = None
            exit_price = None
            exit_reason = None
            last_idx = min(entry_idx + config.max_holding_bars - 1, n - 1)
            for j in range(entry_idx, last_idx + 1):
                hi = float(g.at[j, "high"])
                lo = float(g.at[j, "low"])
                hit_stop = lo <= stop_price
                hit_target = hi >= target_price
                if hit_stop and hit_target:
                    exit_idx, exit_price, exit_reason = j, stop_price, "stop"
                    break
                if hit_stop:
                    exit_idx, exit_price, exit_reason = j, stop_price, "stop"
                    break
                if hit_target:
                    exit_idx, exit_price, exit_reason = j, target_price, "target"
                    break
            if exit_idx is None:
                exit_idx = last_idx
                exit_price = float(g.at[exit_idx, "close"])
                exit_reason = "timeout"

            gross = (exit_price - entry_price) / entry_price
            net = gross - cost_frac
            trades.append(
                {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "signal_time": g.at[i, "timestamp"],
                    "entry_time": g.at[entry_idx, "timestamp"],
                    "exit_time": g.at[exit_idx, "timestamp"],
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "stop_price": stop_price,
                    "target_price": target_price,
                    "atr": atr,
                    "rvol": float(g.at[i, "rvol"]),
                    "breakout_line": float(g.at[i, "breakout_line"]),
                    "vwap": float(g.at[i, "vwap"]),
                    "exit_reason": exit_reason,
                    "gross_return": gross,
                    "net_return": net,
                    "holding_bars": int(exit_idx - entry_idx + 1),
                }
            )
            next_available_idx = exit_idx + 1

    trades_df = pd.DataFrame(trades) if trades else _empty_trades()
    if len(trades_df) == 0:
        metrics = {
            "trades": 0,
            "win_rate": 0.0,
            "avg_gross_return": 0.0,
            "avg_net_return": 0.0,
            "total_net_return": 0.0,
            "median_net_return": 0.0,
            "best_net_return": 0.0,
            "worst_net_return": 0.0,
            "avg_holding_bars": 0.0,
            "stop_exits": 0,
            "target_exits": 0,
            "timeout_exits": 0,
        }
        return trades_df, metrics

    wins = (trades_df["net_return"] > 0).sum()
    metrics = {
        "trades": int(len(trades_df)),
        "win_rate": float(wins / len(trades_df)),
        "avg_gross_return": float(trades_df["gross_return"].mean()),
        "avg_net_return": float(trades_df["net_return"].mean()),
        "total_net_return": float(trades_df["net_return"].sum()),
        "median_net_return": float(trades_df["net_return"].median()),
        "best_net_return": float(trades_df["net_return"].max()),
        "worst_net_return": float(trades_df["net_return"].min()),
        "avg_holding_bars": float(trades_df["holding_bars"].mean()),
        "stop_exits": int((trades_df["exit_reason"] == "stop").sum()),
        "target_exits": int((trades_df["exit_reason"] == "target").sum()),
        "timeout_exits": int((trades_df["exit_reason"] == "timeout").sum()),
    }
    return trades_df, metrics
