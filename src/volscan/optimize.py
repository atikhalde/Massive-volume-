from __future__ import annotations

import itertools
from dataclasses import replace

import pandas as pd

from .backtest import run_backtest
from .config import StrategyConfig

VALID_RANK_METRICS = {
    "expectancy_r",
    "expectancy_pct",
    "total_net_return",
    "compounded_net_return",
    "profit_factor",
    "win_rate",
    "tp1_hit_rate",
    "avg_net_return",
    "sharpe_trade",
}


def run_optimization(
    bars: pd.DataFrame,
    base_config: StrategyConfig,
    param_grid: dict[str, list],
    rank_by: str = "expectancy_r",
    min_trades: int = 1,
    daily_bars: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, StrategyConfig, pd.DataFrame, dict]:
    """Grid-search StrategyConfig parameters and rank combinations for strategy optimization.

    Returns:
        (results_df, best_config, best_trades_df, best_metrics)
    """

    if rank_by not in VALID_RANK_METRICS:
        raise ValueError(f"Unsupported rank_by '{rank_by}'. Choose from: {sorted(VALID_RANK_METRICS)}")

    cleaned_grid = {k: list(v) for k, v in param_grid.items() if v}
    if not cleaned_grid:
        trades_df, metrics = run_backtest(bars, base_config, daily_bars=daily_bars)
        row = _summary_row(base_config, metrics)
        res = pd.DataFrame([row])
        res.insert(0, "rank", 1)
        return res, base_config, trades_df, metrics

    keys = list(cleaned_grid.keys())
    combos = list(itertools.product(*(cleaned_grid[k] for k in keys)))

    rows: list[dict] = []
    configs: list[StrategyConfig] = []
    for values in combos:
        overrides = dict(zip(keys, values))
        cfg = replace(base_config, **overrides)
        _, metrics = run_backtest(bars, cfg, daily_bars=daily_bars)
        row = _summary_row(cfg, metrics)
        rows.append(row)
        configs.append(cfg)

    results = pd.DataFrame(rows)
    results["_config_idx"] = range(len(configs))
    results["_meets_min"] = results["trades"] >= min_trades
    # Treat None (infinite profit factor with zero losses) as a very large finite number for sorting.
    sort_col = results[rank_by].fillna(1e9)
    results["_sort_val"] = sort_col
    results = results.sort_values(
        by=["_meets_min", "_sort_val", "total_net_return", "trades"],
        ascending=[False, False, False, False],
        kind="stable",
    ).reset_index(drop=True)

    best_idx = int(results.at[0, "_config_idx"])
    best_config = configs[best_idx]
    best_trades, best_metrics = run_backtest(bars, best_config, daily_bars=daily_bars)

    results = results.drop(columns=["_config_idx", "_meets_min", "_sort_val"])
    results.insert(0, "rank", range(1, len(results) + 1))
    return results, best_config, best_trades, best_metrics


def _summary_row(cfg: StrategyConfig, m: dict) -> dict:
    return {
        "rvol_threshold": cfg.rvol_threshold,
        "breakout_lookback": cfg.breakout_lookback,
        "sl_buffer_pct": cfg.sl_buffer_pct * 100.0,
        "tp1_rr": cfg.tp1_rr,
        "tp1_partial_pct": cfg.tp1_partial_pct,
        "trail_ema_period": cfg.trail_ema_period,
        "trail_after_tp1_only": cfg.trail_after_tp1_only,
        "be_after_tp1": cfg.move_sl_to_breakeven_after_tp1,
        "trades": m["trades"],
        "win_rate": m["win_rate"],
        "tp1_hit_rate": m["tp1_hit_rate"],
        "directional_accuracy": m["directional_accuracy"],
        "profit_factor": m["profit_factor"],
        "expectancy_r": m["expectancy_r"],
        "expectancy_pct": m["expectancy_pct"],
        "avg_net_return": m["avg_net_return"],
        "total_net_return": m["total_net_return"],
        "compounded_net_return": m["compounded_net_return"],
        "max_drawdown": m["max_drawdown"],
        "sharpe_trade": m["sharpe_trade"],
        "stop_rate": m["stop_rate"],
        "ema9_trail_rate": m["ema9_trail_rate"],
        "eod_rate": m["eod_rate"],
        "capture_efficiency": m["capture_efficiency"],
    }
