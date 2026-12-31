from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import (
    StrategyConfig,
    build_1m_cumulative_ignition_config,
    build_1m_ignition_config,
    build_bar1_ignition_config,
    build_early_escalation_config,
)
from .indicators import (
    MULTIDAY_TIMEFRAMES,
    add_cumulative_ignition_columns,
    add_features,
    apply_daily_bars_context,
    cumulative_ignition_mask,
    prepare_bars,
    qualify_signals,
)
from .risk import compute_trade_plan

SESSION_WINDOW_ORDER = [
    "09:15-10:15 (Open)",
    "10:15-13:00 (Mid)",
    "13:00-14:30 (Afternoon)",
    "14:30-15:30 (Late)",
]

RVOL_BUCKET_ORDER = [
    "<5x",
    "5x-10x",
    "10x-25x",
    "25x-50x",
    "50x+",
]

TRADE_COLUMNS = [
    "symbol",
    "timeframe",
    "session",
    "signal_time",
    "entry_time",
    "exit_time",
    "entry_price",
    "entry_candle_low",
    "raw_stop_price",
    "stop_price",
    "sl_capped",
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
    "prior_vol_dry_ratio",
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
    "signal_track",
]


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
        return "<5x"
    if rvol < 10.0:
        return "5x-10x"
    if rvol < 25.0:
        return "10x-25x"
    if rvol < 50.0:
        return "25x-50x"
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
            "sl_capped_trades": 0,
            "avg_mfe_pct": 0.0,
            "avg_mae_pct": 0.0,
            "avg_mfe_r": 0.0,
            "avg_mae_r": 0.0,
            "capture_efficiency": 0.0,
            "stop_exits": 0,
            "tp1_exits": 0,
            "ema9_trail_exits": 0,
            "time_stop_exits": 0,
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

    # Overflow-safe drawdown via log-equity, plus compounded return when finite.
    clipped_net = np.clip(net.to_numpy(dtype=float), -0.9999, None)
    log_eq = np.cumsum(np.log1p(clipped_net))
    log_peak = np.maximum.accumulate(np.concatenate(([0.0], log_eq)))[1:]
    drawdown = 1.0 - np.exp(log_eq - log_peak)
    max_dd = float(np.max(drawdown)) if len(drawdown) else 0.0
    final_log = float(log_eq[-1]) if len(log_eq) else 0.0
    compounded: float | None = float(math.expm1(final_log)) if final_log < 12.0 else None

    std_net = float(net.std(ddof=1)) if n >= 2 else 0.0
    sharpe_trade = float(net.mean() / std_net) if std_net > 0 else 0.0

    downside = net[net < 0]
    down_std = float(np.sqrt((downside**2).mean())) if len(downside) else 0.0
    sortino_trade = float(net.mean() / down_std) if down_std > 0 else 0.0

    stop_exits = int((df["exit_reason"] == "stop").sum())
    tp1_exits = int((df["exit_reason"] == "tp1").sum())
    ema9_trail_exits = int((df["exit_reason"] == "ema9_trail").sum())
    time_stop_exits = int((df["exit_reason"] == "time_stop").sum())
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
    by_window = sorted(
        _group_breakdown(enriched, "session_window"),
        key=lambda r: SESSION_WINDOW_ORDER.index(r["bucket"]) if r["bucket"] in SESSION_WINDOW_ORDER else 99,
    )
    by_rvol = sorted(
        _group_breakdown(enriched, "rvol_bucket"),
        key=lambda r: RVOL_BUCKET_ORDER.index(r["bucket"]) if r["bucket"] in RVOL_BUCKET_ORDER else 99,
    )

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
        "sl_capped_trades": int(df["sl_capped"].sum()) if "sl_capped" in df.columns else 0,
        "avg_mfe_pct": avg_mfe,
        "avg_mae_pct": float(df["mae_pct"].mean()),
        "avg_mfe_r": float(df["mfe_r"].mean()),
        "avg_mae_r": float(df["mae_r"].mean()),
        "capture_efficiency": capture_eff,
        "stop_exits": stop_exits,
        "tp1_exits": tp1_exits,
        "ema9_trail_exits": ema9_trail_exits,
        "time_stop_exits": time_stop_exits,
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
        "by_session_window": by_window,
        "by_rvol_bucket": by_rvol,
        "by_symbol": sorted(
            _group_breakdown(enriched, "symbol"),
            key=lambda r: (r["total_net_return"], r["trades"]),
            reverse=True,
        ),
    }


def run_backtest(
    bars: pd.DataFrame,
    config: StrategyConfig | None = None,
    *,
    precomputed_groups: list[tuple[str, str, pd.DataFrame]] | None = None,
    daily_bars: pd.DataFrame | None = None,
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
    - Optional `daily_bars` (true 1d bars) overlays the completed-prior-session daily
      context (prev-day range, dryness, avg turnover, prior returns) exactly as the
      live scanner's Stage-1 daily context does, instead of deriving it from 5m
      aggregates — the two can differ by a few ticks (auction/sub-5m prints) and flip
      near-threshold filters. Without `daily_bars`, behavior is unchanged.
    """

    config = config or StrategyConfig()
    if not (0.0 <= config.tp1_partial_pct <= 1.0):
        raise ValueError("tp1_partial_pct must be between 0.0 and 1.0")
    if config.tp1_rr <= 0:
        raise ValueError("tp1_rr must be > 0")
    if config.sl_buffer_pct < 0:
        raise ValueError("sl_buffer_pct must be >= 0")

    if precomputed_groups is None:
        # Validate schema up front without duplicating multi-million-row DataFrames.
        prepare_bars(bars.head(1))
        if len(bars) == 0:
            return _empty_trades(), compute_metrics(_empty_trades(), total_signals=0, config=config)

    cost_frac = config.round_trip_cost_bps / 10000.0
    total_signals = 0
    trades: list[dict] = []
    daily_volume_tail: dict[str, list[dict]] = {}

    # Optional true-daily (1d) bars for live-parity daily context (prev-day range,
    # dryness, avg turnover, ...). Sliced per symbol once; add_features overlays
    # them per session with intraday-aggregated fallback where daily data is absent.
    daily_by_symbol: dict[str, pd.DataFrame] = {}
    if daily_bars is not None and len(daily_bars) > 0:
        _daily_prep = prepare_bars(daily_bars)
        if len(_daily_prep) > 0:
            for _sym, _grp in _daily_prep.groupby(_daily_prep["symbol"].astype(str).str.upper(), sort=False):
                daily_by_symbol[str(_sym)] = _grp

    if precomputed_groups is not None:
        unique_syms = len(precomputed_groups)
        group_iter = ((sym, tf, grp, True) for sym, tf, grp in precomputed_groups)
    else:
        tf_series = bars["timeframe"].astype(str) if "timeframe" in bars.columns else pd.Series("5m", index=bars.index)
        sym_series = bars["symbol"].astype(str).str.upper().str.strip()
        unique_syms = int(sym_series.nunique())
        group_iter = (
            (sym, tf, raw_group, False)
            for (sym, tf), raw_group in bars.groupby([sym_series, tf_series], sort=False)
        )

    for symbol, timeframe, raw_group, is_precomputed in group_iter:
        if len(raw_group) < 2:
            continue
        _daily_slice = daily_by_symbol.get(str(symbol).upper())
        if is_precomputed:
            g = (
                apply_daily_bars_context(raw_group, _daily_slice, config)
                if _daily_slice is not None
                else raw_group
            )
        else:
            g = add_features(raw_group, config, daily_bars=_daily_slice)
        n = len(g)
        if n < 2:
            continue
        if unique_syms <= 5 or str(symbol) == "SIGACHI":
            dv = (
                g.groupby("session", sort=True)
                .agg(
                    daily_volume=("volume", "sum"),
                    bars=("volume", "size"),
                    day_close=("close", "last"),
                    day_high=("high", "max"),
                    recent_daily_vol=("recent_daily_vol", "first"),
                    baseline_daily_vol=("baseline_daily_vol", "first"),
                    prior_vol_dry_ratio=("prior_vol_dry_ratio", "first"),
                )
                .tail(25)
                .reset_index()
            )
            daily_volume_tail[str(symbol)] = [
                {
                    "date": str(r["session"]),
                    "bars": int(r["bars"]),
                    "daily_volume": float(r["daily_volume"]),
                    "day_high": float(r["day_high"]),
                    "day_close": float(r["day_close"]),
                    "prior_5d_avg": None if pd.isna(r["recent_daily_vol"]) else float(r["recent_daily_vol"]),
                    "prior_20d_avg": None if pd.isna(r["baseline_daily_vol"]) else float(r["baseline_daily_vol"]),
                    "dry_ratio": None if pd.isna(r["prior_vol_dry_ratio"]) else float(r["prior_vol_dry_ratio"]),
                }
                for _, r in dv.iterrows()
            ]

        early_cfg = (
            build_early_escalation_config(config)
            if getattr(config, "enable_early_escalation_track", False)
            else None
        )
        bar1_cfg = (
            build_bar1_ignition_config(config)
            if getattr(config, "enable_bar1_ignition", False)
            else None
        )
        # ADDITIONAL 1m ignition tracks (opt-in, 1m groups only — original 5m
        # groups are completely unaffected even when the flags are enabled).
        _is_1m_group = str(timeframe).lower() == "1m"
        ign_agg_cfg = (
            build_1m_ignition_config(config, entry_mode="close")
            if _is_1m_group and getattr(config, "enable_1m_ignition_aggressive", False)
            else None
        )
        ign_conf_cfg = (
            build_1m_ignition_config(config, entry_mode="confirm_high")
            if _is_1m_group and getattr(config, "enable_1m_ignition_confirmed", False)
            else None
        )
        ign_cum_cfg = (
            build_1m_cumulative_ignition_config(config)
            if _is_1m_group and getattr(config, "enable_1m_ignition_cum", False)
            else None
        )
        if ign_cum_cfg is not None and "cum_gain_pct" not in g.columns:
            g = add_cumulative_ignition_columns(g.copy(), config)
        core_sig = qualify_signals(g, config).to_numpy(dtype=bool)
        if early_cfg is not None:
            early_sig = qualify_signals(g, early_cfg).to_numpy(dtype=bool)
        else:
            early_sig = np.zeros(n, dtype=bool)
        if bar1_cfg is not None:
            bar1_sig = qualify_signals(g, bar1_cfg).to_numpy(dtype=bool)
        else:
            bar1_sig = np.zeros(n, dtype=bool)
        if ign_agg_cfg is not None:
            ign_agg_sig = qualify_signals(g, ign_agg_cfg).to_numpy(dtype=bool)
        else:
            ign_agg_sig = np.zeros(n, dtype=bool)
        if ign_conf_cfg is not None:
            ign_conf_sig = qualify_signals(g, ign_conf_cfg).to_numpy(dtype=bool)
        else:
            ign_conf_sig = np.zeros(n, dtype=bool)
        if ign_cum_cfg is not None:
            ign_cum_sig = (
                qualify_signals(g, ign_cum_cfg) & cumulative_ignition_mask(g, ign_cum_cfg)
            ).to_numpy(dtype=bool)
        else:
            ign_cum_sig = np.zeros(n, dtype=bool)
        is_sig = core_sig | early_sig | bar1_sig | ign_agg_sig | ign_cum_sig | ign_conf_sig
        sig_count = int(is_sig.sum())
        total_signals += sig_count
        if sig_count == 0:
            continue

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

        opens = g["open"].to_numpy(dtype=float)
        highs = g["high"].to_numpy(dtype=float)
        lows = g["low"].to_numpy(dtype=float)
        closes = g["close"].to_numpy(dtype=float)
        emas = g["trail_ema"].to_numpy(dtype=float)
        ema9s = g["ema9"].to_numpy(dtype=float)
        atrs = g["atr"].to_numpy(dtype=float)
        rvols = g["rvol"].to_numpy(dtype=float)
        dry_ratios = g["prior_vol_dry_ratio"].to_numpy(dtype=float)
        blines = g["breakout_line"].to_numpy(dtype=float)
        vwaps = g["vwap"].to_numpy(dtype=float)
        swing_lows_3 = g["swing_low_3"].to_numpy(dtype=float) if "swing_low_3" in g.columns else lows
        timestamps = g["timestamp"].to_numpy()
        sessions = g["session"].to_numpy()

        entry_mode = str(getattr(config, "entry_mode", "close")).lower().strip()
        sl_mode = str(getattr(config, "sl_mode", "candle_low")).lower().strip()
        trail_trigger_r = getattr(config, "trail_trigger_r", None)
        be_trigger_r = getattr(config, "be_trigger_r", None)

        next_available_idx = 0
        for i in np.flatnonzero(is_sig):
            i = int(i)
            if i < next_available_idx:
                continue

            sess = sessions[i]
            horizon_end_idx = (n - 1) if is_multiday else session_end_map[sess]
            # Need at least one subsequent bar after entry bar.
            if i >= horizon_end_idx:
                continue

            sig_high = float(highs[i])
            sig_low = float(lows[i])
            sig_close = float(closes[i])

            is_early_bar = bool(early_sig[i])
            is_core_bar = bool(core_sig[i])
            is_bar1_bar = (not is_early_bar) and (not is_core_bar) and bool(bar1_sig[i])
            is_ign_agg_bar = (
                (not is_early_bar)
                and (not is_core_bar)
                and (not is_bar1_bar)
                and bool(ign_agg_sig[i])
            )
            is_ign_cum_bar = (
                (not is_early_bar)
                and (not is_core_bar)
                and (not is_bar1_bar)
                and (not is_ign_agg_bar)
                and bool(ign_cum_sig[i])
            )
            is_ign_conf_bar = (
                (not is_early_bar)
                and (not is_core_bar)
                and (not is_bar1_bar)
                and (not is_ign_agg_bar)
                and (not is_ign_cum_bar)
                and bool(ign_conf_sig[i])
            )
            if is_early_bar:
                bar_entry_mode = "close"
                bar_max_risk = early_cfg.max_risk_pct if early_cfg is not None else config.max_risk_pct
                bar_track = "early_2bar_close"
            elif is_core_bar:
                bar_entry_mode = entry_mode
                bar_max_risk = config.max_risk_pct
                bar_track = f"core_{entry_mode}"
            elif is_bar1_bar:
                bar_entry_mode = "close"
                bar_max_risk = bar1_cfg.max_risk_pct if bar1_cfg is not None else config.max_risk_pct
                bar_track = "bar1_ignition"
            elif is_ign_agg_bar:
                bar_entry_mode = "close"
                bar_max_risk = ign_agg_cfg.max_risk_pct if ign_agg_cfg is not None else config.max_risk_pct
                bar_track = "ignition_1m_close"
            elif is_ign_cum_bar:
                bar_entry_mode = "close"
                bar_max_risk = ign_cum_cfg.max_risk_pct if ign_cum_cfg is not None else config.max_risk_pct
                bar_track = "ignition_1m_cum_close"
            else:
                bar_entry_mode = "confirm_high"
                bar_max_risk = ign_conf_cfg.max_risk_pct if ign_conf_cfg is not None else config.max_risk_pct
                bar_track = "ignition_1m_confirm_high"

            # Determine actual entry bar & fill price based on bar_entry_mode (strictly no lookahead).
            entry_idx = i
            if bar_entry_mode == "confirm_high":
                # Enter only if next bar breaks above signal candle high (confirms continuation).
                if i + 1 >= horizon_end_idx:
                    continue
                nxt_hi = float(highs[i + 1])
                nxt_op = float(opens[i + 1])
                if nxt_hi <= sig_high or nxt_op > sig_high * 1.02:
                    continue
                entry_idx = i + 1
                entry_price = max(nxt_op, sig_high)
            elif bar_entry_mode == "pullback_mid":
                # Enter on a retest of signal candle midpoint within next 2 bars without breaking low.
                mid_px = 0.5 * (sig_high + sig_low)
                filled_idx = None
                for k in range(i + 1, min(i + 3, horizon_end_idx)):
                    if float(lows[k]) <= sig_low:
                        break  # Structure broken before clean pullback
                    if float(lows[k]) <= mid_px <= float(highs[k]):
                        filled_idx = k
                        break
                if filled_idx is None:
                    continue
                entry_idx = filled_idx
                entry_price = min(float(opens[filled_idx]), mid_px) if float(opens[filled_idx]) <= mid_px else mid_px
            else:
                entry_price = sig_close

            if entry_idx >= horizon_end_idx:
                continue

            # Compute unified entry/SL/TP1/BE plan (including Hybrid SL cap) via shared risk module.
            entry_low = sig_low
            # Cumulative track: stop anchors at the WINDOW (coil-base) low — scanner parity.
            plan_sig_low = sig_low
            if is_ign_cum_bar and "cum_window_low" in g.columns:
                _wl = float(g["cum_window_low"].to_numpy(dtype=float)[i])
                if np.isfinite(_wl) and _wl > 0:
                    plan_sig_low = _wl
            plan = compute_trade_plan(
                entry_price=entry_price,
                sig_high=sig_high,
                sig_low=plan_sig_low,
                sl_mode=sl_mode,
                sl_buffer_pct=config.sl_buffer_pct,
                max_sl_pct=getattr(config, "max_sl_pct", None),
                tp1_rr=config.tp1_rr,
                be_trigger_r=be_trigger_r,
                max_entry_slippage_pct=getattr(config, "max_entry_slippage_pct", 0.0035),
                swing_low_3=float(swing_lows_3[i]),
                vwap=float(vwaps[i]),
                ema9=float(ema9s[i]),
            )
            if plan is None:
                continue
            # Check raw structural extension against bar_max_risk so anti-chase guard stays strict
            # even when Hybrid max_sl_pct caps the execution SL.
            if (
                getattr(config, "enforce_entry_risk_cap", False)
                and bar_max_risk is not None
                and plan.raw_risk_pct > bar_max_risk
            ):
                continue

            raw_stop_price = plan.raw_stop_price
            stop_price = plan.stop_price
            sl_capped = plan.sl_capped
            risk = plan.risk
            tp1_price = plan.tp1_price
            be_price = plan.be_price
            be_stop_level = entry_price * (1.0 + cost_frac)
            trail_arm_price = (entry_price + float(trail_trigger_r) * risk) if trail_trigger_r is not None else None
            mom_timeout = getattr(config, "momentum_timeout_bars", None)
            mom_min_r = float(getattr(config, "momentum_min_r", 1.0))
            max_hold = getattr(config, "max_hold_bars", None)
            mom_target_price = entry_price + mom_min_r * risk
            active_stop = stop_price
            tp1_hit = False
            be_armed = False
            trail_armed = (trail_trigger_r == 0.0) if trail_trigger_r is not None else (not config.trail_after_tp1_only)
            tp1_time = pd.NaT
            tp1_bars = None
            realized_frac = 0.0

            exit_idx = None
            runner_exit_price = None
            exit_reason = None

            max_high = entry_price
            min_low = entry_price

            for j in range(entry_idx + 1, horizon_end_idx + 1):
                op = float(opens[j])
                hi = float(highs[j])
                lo = float(lows[j])
                cl = float(closes[j])
                ema_val = float(emas[j])

                max_high = max(max_high, hi)
                min_low = min(min_low, lo)

                # 1) Hard stop-loss check first (conservative if SL and TP1 both touched in bar j).
                #    Model realistic gap-down fills: if bar j opens below active_stop, fill at open.
                if lo <= active_stop:
                    exit_idx = j
                    runner_exit_price = min(op, active_stop) if op > 0 else active_stop
                    if be_armed or (tp1_hit and config.move_sl_to_breakeven_after_tp1):
                        exit_reason = "be_stop"
                    elif tp1_hit:
                        exit_reason = "stop_after_tp1"
                    else:
                        exit_reason = "stop"
                    break

                # 2) TP1 (R:R target) check.
                if not tp1_hit and hi >= tp1_price:
                    tp1_hit = True
                    tp1_time = pd.Timestamp(timestamps[j])
                    tp1_bars = int(j - entry_idx)
                    if config.tp1_partial_pct >= 1.0:
                        exit_idx = j
                        runner_exit_price = tp1_price
                        exit_reason = "tp1"
                        break
                    if config.tp1_partial_pct > 0.0:
                        realized_frac = config.tp1_partial_pct
                    if config.move_sl_to_breakeven_after_tp1:
                        active_stop = max(active_stop, entry_price)
                        be_armed = True

                # Arm breakeven SL for subsequent bars once be_trigger_r is reached.
                if be_price is not None and not be_armed and hi >= be_price:
                    active_stop = max(active_stop, be_stop_level)
                    be_armed = True

                # Arm EMA trailing once trail_trigger_r (or TP1) is reached.
                if not trail_armed:
                    if trail_arm_price is not None:
                        if hi >= trail_arm_price:
                            trail_armed = True
                    elif tp1_hit:
                        trail_armed = True

                # 3) EMA trailing target exit: any candle close below trailing EMA.
                if trail_armed and not math.isnan(ema_val) and cl < ema_val:
                    exit_idx = j
                    runner_exit_price = cl
                    exit_reason = "ema9_trail"
                    break

                # 3b) Fast-move momentum timeout: exit stalled trades that fail to expand within N bars.
                bars_held = int(j - entry_idx)
                if mom_timeout is not None and bars_held >= mom_timeout and max_high < mom_target_price:
                    exit_idx = j
                    runner_exit_price = cl
                    exit_reason = "time_stop"
                    break

                # 3c) Optional hard max holding bars cap.
                if max_hold is not None and bars_held >= max_hold:
                    exit_idx = j
                    runner_exit_price = cl
                    exit_reason = "time_stop"
                    break

            # 4) EOD exit (intraday) or end-of-data exit (multi-day) if neither SL nor trail hit.
            if exit_idx is None:
                exit_idx = horizon_end_idx
                runner_exit_price = float(closes[exit_idx])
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
                later_high = float(np.max(highs[exit_idx + 1 : lookahead_end + 1]))
                stopped_then_tp1 = later_high >= tp1_price

            gross_ret = (exit_price - entry_price) / entry_price
            net_ret = gross_ret - cost_frac
            gross_r = (exit_price - entry_price) / risk
            net_r = (net_ret * entry_price) / risk

            mfe_pct = (max_high - entry_price) / entry_price
            mae_pct = (min_low - entry_price) / entry_price
            mfe_r = (max_high - entry_price) / risk
            mae_r = (min_low - entry_price) / risk

            sig_ts = pd.Timestamp(timestamps[i])
            entry_ts = pd.Timestamp(timestamps[entry_idx])
            exit_ts = pd.Timestamp(timestamps[exit_idx])
            trades.append(
                {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "session": str(sess),
                    "signal_time": sig_ts,
                    "entry_time": entry_ts,
                    "exit_time": exit_ts,
                    "entry_price": entry_price,
                    "entry_candle_low": entry_low,
                    "raw_stop_price": raw_stop_price,
                    "stop_price": stop_price,
                    "sl_capped": bool(sl_capped),
                    "risk": risk,
                    "risk_pct": risk / entry_price,
                    "tp1_price": tp1_price,
                    "tp1_hit": bool(tp1_hit),
                    "tp1_time": tp1_time,
                    "tp1_bars": tp1_bars,
                    "tp1_partial_pct": float(config.tp1_partial_pct),
                    "runner_exit_price": float(runner_exit_price),
                    "exit_price": float(exit_price),
                    "entry_ema9": float(emas[i]) if not math.isnan(emas[i]) else np.nan,
                    "exit_ema9": float(emas[exit_idx]) if not math.isnan(emas[exit_idx]) else np.nan,
                    "atr": float(atrs[i]) if not math.isnan(atrs[i]) else np.nan,
                    "rvol": float(rvols[i]),
                    "prior_vol_dry_ratio": float(dry_ratios[i]) if not math.isnan(dry_ratios[i]) else np.nan,
                    "breakout_line": float(blines[i]),
                    "vwap": float(vwaps[i]),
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
                    "holding_bars": int(exit_idx - entry_idx),
                    "signal_track": bar_track,
                }
            )
            next_available_idx = exit_idx + 1

    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS) if trades else _empty_trades()
    max_per_day = getattr(config, "max_trades_per_day", None)
    if max_per_day is not None and max_per_day > 0 and len(trades_df) > 0:
        # Chronological real-time daily cap (no lookahead): take first N trades by entry_time,
        # breaking exact same-bar ties by higher RVOL explosion.
        trades_df = (
            trades_df.sort_values(["entry_time", "rvol"], ascending=[True, False])
            .groupby("session", sort=False)
            .head(int(max_per_day))
            .reset_index(drop=True)
        )
    metrics = compute_metrics(trades_df, total_signals=total_signals, config=config)
    if daily_volume_tail:
        metrics["daily_volume_tail"] = daily_volume_tail
    return trades_df, metrics
