from __future__ import annotations

import json
import logging
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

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
    add_cumulative_ignition_columns,
    add_features,
    cumulative_ignition_mask,
    prepare_bars,
    qualify_signals,
)
from .models import PullbackAlert, Signal
from .risk import compute_trade_plan, round_to_tick

log = logging.getLogger(__name__)

_DAILY_CONTEXT_COLS = (
    "prev_day_close",
    "recent_daily_vol",
    "baseline_daily_vol",
    "prior_vol_dry_ratio",
    "prior_vol_dry_ratio_3d",
    "avg_daily_turnover_cr",
    "prior_5d_return_pct",
    "prior_10d_return_pct",
    "daily_ema10_above_20",
    "pos_in_20d_range",
    "prev_day_range_pct",
)


def _opt_float(val: Any) -> float | None:
    if val is None or (isinstance(val, (float, np.floating)) and (np.isnan(val) or np.isinf(val))):
        return None
    return float(val)


def _apply_daily_context(features: pd.DataFrame, daily_context: dict[str, Any]) -> pd.DataFrame:
    """Inject precomputed multi-day completed-session stats into the latest session rows.

    Guarantees 100% parity with the full 60-day backtest when scanning a lightweight
    5-day live intraday buffer.
    """

    if len(features) == 0 or not daily_context:
        return features
    out = features.copy()
    latest_sess = out["session"].iloc[-1]
    mask = out["session"] == latest_sess

    for col in _DAILY_CONTEXT_COLS:
        if col in daily_context and daily_context[col] is not None:
            out.loc[mask, col] = daily_context[col]

    if "history_days" in daily_context and daily_context["history_days"] is not None:
        out["_daily_hist_days"] = 0
        out.loc[mask, "_daily_hist_days"] = int(daily_context["history_days"])

    if "baseline_daily_vol" in out.columns:
        base_v = pd.to_numeric(out["baseline_daily_vol"], errors="coerce").replace(0, np.nan)
        out["bar_vol_pct_of_daily"] = out["volume"] / base_v
    if "recent_daily_vol" in out.columns:
        rec_v = pd.to_numeric(out["recent_daily_vol"], errors="coerce").replace(0, np.nan)
        out["bar_vol_pct_of_recent_daily"] = out["volume"] / rec_v
    if "prev_day_close" in out.columns:
        prev_c = pd.to_numeric(out["prev_day_close"], errors="coerce").replace(0, np.nan)
        out["day_gain_from_prev_close_pct"] = (out["close"] - prev_c) / prev_c
    return out


def _project_running_bar_volume(features: pd.DataFrame, running_elapsed_s: float | None) -> pd.DataFrame:
    """Pace-project 5m volume-rate metrics on the still-forming last bar (NEVER scales realized turnover).

    Allows catching explosive accumulation on Bar #1 as early as +45s to +95s into the 5m bar,
    instead of waiting until +185s when price has already extended +5% above the coil.
    Actual rupee `turnover` stays strictly unscaled so thin 500-share prints can never spoof signals.
    """

    if len(features) == 0 or running_elapsed_s is None:
        return features
    elapsed = float(running_elapsed_s)
    if elapsed < 40.0 or elapsed >= 300.0:
        return features

    scale = min(300.0 / elapsed, 5.0)
    if scale <= 1.0:
        return features

    out = features.copy()
    last_idx = out.index[-1]
    for col in ("rvol", "local_rvol", "vol_accel_ratio", "bar_vol_pct_of_daily", "bar_vol_pct_of_recent_daily"):
        if col in out.columns and pd.notna(out.at[last_idx, col]):
            out.at[last_idx, col] = float(out.at[last_idx, col]) * scale
    return out


def compute_live_features(
    bars: pd.DataFrame,
    config: StrategyConfig | None = None,
    *,
    daily_context: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute feature table once so scan_bars() and scan_pullback_alerts() share zero duplicate work."""

    config = config or StrategyConfig()
    prepared = prepare_bars(bars)
    if len(prepared) == 0:
        return prepared
    features = add_features(prepared, config)
    if daily_context:
        features = _apply_daily_context(features, daily_context)
    return features


def scan_bars(
    bars: pd.DataFrame,
    config: StrategyConfig | None = None,
    *,
    daily_context: dict[str, Any] | None = None,
    precomputed_features: pd.DataFrame | None = None,
    last_bar_only: bool = False,
    is_forming: bool = False,
    running_elapsed_s: float | None = None,
    bar1_ignition: bool = False,
    ignition_1m_aggressive: bool | None = None,
    ignition_1m_confirmed: bool | None = None,
    ignition_1m_cum: bool | None = None,
    tick_size: float | None = None,
    security_id: str | None = None,
) -> list[Signal]:
    """Return signals for qualifying candles (exact backtest parity via shared risk module)."""

    config = config or StrategyConfig()
    if precomputed_features is not None:
        features = precomputed_features
        if len(features) == 0:
            return []
    else:
        features = compute_live_features(bars, config, daily_context=daily_context)
        if len(features) == 0:
            return []

    # Track B (Core) & Track A (Early 2-Bar) ALWAYS evaluate actual realized unscaled volume
    # so running-candle alerts maintain 100% zero-fakeout parity with the verified Dual-Track backtest.
    core_valid = qualify_signals(features, config)
    if getattr(config, "enable_early_escalation_track", False):
        early_cfg = build_early_escalation_config(config)
        early_valid = qualify_signals(features, early_cfg)
    else:
        early_cfg = None
        early_valid = pd.Series(False, index=features.index, dtype=bool)

    use_bar1 = bool(bar1_ignition or getattr(config, "enable_bar1_ignition", False))
    bar1_features = features
    if use_bar1:
        if is_forming and running_elapsed_s is not None:
            bar1_features = _project_running_bar_volume(features, running_elapsed_s)
        bar1_cfg = build_bar1_ignition_config(config)
        bar1_valid = qualify_signals(bar1_features, bar1_cfg)
    else:
        bar1_cfg = None
        bar1_valid = pd.Series(False, index=features.index, dtype=bool)

    # ADDITIONAL 1m ignition alerts (opt-in, evaluated on CLOSED 1m bars only — no
    # pace projection). Hard-gated to timeframe == "1m" so the original 5m tracks
    # remain byte-identical even when these flags are switched on.
    _tf_last = str(features["timeframe"].iloc[-1]).lower() if "timeframe" in features.columns and len(features) else ""
    _is_1m = _tf_last == "1m"
    # Tri-state kwargs: None inherits the config flag; explicit True/False wins
    # (lets callers evaluate ONE ignition mode in isolation).
    use_ign_agg = _is_1m and bool(
        getattr(config, "enable_1m_ignition_aggressive", False)
        if ignition_1m_aggressive is None
        else ignition_1m_aggressive
    )
    use_ign_conf = _is_1m and bool(
        getattr(config, "enable_1m_ignition_confirmed", False)
        if ignition_1m_confirmed is None
        else ignition_1m_confirmed
    )
    if use_ign_agg:
        ign_agg_cfg = build_1m_ignition_config(config, entry_mode="close")
        ign_agg_valid = qualify_signals(features, ign_agg_cfg)
    else:
        ign_agg_cfg = None
        ign_agg_valid = pd.Series(False, index=features.index, dtype=bool)
    if use_ign_conf:
        ign_conf_cfg = build_1m_ignition_config(config, entry_mode="confirm_high")
        ign_conf_valid = qualify_signals(features, ign_conf_cfg)
    else:
        ign_conf_cfg = None
        ign_conf_valid = pd.Series(False, index=features.index, dtype=bool)
    use_ign_cum = _is_1m and bool(
        getattr(config, "enable_1m_ignition_cum", False)
        if ignition_1m_cum is None
        else ignition_1m_cum
    )
    if use_ign_cum:
        ign_cum_cfg = build_1m_cumulative_ignition_config(config)
        if "cum_gain_pct" not in features.columns:
            features = add_cumulative_ignition_columns(features.copy(), config)
        ign_cum_valid = qualify_signals(features, ign_cum_cfg) & cumulative_ignition_mask(
            features, ign_cum_cfg
        )
    else:
        ign_cum_cfg = None
        ign_cum_valid = pd.Series(False, index=features.index, dtype=bool)

    valid = core_valid | early_valid | bar1_valid | ign_agg_valid | ign_conf_valid | ign_cum_valid
    if last_bar_only and len(features) > 0:
        last_idx = features.index[-1]
        if not bool(valid.loc[last_idx]):
            return []
        idxs = [last_idx]
    else:
        idxs = list(features.index[valid])

    signals: list[Signal] = []
    sl_buf = float(config.sl_buffer_pct)
    tp1_rr = float(config.tp1_rr)
    be_r = config.be_trigger_r

    for idx in idxs:
        is_early = bool(early_valid.loc[idx])
        is_core = bool(core_valid.loc[idx])
        is_bar1 = (not is_early) and (not is_core) and bool(bar1_valid.loc[idx])

        # Candidate alerts for this bar. The ORIGINAL winner keeps its historical
        # priority (Early > Core > Bar-1) as the only original-track signal, so
        # 5m behaviour is byte-identical. The 1m ignition tracks emit
        # INDEPENDENTLY alongside the winner (never suppressed), so no alert is
        # ever missed merely because another track fired on the same bar.
        candidates: list[tuple[str, StrategyConfig, Any, bool]] = []
        if is_early:
            candidates.append(
                ("early_2bar_close", early_cfg if early_cfg is not None else config, features.loc[idx], True)
            )
        elif is_core:
            candidates.append((f"core_{config.entry_mode}", config, features.loc[idx], False))
        elif is_bar1:
            candidates.append(
                ("bar1_ignition", bar1_cfg if bar1_cfg is not None else config, bar1_features.loc[idx], True)
            )
        if bool(ign_agg_valid.loc[idx]):
            candidates.append(
                ("ignition_1m_close", ign_agg_cfg if ign_agg_cfg is not None else config, features.loc[idx], True)
            )
        if bool(ign_conf_valid.loc[idx]):
            candidates.append(
                ("ignition_1m_confirm_high", ign_conf_cfg if ign_conf_cfg is not None else config, features.loc[idx], True)
            )
        if bool(ign_cum_valid.loc[idx]):
            candidates.append(
                ("ignition_1m_cum_close", ign_cum_cfg if ign_cum_cfg is not None else config, features.loc[idx], True)
            )

        for track, active_cfg, row, use_min_dry in candidates:
            sig_open = float(row["open"])
            sig_high = float(row["high"])
            sig_low = float(row["low"])
            sig_close = float(row["close"])

            # Entry price parity with backtest.py:
            # - Track 0 (bar1_ignition) & Track A (early_2bar_close): immediate entry at live/close price
            # - Track B (core_confirm_high): buy-stop entry when next 5m bar breaks signal candle HIGH
            # - 1M Aggressive (ignition_1m_close): immediate entry at the ignition 1m CLOSE
            # - 1M Confirmed (ignition_1m_confirm_high): buy-stop entry when a subsequent 1m bar breaks the ignition HIGH
            if track == "ignition_1m_confirm_high":
                entry_px = sig_high
            elif track in ("ignition_1m_close", "ignition_1m_cum_close", "early_2bar_close", "bar1_ignition") or config.entry_mode != "confirm_high":
                entry_px = sig_close
            else:
                entry_px = sig_high
            vwap_val = float(row["vwap"])
            # Cumulative track: structure is the whole coil+grind window, so the
            # stop anchors at the WINDOW low (not the detection bar's own low).
            plan_low = sig_low
            if track == "ignition_1m_cum_close":
                _win_low = _opt_float(row.get("cum_window_low"))
                if _win_low is not None and _win_low > 0:
                    plan_low = _win_low
            plan = compute_trade_plan(
                entry_price=entry_px,
                sig_high=sig_high,
                sig_low=plan_low,
                sl_mode=getattr(config, "sl_mode", "candle_low"),
                sl_buffer_pct=sl_buf,
                max_sl_pct=getattr(config, "max_sl_pct", None),
                tp1_rr=tp1_rr,
                be_trigger_r=be_r,
                max_entry_slippage_pct=getattr(config, "max_entry_slippage_pct", 0.0035),
                swing_low_3=_opt_float(row.get("swing_low_3")),
                vwap=vwap_val,
                ema9=_opt_float(row.get("ema9")),
                tick_size=tick_size,
            )
            if plan is None:
                continue

            # Exact parity with backtest.py enforce_entry_risk_cap (checked against raw structural extension)
            if getattr(config, "enforce_entry_risk_cap", True) and active_cfg.max_risk_pct > 0:
                if plan.raw_risk_pct > active_cfg.max_risk_pct:
                    continue

            vwap_ext = ((sig_close - vwap_val) / vwap_val) if vwap_val > 0 else None

            dry_5 = _opt_float(row.get("prior_vol_dry_ratio"))
            dry_3 = _opt_float(row.get("prior_vol_dry_ratio_3d"))
            if use_min_dry and dry_5 is not None and dry_3 is not None:
                eff_dry = min(dry_5, dry_3)
            else:
                eff_dry = dry_5

            signals.append(
                Signal(
                    symbol=str(row["symbol"]),
                    timeframe=str(row["timeframe"]),
                    timestamp=row["timestamp"].to_pydatetime() if hasattr(row["timestamp"], "to_pydatetime") else row["timestamp"],
                    close=sig_close,
                    volume=float(row["volume"]),
                    relative_volume=float(row["rvol"]),
                    breakout_line=float(row["breakout_line"]),
                    vwap=vwap_val,
                    atr=_opt_float(row.get("atr")),
                    track=track,
                    open=sig_open,
                    high=sig_high,
                    low=sig_low,
                    entry_price=plan.entry_price,
                    limit_entry_price=plan.limit_entry_price,
                    stop_price=plan.stop_price,
                    raw_stop_price=plan.raw_stop_price,
                    sl_capped=plan.sl_capped,
                    tp1_price=plan.tp1_price,
                    be_price=plan.be_price,
                    risk_pct=plan.risk_pct,
                    turnover_cr=_opt_float(row.get("turnover")) / 1e7 if _opt_float(row.get("turnover")) is not None else None,
                    body_pct=_opt_float(row.get("body_pct")),
                    body_to_range=_opt_float(row.get("body_to_range")),
                    atr_mult=_opt_float(row.get("atr_mult")),
                    vwap_ext_pct=vwap_ext,
                    day_gain_pct=_opt_float(row.get("day_gain_from_prev_close_pct")),
                    dry_ratio=eff_dry,
                    bar_vol_pct_of_5d_daily=_opt_float(row.get("bar_vol_pct_of_recent_daily")),
                    prev_day_range_pct=_opt_float(row.get("prev_day_range_pct")),
                    prior_10d_return_pct=_opt_float(row.get("prior_10d_return_pct")),
                    ema9=_opt_float(row.get("ema9")),
                    is_forming=bool(is_forming),
                    tick_size=tick_size,
                    security_id=security_id,
                )
            )
    return signals


def format_alert(
    signal: Signal,
    *,
    daily_rank: int | None = None,
    max_trades_per_day: int | None = None,
    latency_s: float | None = None,
    running_elapsed_s: float | None = None,
    sent_at: datetime | None = None,
) -> str:
    from zoneinfo import ZoneInfo

    ts = signal.timestamp.strftime("%Y-%m-%d %H:%M")
    sent_dt = sent_at or datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
    sent_str = sent_dt.strftime("%Y-%m-%d %H:%M:%S IST")
    is_early = signal.track == "early_2bar_close"
    is_bar1 = signal.track == "bar1_ignition"
    is_ign_agg = signal.track == "ignition_1m_close"
    is_ign_conf = signal.track == "ignition_1m_confirm_high"
    is_ign_cum = signal.track == "ignition_1m_cum_close"
    is_ign_1m = is_ign_agg or is_ign_conf or is_ign_cum
    # Running-candle wording is 5m-specific; 1m ignition alerts fire on CLOSED 1m bars.
    is_running = running_elapsed_s is not None and signal.timeframe != "1m"
    if is_running:
        if is_bar1:
            tag = "⚡ BAR-1 ACCUMULATION (1st RUNNING CANDLE)"
            header = f"⚡ BAR-1 IGNITION BREAKOUT [{tag}]"
        else:
            tag = "⚡ EARLY 2-BAR LIVE (ENTER NOW)" if is_early else "🚀 CORE SURGE LIVE (RUNNING CANDLE)"
            header = f"🔥 RUNNING CANDLE BREAKOUT [{tag}]"
        el = max(0, int(round(running_elapsed_s)))
        rem = max(0, 300 - el)
        candle_line = f"Candle: {ts} IST (RUNNING {el // 60}m{el % 60:02d}s / 5m00s | closes in {rem // 60}m{rem % 60:02d}s)"
    else:
        if is_ign_cum:
            tag = "⚡ 1M CUMULATIVE GRIND IGNITION (ENTER NOW)"
            header = f"⚡ 1M CUMULATIVE IGNITION BREAKOUT [{tag}]"
        elif is_ign_agg:
            tag = "⚡ 1M IGNITION CANDLE CLOSE (AGGRESSIVE — ENTER NOW)"
            header = f"⚡ 1M IGNITION BREAKOUT [{tag}]"
        elif is_ign_conf:
            tag = "🎯 1M IGNITION CONFIRMED (NEXT-1M HIGH BREAK)"
            header = f"🎯 1M IGNITION CONFIRMED BREAKOUT [{tag}]"
        elif is_bar1:
            tag = "⚡ BAR-1 ACCUMULATION CLOSE"
            header = f"⚡ BAR-1 IGNITION BREAKOUT [{tag}]"
        else:
            tag = "⚡ EARLY 2-BAR CLOSE (ENTER NOW)" if is_early else "🚀 CORE SURGE (BUY-STOP > HIGH)"
            header = f"📈 NSE MASSIVE VOLUME BREAKOUT [{tag}]"
        candle_line = f"Candle: {ts} IST"

    rank_str = (
        f" | Trade #{daily_rank}/{max_trades_per_day}"
        if (daily_rank is not None and max_trades_per_day)
        else (f" | Trade #{daily_rank}" if daily_rank is not None else "")
    )

    lines = [
        header,
        f"Symbol: {signal.symbol} ({signal.timeframe}){rank_str}",
        candle_line,
        f"Alert Sent: {sent_str}",
    ]

    if signal.entry_price is not None and signal.stop_price is not None and signal.tp1_price is not None:
        if is_running:
            entry_lbl = "Live Entry" if (is_early or is_bar1) else "Live Price / Buy-Stop (>High)"
        elif is_ign_cum:
            entry_lbl = "Entry (1m Cumulative Ignition Close)"
        elif is_ign_agg:
            entry_lbl = "Entry (1m Ignition Close)"
        elif is_ign_conf:
            entry_lbl = "Confirm Entry (Break of 1m High)"
        else:
            entry_lbl = "Entry (Close)" if (is_early or is_bar1) else "Buy-Stop Trigger (>High)"
        lim_s = (
            f" | Limit Cap: ₹{signal.limit_entry_price:.2f}"
            if signal.limit_entry_price is not None and signal.limit_entry_price > signal.entry_price
            else ""
        )
        if signal.sl_capped and signal.raw_stop_price is not None:
            rsk_s = f" ({signal.risk_pct * 100:.2f}% cap | Low ₹{signal.raw_stop_price:.2f})" if signal.risk_pct is not None else f" (cap | Low ₹{signal.raw_stop_price:.2f})"
        else:
            rsk_s = f" ({signal.risk_pct * 100:.2f}%)" if signal.risk_pct is not None else ""
        lines.append(f"{entry_lbl}: ₹{signal.entry_price:.2f}{lim_s}")
        lines.append(f"Stop Loss: ₹{signal.stop_price:.2f}{rsk_s}")
        be_s = f" | BE @ +1R: ₹{signal.be_price:.2f}" if signal.be_price is not None else ""
        lines.append(f"TP1 (1:2): ₹{signal.tp1_price:.2f}{be_s}")
        if is_ign_1m:
            lines.append("Exit Plan: Move SL->BE @ +1R | After TP1 trail runner | 15:10 EOD (1m ignition — additional alert)")
        else:
            lines.append("Exit Plan: Move SL->BE @ +1R | After TP1 trail 100% on 5m Close < EMA9 | 12-bar timeout | 15:10 EOD")
    else:
        lines.append(f"Close: ₹{signal.close:.2f}")

    # Compact microstructure proof line (only running Bar-1 Ignition uses pace-projected RVOL)
    rvol_lbl = "RVOL(pace)" if (is_running and is_bar1) else "RVOL"
    metrics_parts = [f"{rvol_lbl}: {signal.relative_volume:.1f}x"]
    if signal.turnover_cr is not None:
        metrics_parts.append(f"Turn: ₹{signal.turnover_cr:.2f}Cr")
    if signal.atr_mult is not None:
        metrics_parts.append(f"ATR: {signal.atr_mult:.1f}x")
    if signal.body_to_range is not None:
        metrics_parts.append(f"B/R: {signal.body_to_range * 100:.0f}%")
    lines.append(" | ".join(metrics_parts))

    ctx_parts = [f"VWAP: ₹{signal.vwap:.2f}"]
    if signal.vwap_ext_pct is not None:
        ctx_parts[-1] += f" ({signal.vwap_ext_pct * 100:+.2f}%)"
    if signal.dry_ratio is not None:
        ctx_parts.append(f"Dry: {signal.dry_ratio:.2f}x")
    if signal.bar_vol_pct_of_5d_daily is not None:
        ctx_parts.append(f"5mVol/5dDay: {signal.bar_vol_pct_of_5d_daily * 100:.0f}%")
    if signal.prior_10d_return_pct is not None and not is_early and not is_bar1 and not is_ign_1m:
        ctx_parts.append(f"10dRet: {signal.prior_10d_return_pct * 100:+.1f}%")
    lines.append(" | ".join(ctx_parts))

    lines.append(f"Chart: https://www.tradingview.com/chart/?symbol=NSE:{signal.symbol}")
    if is_running:
        rem = max(0, 300 - max(0, int(round(running_elapsed_s))))
        lines.append(f"Early live alert: {rem}s BEFORE candle close")
    elif is_ign_1m and latency_s is not None:
        lines.append(f"Alert delay after 1m candle close: {latency_s:.1f}s")
    elif latency_s is not None:
        lines.append(f"Alert delay after candle close: {latency_s:.1f}s")
    lines.append("Alert only—not an order or a recommendation.")
    return "\n".join(lines)


def format_confirm_high_trigger(
    signal: Signal,
    live_price: float,
    *,
    sent_at: datetime | None = None,
) -> str:
    """Instant secondary ping when a Track B Core signal breaks above its signal candle high."""

    from zoneinfo import ZoneInfo

    ts = signal.timestamp.strftime("%H:%M")
    sent_dt = sent_at or datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
    sent_str = sent_dt.strftime("%Y-%m-%d %H:%M:%S IST")
    _head = (
        "✅ 1M IGNITION CONFIRM-HIGH TRIGGERED"
        if signal.track == "ignition_1m_confirm_high"
        else "✅ CORE CONFIRM-HIGH TRIGGERED"
    )
    return (
        f"{_head}: {signal.symbol}\n"
        f"Alert Sent: {sent_str}\n"
        f"Live Price: ₹{live_price:.2f} broke above {ts} Signal High ₹{signal.entry_price or signal.close:.2f}\n"
        f"SL: ₹{signal.stop_price:.2f} | TP1 (1:2): ₹{signal.tp1_price:.2f} | BE @ +1R: ₹{signal.be_price:.2f}\n"
        f"Chart: https://www.tradingview.com/chart/?symbol=NSE:{signal.symbol}"
    )


def _volscan_min_turnover_floor(config: StrategyConfig) -> float | None:
    """Return the exact lowest bar-turnover floor across Core and Track A (or None if uncapped)."""

    floors: list[float] = []
    if config.min_turnover and config.min_turnover > 0:
        floors.append(float(config.min_turnover))
    else:
        return None
    if getattr(config, "enable_early_escalation_track", False):
        early_cfg = build_early_escalation_config(config)
        if early_cfg.min_turnover and early_cfg.min_turnover > 0:
            floors.append(float(early_cfg.min_turnover))
        else:
            return None
    return min(floors) if floors else None


def _session_passes_volscan_turnover_gate(sdf: pd.DataFrame, config: StrategyConfig) -> bool:
    """Lossless fast check: can ANY bar in ``sdf`` possibly meet Core or Track A bar turnover?"""

    if len(sdf) < 2 or "turnover" not in sdf.columns:
        return False
    min_floor = _volscan_min_turnover_floor(config)
    if min_floor is None:
        return True
    max_turn = float(np.nanmax(sdf["turnover"].to_numpy(dtype=float)))
    return bool(np.isfinite(max_turn) and max_turn >= min_floor)


def has_volscan_breakout_today(
    bars: pd.DataFrame,
    config: StrategyConfig,
    *,
    daily_context: dict[str, Any] | None = None,
    precomputed_features: pd.DataFrame | None = None,
) -> bool:
    """Return True iff today's session in ``bars`` already has a Volscan breakout (incl. blocked >=5% giants)."""

    if precomputed_features is not None:
        features = precomputed_features
    else:
        if len(bars) < 2:
            return False
        # Fast raw-bar turnover check on latest date before calling add_features()
        min_floor = _volscan_min_turnover_floor(config)
        if min_floor is not None:
            ts_series = pd.to_datetime(bars["timestamp"])
            latest_day = ts_series.iloc[-1].date()
            today_mask = ts_series.dt.date == latest_day
            today_turn = (
                pd.to_numeric(bars.loc[today_mask, "close"], errors="coerce")
                * pd.to_numeric(bars.loc[today_mask, "volume"], errors="coerce")
            )
            if len(today_turn) < 2 or float(today_turn.max(skipna=True) or 0.0) < min_floor:
                return False
        features = compute_live_features(bars, config, daily_context=daily_context)

    if len(features) < 2:
        return False
    latest_session = features["session"].iloc[-1]
    sdf = features[features["session"] == latest_session].reset_index(drop=True)
    if not _session_passes_volscan_turnover_gate(sdf, config):
        return False
    uncapped_cfg = replace(config, max_candle_range_pct=None)
    core_hits = qualify_signals(sdf, uncapped_cfg)
    if bool(core_hits.any()):
        return True
    if getattr(config, "enable_early_escalation_track", False):
        early_cfg = build_early_escalation_config(uncapped_cfg)
        if bool(qualify_signals(sdf, early_cfg).any()):
            return True
    return False


def scan_pullback_alerts(
    bars: pd.DataFrame,
    config: StrategyConfig,
    *,
    daily_context: dict[str, Any] | None = None,
    precomputed_features: pd.DataFrame | None = None,
    last_bar_only: bool = True,
    is_forming: bool = False,
    tick_size: float | None = None,
    entry_end_time: str = "14:50",
    fib_min: float = 0.30,
    fib_max: float = 0.65,
    max_pb_vol_ratio: float = 0.50,
    sl_buffer_pct: float = 0.0012,
    min_risk_pct: float = 0.004,
    max_risk_pct: float = 0.030,
    max_pb_bars: int = 30,
) -> list[PullbackAlert]:
    """Detect optional informational VP12 2nd-Chance Pullback Watch / Reclaim alerts strictly on Volscan stocks.

    Strictly restricted to symbols that fired a qualifying Volscan breakout (Track A or Track B)
    earlier in the CURRENT session — including blocked climax giants (candle range > max_candle_range_pct,
    e.g. FINEORG 6.30%) that still pass every other Volscan filter (RVOL, turnover, dry_ratio, max_risk, VWAP).

    Two informational stages (neither ever alters V00 Direct signals or consumes V00's daily trade cap):
      1. ``pullback_watch``: fires when a blocked >= 5.0% giant Volscan breakout prints, flagging the
         exact Fib 38.2%–61.8% + EMA9/15/VWAP pullback watch zone instead of chasing the giant candle.
      2. ``pullback_reclaim`` (VP12): fires when a Volscan stock dips into Fib 30%–65% + EMA9/15/VWAP
         with quiet pullback volume (<= 50% of impulse bar vol) and the next bar breaks above the dip
         candle's high with a tight structural stop under the pullback low.
    """

    if precomputed_features is not None:
        features = precomputed_features
        if len(features) == 0:
            return []
    else:
        if len(bars) == 0:
            return []
        features = compute_live_features(bars, config, daily_context=daily_context)
        if len(features) == 0:
            return []

    latest_session = features["session"].iloc[-1]
    sdf = features[features["session"] == latest_session].reset_index(drop=True)
    if not _session_passes_volscan_turnover_gate(sdf, config):
        return []

    # Identify qualifying Volscan breakout on today's session — allowing blocked >= 5% giant candles
    # while keeping ALL other Volscan filters (RVOL, turnover, dry_ratio, max_risk, VWAP ext) intact.
    uncapped_cfg = replace(config, max_candle_range_pct=None)
    core_hits = qualify_signals(sdf, uncapped_cfg)
    if getattr(config, "enable_early_escalation_track", False):
        early_cfg = build_early_escalation_config(uncapped_cfg)
        early_hits = qualify_signals(sdf, early_cfg)
    else:
        early_hits = pd.Series(False, index=sdf.index, dtype=bool)

    combined = core_hits | early_hits
    sig_indices = np.where(combined.to_numpy(dtype=bool))[0]
    if len(sig_indices) == 0:
        return []

    sig_idx = int(sig_indices[0])
    sig_row = sdf.iloc[sig_idx]
    sig_track = "early_escalation" if bool(early_hits.iloc[sig_idx]) else "core"
    sig_range_pct = float(sig_row["candle_range_pct"]) if pd.notna(sig_row.get("candle_range_pct")) else 0.0
    max_rng = config.max_candle_range_pct
    is_blocked_giant = (max_rng is not None) and (sig_range_pct > float(max_rng))
    origin = "blocked_giant" if is_blocked_giant else "volscan_v00"

    symbol = str(sig_row["symbol"])
    timeframe = str(sig_row["timeframe"])
    sig_ts = pd.Timestamp(sig_row["timestamp"]).to_pydatetime()

    opens = sdf["open"].to_numpy(dtype=float)
    highs = sdf["high"].to_numpy(dtype=float)
    lows = sdf["low"].to_numpy(dtype=float)
    closes = sdf["close"].to_numpy(dtype=float)
    vols = sdf["volume"].to_numpy(dtype=float)
    vwaps = sdf["vwap"].to_numpy(dtype=float)
    ema9s = sdf["ema9"].to_numpy(dtype=float)
    ema15s = sdf["ema15"].to_numpy(dtype=float)
    slots = sdf["clock_slot"].astype(str).to_numpy()
    times = sdf["timestamp"].to_numpy()

    last_idx = len(sdf) - 1
    imp_base_low = float(min(lows[max(0, sig_idx - 1)], lows[sig_idx]))
    imp_vol = float(vols[sig_idx])
    swing_high = float(highs[sig_idx])
    peak_idx = sig_idx
    dip_seen = False
    dip_idx = -1
    dip_bar_high = float("inf")
    pb_low = float("inf")
    pb_vols: list[float] = []

    alerts: list[PullbackAlert] = []

    def _fibs(sh: float, base_lo: float) -> tuple[float, float, float]:
        leg = max(0.0, sh - base_lo)
        return (
            round(sh - 0.382 * leg, 2),
            round(sh - 0.500 * leg, 2),
            round(sh - 0.618 * leg, 2),
        )

    # Walk forward bar-by-bar strictly without lookahead (matches VP12 in run_volscan_pullback_study)
    max_k = min(last_idx, sig_idx + max_pb_bars)
    reclaim_emitted = False
    k = sig_idx + 1
    while k <= max_k:
        if slots[k] > entry_end_time:
            break

        if not dip_seen and highs[k] >= swing_high:
            swing_high = float(highs[k])
            peak_idx = k
            pb_low = float("inf")
            pb_vols = []
            k += 1
            continue

        imp_leg = swing_high - imp_base_low
        if imp_leg <= 0:
            break
        if closes[k] < imp_base_low:
            break

        cur_retrace_low = (swing_high - lows[k]) / imp_leg
        cur_retrace_close = (swing_high - closes[k]) / imp_leg
        if cur_retrace_low > max(0.786, fib_max + 0.12) or cur_retrace_close > max(0.68, fib_max + 0.05):
            break

        if k > peak_idx:
            pb_vols.append(float(vols[k]))
            if lows[k] < pb_low:
                pb_low = float(lows[k])

        e9 = float(ema9s[k])
        e15 = float(ema15s[k])
        vw = float(vwaps[k])
        touches_ma = (lows[k] <= e9 * 1.004) or (lows[k] <= e15 * 1.005) or (lows[k] <= vw * 1.006)
        in_zone = (
            touches_ma
            and (fib_min <= cur_retrace_low <= fib_max)
            and (cur_retrace_close <= fib_max)
            and (closes[k] >= vw * 0.995)
        )

        triggered = False
        if dip_seen and k > dip_idx:
            prior_pb_vols = pb_vols[:-1] if len(pb_vols) > 1 else pb_vols
            pb_vol_ratio = (float(np.mean(prior_pb_vols)) / imp_vol) if (imp_vol > 0 and prior_pb_vols) else 1.0
            if pb_vol_ratio <= max_pb_vol_ratio:
                if highs[k] > dip_bar_high and opens[k] <= dip_bar_high * 1.015 and lows[k] > pb_low * 0.990:
                    raw_entry = float(max(opens[k], dip_bar_high))
                    eff_pb_low = min(pb_low, float(lows[k]))
                    raw_stop = eff_pb_low * (1.0 - sl_buffer_pct)
                    eff_tick = tick_size if tick_size is not None else 0.05
                    entry_px = round_to_tick(raw_entry, eff_tick, mode="nearest") if eff_tick else round(raw_entry, 2)
                    stop_px = round_to_tick(raw_stop, eff_tick, mode="floor") if eff_tick else round(raw_stop, 2)
                    raw_risk = entry_px - stop_px
                    risk_pct = (raw_risk / entry_px) if entry_px > 0 else 0.0
                    if raw_risk > 0 and min_risk_pct <= risk_pct <= max_risk_pct:
                        tp1_px = round_to_tick(entry_px + 2.0 * raw_risk, eff_tick, mode="nearest") if eff_tick else round(entry_px + 2.0 * raw_risk, 2)
                        be_px = round_to_tick(entry_px + 1.0 * raw_risk, eff_tick, mode="nearest") if eff_tick else round(entry_px + 1.0 * raw_risk, 2)
                        retrace_at_pb = (swing_high - eff_pb_low) / imp_leg
                        f382, f500, f618 = _fibs(swing_high, imp_base_low)
                        triggered = True
                        reclaim_emitted = True
                        if (not last_bar_only) or (k == last_idx):
                            alerts.append(
                                PullbackAlert(
                                    kind="pullback_reclaim",
                                    symbol=symbol,
                                    timeframe=timeframe,
                                    timestamp=pd.Timestamp(times[k]).to_pydatetime(),
                                    origin=origin,
                                    signal_time=sig_ts,
                                    signal_track=sig_track,
                                    signal_range_pct=sig_range_pct,
                                    close=float(closes[k]),
                                    swing_high=swing_high,
                                    impulse_base_low=imp_base_low,
                                    fib_382=f382,
                                    fib_500=f500,
                                    fib_618=f618,
                                    entry_price=float(entry_px),
                                    stop_price=float(stop_px),
                                    tp1_price=float(tp1_px),
                                    be_price=float(be_px),
                                    risk_pct=float(risk_pct),
                                    retrace_pct=float(retrace_at_pb),
                                    pb_vol_ratio=float(pb_vol_ratio),
                                    ema9=_opt_float(e9),
                                    ema15=_opt_float(e15),
                                    vwap=_opt_float(vw),
                                    is_forming=bool(is_forming and k == last_idx),
                                )
                            )
                        break
                elif in_zone and highs[k] < dip_bar_high:
                    dip_bar_high = float(highs[k])
                    dip_idx = k

        if not triggered and in_zone:
            if not dip_seen:
                dip_seen = True
                dip_idx = k
                dip_bar_high = float(highs[k])
            elif highs[k] < dip_bar_high:
                dip_bar_high = float(highs[k])
                dip_idx = k

        k += 1

    # Stage 1 informational watch alert for blocked >= 5.0% giant Volscan candles (e.g. FINEORG 6.3%)
    if is_blocked_giant and not reclaim_emitted and not dip_seen:
        if (not last_bar_only) or (last_idx - sig_idx <= 2):
            f382, f500, f618 = _fibs(swing_high, imp_base_low)
            cur_row = sdf.iloc[last_idx]
            alerts.insert(
                0,
                PullbackAlert(
                    kind="pullback_watch",
                    symbol=symbol,
                    timeframe=timeframe,
                    timestamp=pd.Timestamp(cur_row["timestamp"]).to_pydatetime(),
                    origin=origin,
                    signal_time=sig_ts,
                    signal_track=sig_track,
                    signal_range_pct=sig_range_pct,
                    close=float(cur_row["close"]),
                    swing_high=swing_high,
                    impulse_base_low=imp_base_low,
                    fib_382=f382,
                    fib_500=f500,
                    fib_618=f618,
                    ema9=_opt_float(cur_row.get("ema9")),
                    ema15=_opt_float(cur_row.get("ema15")),
                    vwap=_opt_float(cur_row.get("vwap")),
                    is_forming=bool(is_forming),
                ),
            )

    return alerts


def format_pullback_alert(
    alert: PullbackAlert,
    *,
    sent_at: datetime | None = None,
    running_elapsed_s: float | None = None,
) -> str:
    """Format an optional informational Telegram message for 2nd-Chance Pullback Watch / Reclaim (VP12)."""

    from zoneinfo import ZoneInfo

    ts = alert.timestamp.strftime("%Y-%m-%d %H:%M")
    sig_hm = alert.signal_time.strftime("%H:%M")
    sent_dt = sent_at or datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
    sent_str = sent_dt.strftime("%Y-%m-%d %H:%M:%S IST")
    track_label = "Track A" if alert.signal_track == "early_escalation" else "Track B"
    origin_label = (
        f"Blocked Giant ({alert.signal_range_pct * 100:.2f}% > 5.0% cap @ {sig_hm}, {track_label})"
        if alert.origin == "blocked_giant"
        else f"Volscan {track_label} ({alert.signal_range_pct * 100:.2f}% @ {sig_hm})"
    )

    if alert.kind == "pullback_watch":
        live_tag = " [LIVE]" if alert.is_forming else ""
        lines = [
            f"👀 2ND-CHANCE PULLBACK WATCH [INFO]{live_tag}: {alert.symbol} ({alert.timeframe})",
            f"Origin: {origin_label}",
            f"Bar: {ts} IST | Alert Sent: {sent_str}",
            f"Do NOT chase giant candle — wait for quiet pullback (<50% vol) into support:",
            f"  Fib 38.2%: ₹{alert.fib_382:.2f} | 50%: ₹{alert.fib_500:.2f} | 61.8%: ₹{alert.fib_618:.2f}",
        ]
        ma_parts: list[str] = []
        if alert.ema9 is not None:
            ma_parts.append(f"EMA9 ₹{alert.ema9:.2f}")
        if alert.ema15 is not None:
            ma_parts.append(f"EMA15 ₹{alert.ema15:.2f}")
        if alert.vwap is not None:
            ma_parts.append(f"VWAP ₹{alert.vwap:.2f}")
        if ma_parts:
            lines.append("  Support MAs: " + " | ".join(ma_parts))
        lines.append(f"  Swing High: ₹{alert.swing_high:.2f} | Invalidation Base: ₹{alert.impulse_base_low:.2f}")
        lines.append(f"Chart: https://www.tradingview.com/chart/?symbol=NSE:{alert.symbol}")
        lines.append("Informational VP12 watchlist ping — does NOT consume V00 daily trade cap.")
        return "\n".join(lines)

    # kind == 'pullback_reclaim'
    live_tag = " [LIVE — FORMING BAR]" if alert.is_forming else ""
    lines = [
        f"🔄 2ND-CHANCE PULLBACK RECLAIM [INFO]{live_tag}: {alert.symbol} ({alert.timeframe})",
        f"Setup: VP12 (Fib 30–65% + EMA/VWAP + Quiet <50% PB Vol → Reclaim)",
        f"Origin: {origin_label}",
        f"Bar: {ts} IST | Alert Sent: {sent_str}",
    ]
    if alert.entry_price is not None and alert.stop_price is not None and alert.risk_pct is not None:
        lines.append(
            f"Reclaim Entry: ₹{alert.entry_price:.2f} | Tight SL: ₹{alert.stop_price:.2f} ({alert.risk_pct * 100:.2f}%)"
        )
    if alert.tp1_price is not None and alert.be_price is not None:
        lines.append(
            f"TP1 (1:2): ₹{alert.tp1_price:.2f} → Trail EMA9 | BE @ +1R: ₹{alert.be_price:.2f}"
        )
    lines.append(
        f"Prior Swing High: ₹{alert.swing_high:.2f} | Retrace: {(alert.retrace_pct or 0.0) * 100:.1f}% | "
        f"PB Vol: {(alert.pb_vol_ratio or 0.0):.2f}x impulse"
    )
    ma_parts = []
    if alert.ema9 is not None:
        ma_parts.append(f"EMA9 ₹{alert.ema9:.2f}")
    if alert.ema15 is not None:
        ma_parts.append(f"EMA15 ₹{alert.ema15:.2f}")
    if alert.vwap is not None:
        ma_parts.append(f"VWAP ₹{alert.vwap:.2f}")
    if ma_parts:
        lines.append("Support: " + " | ".join(ma_parts))
    lines.append(f"Chart: https://www.tradingview.com/chart/?symbol=NSE:{alert.symbol}")
    if alert.is_forming and running_elapsed_s is not None:
        rem = max(0, 300 - max(0, int(round(running_elapsed_s))))
        lines.append(f"Early live reclaim: {rem}s BEFORE candle close")
    lines.append("Informational 2nd-chance alert only — does NOT consume V00 daily trade cap.")
    return "\n".join(lines)


class AlertDeduplicator:
    """Thread-safe, crash-safe deduplicator preventing any duplicate Telegram alerts.

    Enforces four isolated levels of deduplication:
    1. Exact candle key: (symbol, timeframe, timestamp)
    2. Optional per-symbol-per-session key: (symbol, timeframe, YYYY-MM-DD) so the same
       stock never fires a second entry alert on the same trading day (e.g. consecutive
       candles or Track A followed by Track B).
    3. Confirm-high trigger key: prevents duplicate Track B breakout confirmation pings.
    4. Informational pullback alert key: (symbol, timeframe, YYYY-MM-DD, kind) — completely
       separate from V00 signals and daily_counts.
    5. ADDITIONAL 1m ignition alert key: (symbol, timeframe, YYYY-MM-DD, track) — 1 per
       track per symbol per day, completely separate from V00 signals and daily_counts
       so 1m alerts never consume or block the original 5m daily cap.

    Persists atomically to JSON so restarts and GitHub Actions shifts never re-send alerts.
    """

    def __init__(
        self,
        state_path: str | Path | None = None,
        *,
        one_per_symbol_per_day: bool = True,
    ) -> None:
        import os
        import threading

        self._os = os
        self._lock = threading.Lock()
        self._state_path = Path(state_path) if state_path else None
        self.one_per_symbol_per_day = bool(one_per_symbol_per_day)
        self._seen: set[tuple[str, str, str]] = set()
        self._seen_sessions: set[tuple[str, str, str]] = set()
        self._seen_confirms: set[tuple[str, str, str]] = set()
        self._seen_pullbacks: set[tuple[str, str, str, str]] = set()
        self._seen_ignition_1m: set[tuple[str, str, str, str]] = set()
        self._daily_counts: dict[str, int] = {}
        if self._state_path and self._state_path.exists():
            try:
                data = json.loads(self._state_path.read_text(encoding="utf-8"))
                for item in data.get("seen", []):
                    if isinstance(item, list) and len(item) == 3:
                        self._seen.add((str(item[0]), str(item[1]), str(item[2])))
                for item in data.get("seen_sessions", []):
                    if isinstance(item, list) and len(item) == 3:
                        self._seen_sessions.add((str(item[0]), str(item[1]), str(item[2])))
                for item in data.get("seen_confirms", []):
                    if isinstance(item, list) and len(item) == 3:
                        self._seen_confirms.add((str(item[0]), str(item[1]), str(item[2])))
                for item in data.get("seen_pullbacks", []):
                    if isinstance(item, list) and len(item) == 4:
                        self._seen_pullbacks.add((str(item[0]), str(item[1]), str(item[2]), str(item[3])))
                for item in data.get("seen_ignition_1m", []):
                    if isinstance(item, list) and len(item) == 4:
                        self._seen_ignition_1m.add((str(item[0]), str(item[1]), str(item[2]), str(item[3])))
                for day_k, cnt in data.get("daily_counts", {}).items():
                    self._daily_counts[str(day_k)] = int(cnt)
            except Exception as exc:
                log.warning("Could not load deduplicator state from %s: %s", self._state_path, exc)

    def _save(self) -> None:
        if not self._state_path:
            return
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "seen": [list(x) for x in sorted(self._seen)[-2000:]],
                "seen_sessions": [list(x) for x in sorted(self._seen_sessions)[-2000:]],
                "seen_confirms": [list(x) for x in sorted(self._seen_confirms)[-2000:]],
                "seen_pullbacks": [list(x) for x in sorted(self._seen_pullbacks)[-2000:]],
            "seen_ignition_1m": [list(x) for x in sorted(self._seen_ignition_1m)[-2000:]],
                "daily_counts": self._daily_counts,
            }
            tmp = self._state_path.with_suffix(self._state_path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            self._os.replace(tmp, self._state_path)
        except Exception as exc:
            log.warning("Could not save deduplicator state to %s: %s", self._state_path, exc)

    def _key(self, signal: Signal) -> tuple[str, str, str]:
        ts_str = signal.timestamp.isoformat() if isinstance(signal.timestamp, datetime) else str(signal.timestamp)
        return (signal.symbol.upper(), signal.timeframe, ts_str)

    def _session_key(self, signal: Signal) -> tuple[str, str, str]:
        day_str = (
            signal.timestamp.strftime("%Y-%m-%d")
            if isinstance(signal.timestamp, datetime)
            else str(signal.timestamp)[:10]
        )
        return (signal.symbol.upper(), signal.timeframe, day_str)

    def first_time(self, signal: Signal) -> bool:
        with self._lock:
            key = self._key(signal)
            sess_key = self._session_key(signal)
            if key in self._seen:
                return False
            if self.one_per_symbol_per_day and sess_key in self._seen_sessions:
                return False
            self._seen.add(key)
            if self.one_per_symbol_per_day:
                self._seen_sessions.add(sess_key)
            self._save()
            return True

    def first_confirm_trigger(self, signal: Signal) -> bool:
        with self._lock:
            key = self._key(signal)
            if key in self._seen_confirms:
                return False
            self._seen_confirms.add(key)
            self._save()
            return True

    def first_pullback_alert(self, alert: PullbackAlert) -> bool:
        """Deduplicate informational VP12 pullback watch/reclaim alerts (1 per symbol+kind+day).

        Completely isolated from V00 ``_seen_sessions`` and ``_daily_counts``.
        """
        with self._lock:
            day_str = (
                alert.timestamp.strftime("%Y-%m-%d")
                if isinstance(alert.timestamp, datetime)
                else str(alert.timestamp)[:10]
            )
            key = (alert.symbol.upper(), alert.timeframe, day_str, str(alert.kind))
            if key in self._seen_pullbacks:
                return False
            self._seen_pullbacks.add(key)
            self._save()
            return True

    def first_ignition_1m_alert(self, signal: Signal) -> bool:
        """Deduplicate ADDITIONAL 1m ignition alerts (1 per symbol+track+day).

        Completely isolated from V00 ``_seen_sessions`` and ``_daily_counts``: a 1m
        ignition alert never consumes the original 5m daily cap and never blocks a
        later original-track alert on the same symbol.
        """
        with self._lock:
            day_str = (
                signal.timestamp.strftime("%Y-%m-%d")
                if isinstance(signal.timestamp, datetime)
                else str(signal.timestamp)[:10]
            )
            key = (signal.symbol.upper(), signal.timeframe, day_str, str(signal.track))
            if key in self._seen_ignition_1m:
                return False
            self._seen_ignition_1m.add(key)
            self._save()
            return True

    def daily_count(self, session_date: str) -> int:
        with self._lock:
            return self._daily_counts.get(session_date, 0)

    def record_daily_alert(self, session_date: str) -> int:
        with self._lock:
            new_cnt = self._daily_counts.get(session_date, 0) + 1
            self._daily_counts[session_date] = new_cnt
            self._save()
            return new_cnt
