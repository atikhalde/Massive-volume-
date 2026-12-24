from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import run_backtest
from .config import StrategyConfig
from .indicators import add_features, prepare_bars, qualify_signals

# User's 8 gold-standard early-ignition candles (symbol, date, HH:MM IST)
GOLD_SETUPS: list[tuple[str, str, str]] = [
    ("ARROWGREEN", "2026-12-16", "12:15"),
    ("CENTENKA", "2026-12-17", "10:45"),
    ("SURAKSHA", "2026-12-17", "12:05"),
    ("AVTNPL", "2026-12-17", "10:30"),
    ("NRAIL", "2026-12-17", "14:15"),
    ("PARAGMILK", "2026-12-18", "11:00"),
    ("SPMLINFRA", "2026-12-18", "12:10"),
    ("SIGACHI", "2026-12-18", "14:20"),
]


def _safe_float(v, digits: int = 4):
    if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
        return None
    try:
        fv = float(v)
        if not np.isfinite(fv):
            return None
        return round(fv, digits)
    except Exception:
        return None


def _compute_daily_background(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly no-lookahead multi-day / daily background features merged per (symbol, timeframe, session)."""
    gkeys = ["symbol", "timeframe"]
    daily = (
        df.groupby(["symbol", "timeframe", "session"], sort=False)
        .agg(
            day_open=("open", "first"),
            day_high=("high", "max"),
            day_low=("low", "min"),
            day_close=("close", "last"),
            day_vol=("volume", "sum"),
            day_turnover=("turnover", "sum"),
            day_bars=("close", "size"),
            day_zero_vol_bars=("volume", lambda s: int((s == 0).sum())),
        )
        .reset_index()
    )
    daily = daily.sort_values(["symbol", "timeframe", "session"], kind="stable").reset_index(drop=True)
    by_s = daily.groupby(gkeys, sort=False)

    daily["prev_day_close"] = by_s["day_close"].shift(1)
    daily["prev_day_high"] = by_s["day_high"].shift(1)
    daily["prev_day_low"] = by_s["day_low"].shift(1)
    daily["prev_day_vol"] = by_s["day_vol"].shift(1)
    daily["day_range_pct"] = (daily["day_high"] - daily["day_low"]) / daily["day_close"].replace(0, np.nan)
    daily["prev_day_range_pct"] = by_s["day_range_pct"].shift(1)

    daily["gap_pct"] = (daily["day_open"] - daily["prev_day_close"]) / daily["prev_day_close"].replace(0, np.nan)

    # Prior multi-day returns (strictly prior completed sessions)
    c1 = daily["prev_day_close"]
    for n in (1, 3, 5, 10, 20):
        cn = by_s["day_close"].shift(1 + n)
        daily[f"daily_ret_{n}d"] = (c1 - cn) / cn.replace(0, np.nan)

    # Prior N-day highs / lows (strictly completed prior days)
    for n in (3, 5, 10, 20):
        daily[f"prior_{n}d_high"] = by_s["day_high"].transform(
            lambda s, n=n: s.shift(1).rolling(n, min_periods=min(2, n)).max()
        )
        daily[f"prior_{n}d_low"] = by_s["day_low"].transform(
            lambda s, n=n: s.shift(1).rolling(n, min_periods=min(2, n)).min()
        )

    # Multi-day volatility contraction (VCP / NR squeeze): 5d avg daily range / 20d avg daily range
    r5 = by_s["day_range_pct"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())
    r20 = by_s["day_range_pct"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    daily["daily_range_squeeze_5_20"] = r5 / r20.replace(0, np.nan)

    # Multi-day volume baselines & dryness
    daily["avg_3d_daily_vol"] = by_s["day_vol"].transform(lambda s: s.shift(1).rolling(3, min_periods=2).mean())
    daily["avg_5d_daily_vol"] = by_s["day_vol"].transform(lambda s: s.shift(1).rolling(5, min_periods=2).mean())
    daily["avg_20d_daily_vol"] = by_s["day_vol"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    daily["prior_vol_dry_ratio_3_20"] = daily["avg_3d_daily_vol"] / daily["avg_20d_daily_vol"].replace(0, np.nan)
    daily["prev_day_vol_ratio_20d"] = daily["prev_day_vol"] / daily["avg_20d_daily_vol"].replace(0, np.nan)

    # Liquidity tier: normal 20d avg daily turnover in ₹ Crores
    daily["avg_20d_daily_turnover_cr"] = (
        by_s["day_turnover"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean()) / 1e7
    )

    # Daily EMAs (strictly lagged by 1 completed day so no lookahead)
    daily["daily_ema10"] = by_s["day_close"].transform(lambda s: s.ewm(span=10, adjust=False).mean().shift(1))
    daily["daily_ema20"] = by_s["day_close"].transform(lambda s: s.ewm(span=20, adjust=False).mean().shift(1))

    # Zero-volume bar fraction over prior 5 days (sleepy/thin stock signature)
    zero_frac = daily["day_zero_vol_bars"] / daily["day_bars"].replace(0, np.nan)
    daily["pct_bars_zero_vol_5d"] = (
        zero_frac.groupby([daily["symbol"], daily["timeframe"]], sort=False)
        .transform(lambda s: s.shift(1).rolling(5, min_periods=2).mean())
    )

    keep = [
        "symbol", "timeframe", "session",
        "day_open", "prev_day_close", "prev_day_high", "prev_day_low", "prev_day_range_pct",
        "gap_pct", "daily_ret_1d", "daily_ret_3d", "daily_ret_5d", "daily_ret_10d", "daily_ret_20d",
        "prior_3d_high", "prior_5d_high", "prior_10d_high", "prior_20d_high", "prior_20d_low",
        "daily_range_squeeze_5_20",
        "avg_5d_daily_vol", "avg_20d_daily_vol", "prior_vol_dry_ratio_3_20", "prev_day_vol_ratio_20d",
        "avg_20d_daily_turnover_cr", "daily_ema10", "daily_ema20", "pct_bars_zero_vol_5d",
    ]
    return daily[keep]


def enrich_forensic_features(bars: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    """Compute all 55+ intraday + multi-day background features (strictly no lookahead)."""
    df = add_features(bars, cfg)
    daily = _compute_daily_background(df)
    df = df.merge(daily, on=["symbol", "timeframe", "session"], how="left")

    gkeys = ["symbol", "timeframe"]
    skeys = ["symbol", "timeframe", "session"]
    by_s = df.groupby(gkeys, sort=False)
    by_sess = df.groupby(skeys, sort=False)

    # Extra intraday microstructure & compression features (batched into a dict to avoid fragmentation)
    extra: dict[str, pd.Series] = {}
    extra["turnover_cr"] = df["turnover"] / 1e7
    extra["bar_range_pct"] = (df["high"] - df["low"]) / df["open"].replace(0, np.nan)
    vol20 = by_s["volume"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    extra["rvol_20"] = df["volume"] / vol20.replace(0, np.nan)
    prev_vol = by_s["volume"].shift(1)
    extra["vol_vs_prev_bar"] = df["volume"] / prev_vol.replace(0, np.nan)

    # % of normal FULL-DAY volume traded in THIS SINGLE 5m bar!
    extra["bar_vol_pct_of_20d_daily"] = df["volume"] / df["avg_20d_daily_vol"].replace(0, np.nan)
    extra["bar_vol_pct_of_5d_daily"] = df["volume"] / df["avg_5d_daily_vol"].replace(0, np.nan)

    # Clock time in minutes since 09:15
    clock_min = (df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute) - (9 * 60 + 15)
    extra["clock_minutes"] = clock_min
    frac_day = (clock_min.clip(lower=5) / 375.0).clip(lower=1 / 75.0, upper=1.0)
    extra["cum_day_vol_vs_expected"] = df["cum_volume"] / (df["avg_20d_daily_vol"] * frac_day).replace(0, np.nan)

    # Sustained coil & range compression
    extra["coil_spread_avg_6b"] = by_s["coil_spread_pct"].transform(lambda s: s.rolling(6, min_periods=2).mean())
    prev_close = by_s["close"].shift(1)
    h24 = by_s["high"].transform(lambda s: s.shift(1).rolling(24, min_periods=6).max())
    l24 = by_s["low"].transform(lambda s: s.shift(1).rolling(24, min_periods=6).min())
    extra["prior_24bar_range_pct"] = (h24 - l24) / prev_close.replace(0, np.nan)

    prior_sess_low = by_sess["low"].transform(lambda s: s.shift(1).expanding().min())
    extra["prior_session_range_pct"] = (df["prior_session_high"] - prior_sess_low) / df["day_open"].replace(0, np.nan)
    # Session high excluding noisy 09:15-09:25 opening bars (many coiled setups like SIGACHI/CENTENKA/PARAGMILK open higher at 09:15 then coil flat!)
    hi_ex_open = df["high"].where(df["clock_slot"] >= "09:30", np.nan)
    prior_hi_ex_open = hi_ex_open.groupby([df["symbol"], df["timeframe"], df["session"]], sort=False).transform(
        lambda s: s.shift(1).expanding().max()
    )
    extra["close_vs_sess_high_ex_open_pct"] = (df["close"] - prior_hi_ex_open) / prior_hi_ex_open.replace(0, np.nan)

    extra["prior_atr_pct"] = df["prior_atr"] / prev_close.replace(0, np.nan)
    # 50-bar ATR for intraday volatility squeeze
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr50 = tr.groupby([df["symbol"], df["timeframe"]], sort=False).transform(
        lambda s: s.shift(1).rolling(50, min_periods=15).mean()
    )
    extra["atr_squeeze_14_50"] = df["prior_atr"] / atr50.replace(0, np.nan)

    # Pre-ignition volume drought (last 12 bars vs 50-bar baseline) and prior 6-bar max RVOL
    mean_v12 = by_s["volume"].transform(lambda s: s.shift(1).rolling(12, min_periods=4).mean())
    extra["intraday_vol_drought_12_50"] = mean_v12 / df["volume_baseline"].replace(0, np.nan)
    extra["prior_6bar_max_rvol"] = by_s["rvol"].transform(lambda s: s.shift(1).rolling(6, min_periods=1).max())

    # Launch distance / anti-late-entry distances
    prev_vwap = by_s["vwap"].shift(1)
    extra["open_vs_vwap_pct"] = (df["open"] - prev_vwap) / prev_vwap.replace(0, np.nan)
    extra["close_vs_vwap_pct"] = (df["close"] - df["vwap"]) / df["vwap"].replace(0, np.nan)
    extra["close_vs_prior12_high_pct"] = (df["close"] - df["prior_range_high"]) / df["prior_range_high"].replace(0, np.nan)
    extra["close_vs_session_high_pct"] = (df["close"] - df["prior_session_high"]) / df["prior_session_high"].replace(0, np.nan)
    extra["pre_move_from_day_open_pct"] = (df["open"] - df["day_open"]) / df["day_open"].replace(0, np.nan)
    extra["pre_move_from_12bar_low_pct"] = (df["open"] - df["prior_range_low"]) / df["prior_range_low"].replace(0, np.nan)

    prev_ema9 = by_s["ema9"].shift(1)
    ema9_6ago = by_s["ema9"].shift(7)
    extra["ema9_slope_prev6_pct"] = (prev_ema9 - ema9_6ago) / ema9_6ago.replace(0, np.nan)

    # Multi-day clear air / overhead supply distances
    extra["dist_to_prev_day_high_pct"] = (df["close"] - df["prev_day_high"]) / df["prev_day_high"].replace(0, np.nan)
    extra["dist_to_5d_high_pct"] = (df["close"] - df["prior_5d_high"]) / df["prior_5d_high"].replace(0, np.nan)
    extra["dist_to_10d_high_pct"] = (df["close"] - df["prior_10d_high"]) / df["prior_10d_high"].replace(0, np.nan)
    extra["dist_to_20d_high_pct"] = (df["close"] - df["prior_20d_high"]) / df["prior_20d_high"].replace(0, np.nan)
    extra["dist_to_20d_low_pct"] = (df["close"] - df["prior_20d_low"]) / df["prior_20d_low"].replace(0, np.nan)
    rng20 = (df["prior_20d_high"] - df["prior_20d_low"]).replace(0, np.nan)
    extra["pos_in_20d_range"] = (df["close"] - df["prior_20d_low"]) / rng20

    extra["close_vs_daily_ema10_pct"] = (df["close"] - df["daily_ema10"]) / df["daily_ema10"].replace(0, np.nan)
    extra["close_vs_daily_ema20_pct"] = (df["close"] - df["daily_ema20"]) / df["daily_ema20"].replace(0, np.nan)
    extra["daily_ema10_vs_20_pct"] = (df["daily_ema10"] - df["daily_ema20"]) / df["daily_ema20"].replace(0, np.nan)
    extra["close_price"] = df["close"]
    return pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)


FEATURE_COLS: list[str] = [
    # Ignition bar
    "rvol", "rvol_20", "local_rvol", "turnover_cr", "body_pct", "bar_range_pct",
    "close_pos", "atr_mult", "candle_risk_pct", "vol_vs_prev_bar",
    "bar_vol_pct_of_20d_daily", "bar_vol_pct_of_5d_daily", "cum_day_vol_vs_expected", "clock_minutes",
    # Coil / compression / anti-late-entry
    "bars_above_all3", "bars_below_all3", "coil_spread_pct", "coil_spread_avg_6b",
    "prior_range_pct", "prior_24bar_range_pct", "prior_session_range_pct",
    "prior_atr_pct", "atr_squeeze_14_50", "intraday_vol_drought_12_50", "prior_6bar_max_rvol",
    "open_vs_vwap_pct", "low_above_cluster_pct", "close_vs_vwap_pct",
    "close_vs_prior12_high_pct", "close_vs_session_high_pct", "close_vs_sess_high_ex_open_pct",
    "pre_move_from_day_open_pct", "pre_move_from_12bar_low_pct",
    "ema9_slope_prev6_pct", "vwap_slope_pct",
    # Multi-day / daily background
    "prior_vol_dry_ratio", "prior_vol_dry_ratio_3_20", "prev_day_vol_ratio_20d",
    "avg_20d_daily_turnover_cr", "gap_pct",
    "daily_ret_1d", "daily_ret_3d", "daily_ret_5d", "daily_ret_10d", "daily_ret_20d",
    "daily_range_squeeze_5_20", "prev_day_range_pct",
    "dist_to_prev_day_high_pct", "dist_to_5d_high_pct", "dist_to_10d_high_pct", "dist_to_20d_high_pct",
    "dist_to_20d_low_pct", "pos_in_20d_range",
    "close_vs_daily_ema10_pct", "close_vs_daily_ema20_pct", "daily_ema10_vs_20_pct",
    "pct_bars_zero_vol_5d", "close_price",
]


def _audit_h25_filters(row: pd.Series, cfg: StrategyConfig) -> list[str]:
    """Return list of human-readable reasons why `row` failed H25 StrategyConfig."""
    reasons: list[str] = []
    rvol = row.get("rvol")
    if pd.isna(rvol) or rvol < cfg.rvol_threshold:
        reasons.append(f"rvol={_safe_float(rvol, 2)} < {cfg.rvol_threshold}")
    if cfg.min_turnover and (pd.isna(row.get("turnover")) or row["turnover"] < cfg.min_turnover):
        reasons.append(f"turnover_cr={_safe_float(row.get('turnover', 0)/1e7, 3)} < {cfg.min_turnover/1e7}")
    if cfg.min_body_pct and (pd.isna(row.get("body_pct")) or row["body_pct"] < cfg.min_body_pct):
        reasons.append(f"body_pct={_safe_float(row.get('body_pct', 0)*100, 2)}% < {cfg.min_body_pct*100:.2f}%")
    if cfg.min_close_pos and (pd.isna(row.get("close_pos")) or row["close_pos"] < cfg.min_close_pos):
        reasons.append(f"close_pos={_safe_float(row.get('close_pos'), 2)} < {cfg.min_close_pos}")
    if cfg.min_atr_mult and (pd.isna(row.get("atr_mult")) or row["atr_mult"] < cfg.min_atr_mult):
        reasons.append(f"atr_mult={_safe_float(row.get('atr_mult'), 2)} < {cfg.min_atr_mult}")
    if cfg.require_breakout:
        brk = row.get("close_vs_prior12_high_pct")
        if pd.isna(brk) or brk <= cfg.breakout_buffer_pct:
            reasons.append(f"brk12={_safe_float((brk or 0)*100, 2)}% <= {cfg.breakout_buffer_pct*100:.2f}%")
    if cfg.require_session_high_break:
        dhi = row.get("close_vs_session_high_pct")
        min_dh = cfg.session_high_buffer_pct if cfg.session_high_buffer_pct is not None else cfg.breakout_buffer_pct
        if pd.isna(dhi) or dhi <= min_dh:
            reasons.append(f"day_hi={_safe_float((dhi or 0)*100, 2)}% <= {min_dh*100:.2f}%")
    if cfg.max_prior_vol_ratio is not None:
        dry = row.get("prior_vol_dry_ratio")
        if pd.notna(dry) and dry > cfg.max_prior_vol_ratio:
            reasons.append(f"dry_ratio={_safe_float(dry, 3)} > {cfg.max_prior_vol_ratio}")
    if cfg.max_coil_spread_pct is not None:
        cs = row.get("coil_spread_pct")
        if pd.notna(cs) and cs > cfg.max_coil_spread_pct:
            reasons.append(f"coil_spread={_safe_float(cs*100, 2)}% > {cfg.max_coil_spread_pct*100:.2f}%")
    if cfg.min_risk_pct and (pd.isna(row.get("candle_risk_pct")) or row["candle_risk_pct"] < cfg.min_risk_pct):
        reasons.append(f"risk_close={_safe_float((row.get('candle_risk_pct') or 0)*100, 2)}% < {cfg.min_risk_pct*100:.2f}%")
    if cfg.max_risk_pct and (pd.isna(row.get("candle_risk_pct")) or row["candle_risk_pct"] > cfg.max_risk_pct):
        reasons.append(f"risk_close={_safe_float((row.get('candle_risk_pct') or 0)*100, 2)}% > {cfg.max_risk_pct*100:.2f}%")
    if cfg.require_above_vwap and not bool(row.get("above_vwap", False)):
        reasons.append("below_vwap")
    if cfg.require_above_ema9_ema15 and not bool(row.get("above_ema9_ema15", False)):
        reasons.append("below_ema9_or_ema15")
    if cfg.require_ema_trend and not bool(row.get("ema_trend_ok", False)):
        reasons.append("ema9<ema20")
    if cfg.max_vwap_ext_pct is not None:
        ve = row.get("close_vs_vwap_pct")
        if pd.notna(ve) and ve > cfg.max_vwap_ext_pct:
            reasons.append(f"vwap_ext={_safe_float(ve*100, 2)}% > {cfg.max_vwap_ext_pct*100:.2f}%")
    slot = str(row.get("clock_slot", ""))
    if cfg.skip_lunch_window and "12:30" <= slot < "13:30":
        reasons.append(f"lunch_window({slot})")
    if slot < cfg.entry_start_time or slot > cfg.entry_end_time:
        reasons.append(f"time_window({slot})")
    return reasons


def _forward_stats_from_close(sess_df: pd.DataFrame, pos: int, sl_buf: float = 0.0002) -> dict:
    """Compute forward 5/10/15-bar and EOD MFE/MAE and 2R TP1 outcome from signal candle close."""
    entry = float(sess_df["close"].iat[pos])
    low = float(sess_df["low"].iat[pos])
    high = float(sess_df["high"].iat[pos])
    stop = low * (1.0 - sl_buf)
    risk = max(entry - stop, 1e-9)
    tp1 = entry + 2.0 * risk

    rem = sess_df.iloc[pos + 1:]
    if len(rem) == 0:
        return {"rem_bars": 0}
    hi = rem["high"].to_numpy(dtype=float)
    lo = rem["low"].to_numpy(dtype=float)
    cl = rem["close"].to_numpy(dtype=float)

    def _mfe(n: int) -> float:
        return float((np.max(hi[:n]) - entry) / entry)

    def _mae(n: int) -> float:
        return float((np.min(lo[:n]) - entry) / entry)

    # Check if TP1 (+2R) hits BEFORE stop loss within 15 bars / session
    tp1_hit_15 = False
    tp1_hit_eod = False
    sl_hit_before_tp1 = False
    tp1_bars = None
    for k in range(len(rem)):
        if lo[k] <= stop:
            sl_hit_before_tp1 = True
            break
        if hi[k] >= tp1:
            tp1_hit_eod = True
            tp1_bars = k + 1
            if k < 15:
                tp1_hit_15 = True
            break

    # Also check confirm_high trigger on bar +1
    confirm_triggered = bool(hi[0] >= high) if len(rem) >= 1 else False
    confirm_mfe_15 = float((np.max(hi[:15]) - high) / high) if confirm_triggered else None

    return {
        "rem_bars": int(len(rem)),
        "mfe_5b_pct": _safe_float(_mfe(5) * 100, 2),
        "mfe_10b_pct": _safe_float(_mfe(10) * 100, 2),
        "mfe_15b_pct": _safe_float(_mfe(15) * 100, 2),
        "mfe_eod_pct": _safe_float(_mfe(len(rem)) * 100, 2),
        "mae_15b_pct": _safe_float(_mae(15) * 100, 2),
        "close_15b_ret_pct": _safe_float(((cl[min(14, len(rem) - 1)] - entry) / entry) * 100, 2),
        "tp1_hit_15b": bool(tp1_hit_15),
        "tp1_hit_eod": bool(tp1_hit_eod),
        "sl_before_tp1": bool(sl_hit_before_tp1),
        "tp1_bars": tp1_bars,
        "confirm_triggered": confirm_triggered,
        "confirm_mfe_15b_pct": _safe_float(confirm_mfe_15 * 100, 2) if confirm_mfe_15 is not None else None,
    }


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    mask = np.isfinite(scores)
    y = y_true[mask]
    s = scores[mask]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos < 5 or n_neg < 5:
        return None
    ranks = pd.Series(s).rank(method="average").to_numpy()
    sum_pos_ranks = float(ranks[y == 1].sum())
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def run_forensic_study(bars: pd.DataFrame, out_json: str | Path) -> dict:
    """Deep forensic analysis of 7 user gold early-entries, all H25 trades, and full-NSE rocket background edge."""
    cfg = StrategyConfig()
    df = enrich_forensic_features(bars, cfg)
    total_symbols = int(df["symbol"].nunique())

    # ------------------------------------------------------------------
    # PART 1: Microscope on ALL 7 User Gold-Standard Early-Ignition Setups
    # ------------------------------------------------------------------
    gold_reports: list[dict] = []
    for sym, date_str, slot in GOLD_SETUPS:
        sess_df = df[(df["symbol"] == sym) & (df["session"].astype(str) == date_str)].reset_index(drop=True)
        if len(sess_df) == 0:
            gold_reports.append({"symbol": sym, "date": date_str, "target_slot": slot, "found": False})
            continue
        matches = sess_df.index[sess_df["clock_slot"] == slot].tolist()
        if not matches:
            gold_reports.append({
                "symbol": sym, "date": date_str, "target_slot": slot, "found": False,
                "available_slots": sess_df["clock_slot"].tolist()[:10],
            })
            continue
        pos = matches[0]
        row = sess_df.iloc[pos]
        # Check if H25 fired anywhere on this session
        h25_sig_mask = qualify_signals(sess_df, cfg)
        h25_slots = sess_df.loc[h25_sig_mask, "clock_slot"].tolist()

        # Bar-by-bar trajectory from pos-3 to pos+8
        traj = []
        for j in range(max(0, pos - 3), min(len(sess_df), pos + 9)):
            r = sess_df.iloc[j]
            traj.append({
                "rel": j - pos,
                "slot": str(r["clock_slot"]),
                "O": _safe_float(r["open"], 2),
                "H": _safe_float(r["high"], 2),
                "L": _safe_float(r["low"], 2),
                "C": _safe_float(r["close"], 2),
                "vol": int(r["volume"]),
                "rvol": _safe_float(r["rvol"], 1),
                "turn_L": _safe_float(r["turnover"] / 1e5, 1),
                "atr_x": _safe_float(r["atr_mult"], 2),
                "body%": _safe_float(r["body_pct"] * 100, 2),
                "coil%": _safe_float((r["coil_spread_pct"] or 0) * 100, 2) if pd.notna(r["coil_spread_pct"]) else None,
                "abv3": int(r["bars_above_all3"]),
            })

        gold_reports.append({
            "symbol": sym,
            "date": date_str,
            "target_slot": slot,
            "found": True,
            "h25_fired_slots": h25_slots,
            "h25_failed_reasons_at_target": _audit_h25_filters(row, cfg),
            "forward_from_target_close": _forward_stats_from_close(sess_df, pos),
            "features": {c: _safe_float(row.get(c), 4) for c in FEATURE_COLS},
            "trajectory": traj,
        })

    # ------------------------------------------------------------------
    # PART 2: Forensic Autopsy of ALL H25 Trades (Winners vs Top-Tick Duds)
    # ------------------------------------------------------------------
    h25_trades, h25_metrics = run_backtest(bars, cfg)
    h25_autopsy: list[dict] = []
    # Also run signal-close version of H25 to measure exact confirm_high cost/benefit
    h25_close_trades, h25_close_metrics = run_backtest(bars, replace(cfg, entry_mode="close"))

    if len(h25_trades) > 0:
        for _, tr in h25_trades.iterrows():
            sym = str(tr["symbol"])
            date_str = str(tr["session"])
            sig_ts = pd.Timestamp(tr["signal_time"])
            sig_slot = sig_ts.strftime("%H:%M")
            sess_df = df[(df["symbol"] == sym) & (df["session"].astype(str) == date_str)].reset_index(drop=True)
            matches = sess_df.index[sess_df["clock_slot"] == sig_slot].tolist()
            if not matches:
                continue
            pos = matches[0]
            row = sess_df.iloc[pos]
            # Trace back to the first bar of the current above_all3 streak
            abv3 = int(row["bars_above_all3"])
            fc_pos = max(0, pos - max(0, abv3 - 1))
            fc_row = sess_df.iloc[fc_pos]
            pct_moved_since_fc = ((float(tr["entry_price"]) - float(fc_row["open"])) / float(fc_row["open"])) * 100.0
            entry_vs_close_slip = ((float(tr["entry_price"]) - float(row["close"])) / float(row["close"])) * 100.0

            h25_autopsy.append({
                "session": date_str,
                "symbol": sym,
                "signal_slot": sig_slot,
                "fc_slot": str(fc_row["clock_slot"]),
                "bars_late_vs_fc": int(pos - fc_pos),
                "pct_moved_since_fc_open": _safe_float(pct_moved_since_fc, 2),
                "confirm_slip_vs_sig_close_pct": _safe_float(entry_vs_close_slip, 2),
                "net_return_pct": _safe_float(float(tr["net_return"]) * 100, 2),
                "mfe_pct": _safe_float(float(tr["mfe_pct"]) * 100, 2),
                "mae_pct": _safe_float(float(tr["mae_pct"]) * 100, 2),
                "tp1_hit": bool(tr["tp1_hit"]),
                "tp1_bars": None if pd.isna(tr["tp1_bars"]) else int(tr["tp1_bars"]),
                "holding_bars": int(tr["holding_bars"]),
                "exit_reason": str(tr["exit_reason"]),
                "bucket": "BIG_WINNER" if (bool(tr["tp1_hit"]) and float(tr["net_return"]) > 0.02) else "DUD_OR_STALL",
                "features": {c: _safe_float(row.get(c), 4) for c in FEATURE_COLS},
            })

    # Feature means: BIG_WINNER vs DUD_OR_STALL inside H25
    h25_winner_vs_dud: list[dict] = []
    if h25_autopsy:
        win_rows = [r for r in h25_autopsy if r["bucket"] == "BIG_WINNER"]
        dud_rows = [r for r in h25_autopsy if r["bucket"] == "DUD_OR_STALL"]
        for c in FEATURE_COLS:
            wv = [r["features"][c] for r in win_rows if r["features"].get(c) is not None]
            dv = [r["features"][c] for r in dud_rows if r["features"].get(c) is not None]
            if len(wv) >= 3 and len(dv) >= 3:
                w_med = float(np.median(wv))
                d_med = float(np.median(dv))
                auc = _roc_auc(
                    np.array([1] * len(wv) + [0] * len(dv)),
                    np.array(wv + dv, dtype=float),
                )
                h25_winner_vs_dud.append({
                    "feature": c,
                    "auc": _safe_float(auc, 3),
                    "abs_edge": _safe_float(abs(auc - 0.5), 3) if auc is not None else 0.0,
                    "winner_med": _safe_float(w_med, 4),
                    "dud_med": _safe_float(d_med, 4),
                })
        h25_winner_vs_dud.sort(key=lambda x: x["abs_edge"], reverse=True)

    # ------------------------------------------------------------------
    # PART 3: Full-NSE Early-Ignition Pool -> Background Edge Discovery!
    # ------------------------------------------------------------------
    # Broad early-ignition screen (deliberately loose so ALL 7 gold candles & early bars enter the pool!)
    pool_mask = (
        (df["clock_slot"] >= "09:45")
        & (df["clock_slot"] <= "14:45")
        & (df["close"] >= 20.0)
        & (df["above_all3"])
        & (df["rvol"] >= 3.0)
        & (df["turnover"] >= 500_000.0)  # ₹5L+ so early ignition bars like CENTENKA/SIGACHI/NRAIL are included
        & (df["body_pct"] >= 0.004)
        & (df["close_pos"] >= 0.50)
        & (df["bars_above_all3"] <= 3)
        & (df["candle_risk_pct"] >= 0.004)
        & (df["candle_risk_pct"] <= 0.045)
    )
    cand_indices = np.flatnonzero(pool_mask.to_numpy())

    # Deduplicate to FIRST qualifying early-ignition bar per (symbol, session) and compute 15-bar forward labels fast via numpy
    sym_arr = df["symbol"].to_numpy()
    sess_arr = df["session"].to_numpy()
    hi_arr = df["high"].to_numpy(dtype=float)
    lo_arr = df["low"].to_numpy(dtype=float)
    cl_arr = df["close"].to_numpy(dtype=float)
    n_total = len(df)

    # Precompute session end index for every row in O(N)
    sess_end = np.empty(n_total, dtype=np.int32)
    end_idx = n_total
    for i in range(n_total - 1, -1, -1):
        if i == n_total - 1 or sym_arr[i] != sym_arr[i + 1] or sess_arr[i] != sess_arr[i + 1]:
            end_idx = i + 1
        sess_end[i] = end_idx

    seen_sess: set[tuple] = set()
    kept_idx: list[int] = []
    mfe15_list: list[float] = []
    mae15_list: list[float] = []
    ret15_list: list[float] = []
    tp1_15_list: list[int] = []
    rocket_list: list[int] = []
    sl_hit_list: list[int] = []

    for idx in cand_indices:
        key = (sym_arr[idx], sess_arr[idx])
        if key in seen_sess:
            continue
        s_end = int(sess_end[idx])
        rem = s_end - (idx + 1)
        if rem < 5:
            continue
        seen_sess.add(key)

        entry = cl_arr[idx]
        stop = lo_arr[idx] * (1.0 - 0.0002)
        risk = max(entry - stop, 1e-9)
        tp1 = entry + 2.0 * risk

        f_end = min(s_end, idx + 1 + 15)
        f_hi = hi_arr[idx + 1 : f_end]
        f_lo = lo_arr[idx + 1 : f_end]
        f_cl = cl_arr[idx + 1 : f_end]

        mfe15 = (float(np.max(f_hi)) - entry) / entry
        mae15 = (float(np.min(f_lo)) - entry) / entry
        ret15 = (float(f_cl[-1]) - entry) / entry

        tp1_hit = 0
        sl_hit = 0
        for k in range(len(f_hi)):
            if f_lo[k] <= stop:
                sl_hit = 1
                break
            if f_hi[k] >= tp1:
                tp1_hit = 1
                break

        is_rocket = 1 if (mfe15 >= 0.05 and mae15 >= -0.025) else 0
        kept_idx.append(int(idx))
        mfe15_list.append(mfe15)
        mae15_list.append(mae15)
        ret15_list.append(ret15)
        tp1_15_list.append(tp1_hit)
        rocket_list.append(is_rocket)
        sl_hit_list.append(sl_hit)

    pool_df = df.iloc[kept_idx].copy().reset_index(drop=True)
    pool_df["mfe15"] = mfe15_list
    pool_df["mae15"] = mae15_list
    pool_df["ret15"] = ret15_list
    pool_df["tp1_15"] = tp1_15_list
    pool_df["is_rocket"] = rocket_list
    pool_df["sl_hit"] = sl_hit_list

    # Rank ALL 57 features by ROC-AUC for predicting (a) is_rocket (+5% in <=15 bars, clean MAE) and (b) tp1_15 (+2R in <=15 bars)
    y_rocket = pool_df["is_rocket"].to_numpy(dtype=int)
    y_tp1 = pool_df["tp1_15"].to_numpy(dtype=int)
    feature_rankings: list[dict] = []
    for c in FEATURE_COLS:
        vals = pd.to_numeric(pool_df[c], errors="coerce").to_numpy(dtype=float)
        auc_r = _roc_auc(y_rocket, vals)
        auc_t = _roc_auc(y_tp1, vals)
        if auc_r is None:
            continue
        valid = np.isfinite(vals)
        v_r = vals[valid & (y_rocket == 1)]
        v_nr = vals[valid & (y_rocket == 0)]
        # Top-decile vs Bottom-half rocket rate & TP1 rate (in the direction of edge!)
        direction = "HIGH" if auc_r >= 0.5 else "LOW"
        if direction == "HIGH":
            q_cut = float(np.nanpercentile(vals[valid], 90))
            top_mask = valid & (vals >= q_cut)
            bot_mask = valid & (vals <= float(np.nanmedian(vals[valid])))
        else:
            q_cut = float(np.nanpercentile(vals[valid], 10))
            top_mask = valid & (vals <= q_cut)
            bot_mask = valid & (vals >= float(np.nanmedian(vals[valid])))
        top_r_rate = float(y_rocket[top_mask].mean()) if top_mask.any() else 0.0
        bot_r_rate = float(y_rocket[bot_mask].mean()) if bot_mask.any() else 0.0
        top_tp1_rate = float(y_tp1[top_mask].mean()) if top_mask.any() else 0.0
        top_ret15 = float(pool_df.loc[top_mask, "ret15"].mean()) if top_mask.any() else 0.0
        feature_rankings.append({
            "feature": c,
            "dir": direction,
            "auc_rocket": _safe_float(auc_r, 4),
            "edge_rocket": _safe_float(abs(auc_r - 0.5), 4),
            "auc_tp1": _safe_float(auc_t, 4) if auc_t is not None else None,
            "rocket_med": _safe_float(np.median(v_r), 4) if len(v_r) else None,
            "non_rocket_med": _safe_float(np.median(v_nr), 4) if len(v_nr) else None,
            "top10_cut": _safe_float(q_cut, 4),
            "top10_rocket_pct": _safe_float(top_r_rate * 100, 2),
            "bot50_rocket_pct": _safe_float(bot_r_rate * 100, 2),
            "lift_x": _safe_float(top_r_rate / max(bot_r_rate, 1e-6), 2),
            "top10_tp1_pct": _safe_float(top_tp1_rate * 100, 2),
            "top10_avg_ret15_pct": _safe_float(top_ret15 * 100, 2),
        })
    feature_rankings.sort(key=lambda x: x["edge_rocket"], reverse=True)

    # Also rank features by scale-invariant TP1 (+2R before SL within 15 bars) edge!
    feature_rankings_tp1: list[dict] = []
    for c in FEATURE_COLS:
        vals = pd.to_numeric(pool_df[c], errors="coerce").to_numpy(dtype=float)
        auc_t = _roc_auc(y_tp1, vals)
        if auc_t is None:
            continue
        valid = np.isfinite(vals)
        direction = "HIGH" if auc_t >= 0.5 else "LOW"
        if direction == "HIGH":
            q_cut = float(np.nanpercentile(vals[valid], 85))
            top_mask = valid & (vals >= q_cut)
            bot_mask = valid & (vals <= float(np.nanmedian(vals[valid])))
        else:
            q_cut = float(np.nanpercentile(vals[valid], 15))
            top_mask = valid & (vals <= q_cut)
            bot_mask = valid & (vals >= float(np.nanmedian(vals[valid])))
        top_t = float(y_tp1[top_mask].mean()) if top_mask.any() else 0.0
        bot_t = float(y_tp1[bot_mask].mean()) if bot_mask.any() else 0.0
        top_r = float(y_rocket[top_mask].mean()) if top_mask.any() else 0.0
        top_ret15 = float(pool_df.loc[top_mask, "ret15"].mean()) if top_mask.any() else 0.0
        bot_ret15 = float(pool_df.loc[bot_mask, "ret15"].mean()) if bot_mask.any() else 0.0
        feature_rankings_tp1.append({
            "feature": c,
            "dir": direction,
            "auc_tp1": _safe_float(auc_t, 4),
            "edge_tp1": _safe_float(abs(auc_t - 0.5), 4),
            "top15_cut": _safe_float(q_cut, 4),
            "top15_tp1_pct": _safe_float(top_t * 100, 2),
            "bot50_tp1_pct": _safe_float(bot_t * 100, 2),
            "tp1_lift_x": _safe_float(top_t / max(bot_t, 1e-6), 2),
            "top15_rocket_pct": _safe_float(top_r * 100, 2),
            "top15_ret15_pct": _safe_float(top_ret15 * 100, 2),
            "bot50_ret15_pct": _safe_float(bot_ret15 * 100, 2),
        })
    feature_rankings_tp1.sort(key=lambda x: x["edge_tp1"], reverse=True)

    # Top 25 actual fastest rockets in the NSE early-ignition pool (to see what other SIGACHIs we missed!)
    top_rockets_df = pool_df[pool_df["is_rocket"] == 1].sort_values("mfe15", ascending=False).head(30)
    top_rockets = [
        {
            "session": str(r["session"]),
            "symbol": str(r["symbol"]),
            "slot": str(r["clock_slot"]),
            "close": _safe_float(r["close"], 2),
            "mfe15_pct": _safe_float(r["mfe15"] * 100, 2),
            "mae15_pct": _safe_float(r["mae15"] * 100, 2),
            "rvol": _safe_float(r["rvol"], 1),
            "turnover_cr": _safe_float(r["turnover_cr"], 2),
            "atr_mult": _safe_float(r["atr_mult"], 2),
            "body_pct": _safe_float(r["body_pct"] * 100, 2),
            "coil_pct": _safe_float((r["coil_spread_pct"] or 0) * 100, 2) if pd.notna(r["coil_spread_pct"]) else None,
            "dry_5_20": _safe_float(r["prior_vol_dry_ratio"], 2),
            "bar_pct_daily_vol": _safe_float((r["bar_vol_pct_of_20d_daily"] or 0) * 100, 2) if pd.notna(r["bar_vol_pct_of_20d_daily"]) else None,
            "dist_pdh_pct": _safe_float((r["dist_to_prev_day_high_pct"] or 0) * 100, 2) if pd.notna(r["dist_to_prev_day_high_pct"]) else None,
            "dist_20dh_pct": _safe_float((r["dist_to_20d_high_pct"] or 0) * 100, 2) if pd.notna(r["dist_to_20d_high_pct"]) else None,
            "bars_above_all3": int(r["bars_above_all3"]),
        }
        for _, r in top_rockets_df.iterrows()
    ]

    # Quick Entry-Mode Head-to-Head on H25 and Early-Ignition Variants
    h25_mode_compare = {
        "h25_confirm_high": {
            "trades": int(h25_metrics["trades"]),
            "wr_pct": _safe_float(h25_metrics["win_rate"] * 100, 1),
            "tp1_pct": _safe_float(h25_metrics["tp1_hit_rate"] * 100, 1),
            "pf": _safe_float(h25_metrics["profit_factor"], 2),
            "net_pct": _safe_float(h25_metrics["total_net_return"] * 100, 2),
            "dd_pct": _safe_float(h25_metrics["max_drawdown"] * 100, 2),
        },
        "h25_close": {
            "trades": int(h25_close_metrics["trades"]),
            "wr_pct": _safe_float(h25_close_metrics["win_rate"] * 100, 1),
            "tp1_pct": _safe_float(h25_close_metrics["tp1_hit_rate"] * 100, 1),
            "pf": _safe_float(h25_close_metrics["profit_factor"], 2),
            "net_pct": _safe_float(h25_close_metrics["total_net_return"] * 100, 2),
            "dd_pct": _safe_float(h25_close_metrics["max_drawdown"] * 100, 2),
        },
    }

    report = {
        "total_symbols": total_symbols,
        "pool_size": int(len(pool_df)),
        "pool_rockets": int(y_rocket.sum()),
        "pool_rocket_rate_pct": _safe_float(float(y_rocket.mean()) * 100, 2) if len(pool_df) else 0.0,
        "pool_tp1_rate_pct": _safe_float(float(y_tp1.mean()) * 100, 2) if len(pool_df) else 0.0,
        "h25_mode_compare": h25_mode_compare,
        "gold_setups": gold_reports,
        "h25_autopsy": h25_autopsy,
        "h25_winner_vs_dud": h25_winner_vs_dud,
        "feature_rankings": feature_rankings,
        "feature_rankings_tp1": feature_rankings_tp1,
        "top_rockets_in_nse": top_rockets,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(report, indent=2))
    return report


EXPLOSIVE_GOLD = {
    "ARROWGREEN": "2026-12-16",
    "CENTENKA": "2026-12-17",
    "NRAIL": "2026-12-17",
    "SIGACHI": "2026-12-18",
    "PARAGMILK": "2026-12-18",
    "SPMLINFRA": "2026-12-18",
    "INDNIPPON": "2026-12-02",
}


def _eval_early_variant(
    bars: pd.DataFrame,
    name: str,
    cfg: StrategyConfig,
    precomputed_groups: list[tuple[str, str, pd.DataFrame]] | None = None,
) -> dict:
    trades, m = run_backtest(bars, cfg, precomputed_groups=precomputed_groups)
    n = int(m["trades"])
    if n > 0:
        max_per_day = int(trades.groupby("session").size().max())
        avg_bars = round(float(trades["holding_bars"].mean()), 1)
        med_bars = round(float(trades["holding_bars"].median()), 1)
        le15_pct = round(float((trades["holding_bars"] <= 15).mean()) * 100, 1)
        avg_mfe = round(float(trades["mfe_pct"].mean()) * 100, 2)
        ts = pd.to_datetime(trades["entry_time"])
        nov = trades[ts.dt.month == 11]
        dec = trades[ts.dt.month == 12]

        def _mpf(sub: pd.DataFrame) -> tuple[int, float, float]:
            if len(sub) == 0:
                return 0, 0.0, 0.0
            wr = round(float((sub["net_return"] > 0).mean()) * 100, 1)
            w = float(sub.loc[sub["net_return"] > 0, "net_return"].sum())
            l = float(-sub.loc[sub["net_return"] < 0, "net_return"].sum())
            pf = round(w / l, 2) if l > 0 else (99.0 if w > 0 else 0.0)
            return int(len(sub)), wr, pf

        nov_n, nov_wr, nov_pf = _mpf(nov)
        dec_n, dec_wr, dec_pf = _mpf(dec)
        gold_hits: dict[str, dict] = {}
        for gsym, gdate in EXPLOSIVE_GOLD.items():
            sub = trades[(trades["symbol"] == gsym) & (trades["session"].astype(str) == gdate)]
            if len(sub) > 0:
                r0 = sub.iloc[0]
                gold_hits[gsym] = {
                    "sig": pd.Timestamp(r0["signal_time"]).strftime("%H:%M"),
                    "entry": pd.Timestamp(r0["entry_time"]).strftime("%H:%M"),
                    "net%": round(float(r0["net_return"]) * 100, 2),
                    "mfe%": round(float(r0["mfe_pct"]) * 100, 2),
                    "tp1": bool(r0["tp1_hit"]),
                }
    else:
        max_per_day = 0
        avg_bars = med_bars = le15_pct = avg_mfe = 0.0
        nov_n = dec_n = 0
        nov_wr = nov_pf = dec_wr = dec_pf = 0.0
        gold_hits = {}

    return {
        "name": name,
        "trades": n,
        "max_day": max_per_day,
        "wr_pct": round(float(m["win_rate"]) * 100, 1),
        "tp1_pct": round(float(m["tp1_hit_rate"]) * 100, 1),
        "pf": None if m["profit_factor"] is None else round(float(m["profit_factor"]), 2),
        "net_pct": round(float(m["total_net_return"]) * 100, 2),
        "avg_net_pct": round(float(m["avg_net_return"]) * 100, 2),
        "exp_r": round(float(m["expectancy_r"]), 2),
        "dd_pct": round(float(m["max_drawdown"]) * 100, 2),
        "avg_bars": avg_bars,
        "med_bars": med_bars,
        "le15_pct": le15_pct,
        "avg_mfe_pct": avg_mfe,
        "sl_ex": int(m["stop_exits"]),
        "be_ex": int(m["be_stop_exits"]),
        "ts_ex": int(m.get("time_stop_exits", 0)),
        "trail_ex": int(m["ema9_trail_exits"]),
        "eod_ex": int(m["eod_exits"]),
        "nov_n": nov_n,
        "nov_wr": nov_wr,
        "nov_pf": nov_pf,
        "dec_n": dec_n,
        "dec_wr": dec_wr,
        "dec_pf": dec_pf,
        "gold_count": len(gold_hits),
        "gold_hits": gold_hits,
        "trade_log": [
            {
                "sym": str(row["symbol"]),
                "sig": pd.Timestamp(row["signal_time"]).strftime("%m-%d %H:%M"),
                "ent": pd.Timestamp(row["entry_time"]).strftime("%H:%M"),
                "bars": int(row["holding_bars"]),
                "net%": round(float(row["net_return"]) * 100, 2),
                "mfe%": round(float(row["mfe_pct"]) * 100, 2),
                "reason": str(row["exit_reason"]),
            }
            for _, row in trades.iterrows()
        ] if 0 < len(trades) <= 30 else [],
    }


def run_early_edge_sweep(bars: pd.DataFrame, out_json: str | Path) -> dict:
    """Round 6 NRAIL + Early-Ignition Verification Sweep (L00-L23) on full NSE 5m universe."""
    from .config import build_early_escalation_config

    total_symbols = int(bars["symbol"].astype(str).str.upper().str.strip().nunique())
    h25 = StrategyConfig(min_prev_day_range_pct=None, enable_early_escalation_track=False)
    dual_cur = StrategyConfig()
    esc_cur = build_early_escalation_config(dual_cur)

    # Single-pass feature precomputation (computes BOTH prior_session_high and prior_session_high_ex_open!)
    tf_series = bars["timeframe"].astype(str) if "timeframe" in bars.columns else pd.Series("5m", index=bars.index)
    sym_series = bars["symbol"].astype(str).str.upper().str.strip()
    precomp: list[tuple[str, str, pd.DataFrame]] = []
    cand_syms: set[str] = set()
    nrail_audit: list[dict] = []

    for (sym, tf), raw_grp in bars.groupby([sym_series, tf_series], sort=False):
        if len(raw_grp) < 2:
            continue
        g = add_features(raw_grp, dual_cur)
        if len(g) < 2:
            continue
        if str(sym) == "NRAIL":
            sub_nr = g[(g["session"].astype(str) == "2026-12-17") & (g["clock_slot"].isin(["14:10", "14:15", "14:20", "14:25", "14:30", "14:35"]))]
            esc_mask = qualify_signals(g, esc_cur)
            core_mask = qualify_signals(g, dual_cur)
            for idx, r in sub_nr.iterrows():
                vwap_ext = float((r["close"] - r["vwap"]) / r["vwap"]) if r["vwap"] else None
                sh_ex = float((r["close"] - r["prior_session_high_ex_open"]) / r["prior_session_high_ex_open"]) if pd.notna(r["prior_session_high_ex_open"]) and r["prior_session_high_ex_open"] else None
                brk12 = float((r["close"] - r["prior_range_high"]) / r["prior_range_high"]) if pd.notna(r["prior_range_high"]) and r["prior_range_high"] else None
                nrail_audit.append({
                    "slot": str(r["clock_slot"]),
                    "open": round(float(r["open"]), 2),
                    "high": round(float(r["high"]), 2),
                    "low": round(float(r["low"]), 2),
                    "close": round(float(r["close"]), 2),
                    "vol": int(r["volume"]),
                    "turn_L": round(float(r["turnover"]) / 1e5, 2),
                    "rvol": round(float(r["rvol"]), 2) if pd.notna(r["rvol"]) else None,
                    "prev_rvol": round(float(r["prev_bar_rvol"]), 2) if pd.notna(r["prev_bar_rvol"]) else None,
                    "vol_accel": round(float(r["vol_accel_ratio"]), 2) if pd.notna(r["vol_accel_ratio"]) else None,
                    "atr_mult": round(float(r["atr_mult"]), 3) if pd.notna(r["atr_mult"]) else None,
                    "body_pct": round(float(r["body_pct"]) * 100, 2),
                    "close_pos": round(float(r["close_pos"]), 3) if pd.notna(r["close_pos"]) else None,
                    "risk_pct": round(float(r["candle_risk_pct"]) * 100, 2),
                    "vwap_ext_pct": round(vwap_ext * 100, 2) if vwap_ext is not None else None,
                    "open_vs_vwap_pct": round(float(r["open_vs_prev_vwap_pct"]) * 100, 2) if pd.notna(r["open_vs_prev_vwap_pct"]) else None,
                    "coil_pct": round(float(r["coil_spread_pct"]) * 100, 3) if pd.notna(r["coil_spread_pct"]) else None,
                    "prev_coil_pct": round(float(r["prev_coil_spread_pct"]) * 100, 3) if pd.notna(r["prev_coil_spread_pct"]) else None,
                    "abv3": int(r["bars_above_all3"]),
                    "ema_trend": bool(r["ema_trend_ok"]),
                    "above_all3": bool(r["above_all3"]),
                    "sh_ex_pct": round(sh_ex * 100, 2) if sh_ex is not None else None,
                    "brk12_pct": round(brk12 * 100, 2) if brk12 is not None else None,
                    "dry_5d": round(float(r["prior_vol_dry_ratio"]), 3) if pd.notna(r["prior_vol_dry_ratio"]) else None,
                    "dry_3d": round(float(r["prior_vol_dry_ratio_3d"]), 3) if pd.notna(r["prior_vol_dry_ratio_3d"]) else None,
                    "bv5d_pct": round(float(r["bar_vol_pct_of_recent_daily"]) * 100, 1) if pd.notna(r["bar_vol_pct_of_recent_daily"]) else None,
                    "bv20d_pct": round(float(r["bar_vol_pct_of_daily"]) * 100, 1) if pd.notna(r["bar_vol_pct_of_daily"]) else None,
                    "pdr_pct": round(float(r["prev_day_range_pct"]) * 100, 2) if pd.notna(r["prev_day_range_pct"]) else None,
                    "adt_cr": round(float(r["avg_daily_turnover_cr"]), 2) if pd.notna(r["avg_daily_turnover_cr"]) else None,
                    "close_gt_prev_hi": bool(pd.notna(r["prev_bar_high"]) and r["close"] > r["prev_bar_high"]),
                    "pass_esc_cur": bool(esc_mask.loc[idx]),
                    "pass_core_cur": bool(core_mask.loc[idx]),
                })

        has_cand = bool(
            (
                (g["rvol"] >= 14.5)
                & (g["turnover"] >= 1_800_000.0)
                & (g["atr_mult"] >= 3.0)
                & g["above_all3"]
            ).any()
        )
        if not has_cand and str(sym) not in EXPLOSIVE_GOLD:
            continue
        cand_syms.add(str(sym))
        precomp.append((sym, tf, g))
    sub = bars.head(1)  # unused when precomputed_groups is passed

    # Strict Bar-#1 High-Conviction Coil-Ignition base (with newly discovered background filters!)
    b1 = replace(
        h25,
        rvol_threshold=20.0,
        dry_ratio_mode="min_3d_5d",
        max_prior_vol_ratio=0.65,
        min_turnover=2_000_000.0,
        min_bar_vol_pct_of_recent_daily=0.40,
        min_prev_day_range_pct=0.020,
        max_avg_daily_turnover_cr=25.0,
        min_body_pct=0.010,
        min_close_pos=0.65,
        min_atr_mult=5.0,
        breakout_buffer_pct=0.005,
        require_session_high_break=True,
        session_high_exclude_open_until="09:30",
        session_high_buffer_pct=0.005,
        require_ema_trend=True,
        require_first_cross_all3=True,
        first_cross_max_bars=1,
        max_coil_spread_pct=0.007,
        max_risk_pct=0.036,
        enforce_entry_risk_cap=True,
        max_vwap_ext_pct=0.050,
        entry_mode="confirm_high",
        momentum_timeout_bars=12,
        momentum_min_r=1.0,
        max_trades_per_day=3,
    )

    variants: list[tuple[str, StrategyConfig]] = [
        # Controls
        ("L00_DUAL_current", dual_cur),
        ("L01_ESC_current", esc_cur),

        # Block A: Fixing Track A (early_2bar_close) VWAP extension & ATR floor (does NRAIL 14:20 fire cleanly?)
        ("L02_ESC_vwap055", replace(esc_cur, max_vwap_ext_pct=0.055)),
        ("L03_ESC_vwap065", replace(esc_cur, max_vwap_ext_pct=0.065)),
        ("L04_ESC_vwapNone", replace(esc_cur, max_vwap_ext_pct=None)),
        ("L05_ESC_vwap065_atr35", replace(esc_cur, max_vwap_ext_pct=0.065, min_atr_mult=3.5)),
        ("L06_ESC_vwap065_atr38", replace(esc_cur, max_vwap_ext_pct=0.065, min_atr_mult=3.8)),
        ("L07_ESC_vwapNone_atr35", replace(esc_cur, max_vwap_ext_pct=None, min_atr_mult=3.5)),
        ("L08_ESC_vwapNone_atr35_r50", replace(esc_cur, max_vwap_ext_pct=None, min_atr_mult=3.5, max_risk_pct=0.050)),
        ("L09_ESC_vwap065_atr35_r50_coil08", replace(esc_cur, max_vwap_ext_pct=0.065, min_atr_mult=3.5, max_risk_pct=0.050, max_coil_spread_pct=0.008)),
        ("L10_ESC_vwap065_atr38_ovw35", replace(esc_cur, max_vwap_ext_pct=0.065, min_atr_mult=3.8, max_open_vs_vwap_pct=0.035)),
        ("L11_ESC_vwap080_atr38_bv50", replace(esc_cur, max_vwap_ext_pct=0.080, min_atr_mult=3.8, min_bar_vol_pct_of_recent_daily=0.50)),

        # Block B: Strict Bar-#1 High-Conviction Coil Ignition WITH new background filters (pdr>=2% + bv5d>=40% + bv20d!)
        ("L12_B1_CONF_bv5d40_r36", b1),
        ("L13_B1_CONF_bv5d40_r50", replace(b1, max_risk_pct=0.050)),
        ("L14_B1_CONF_bv5d40_bv20d20_r50", replace(b1, min_bar_vol_pct_of_daily=0.20, max_risk_pct=0.050)),
        ("L15_B1_CONF_bv5d40_bv20d25_r50", replace(b1, min_bar_vol_pct_of_daily=0.25, max_risk_pct=0.050)),
        ("L16_B1_CONF_bv5d40_bv20d20_r50_noEmaT", replace(b1, min_bar_vol_pct_of_daily=0.20, max_risk_pct=0.050, require_ema_trend=False)),
        ("L17_B1_CLOSE_bv5d40_r36", replace(b1, entry_mode="close")),
        ("L18_B1_CLOSE_bv5d40_bv20d20_r36", replace(b1, entry_mode="close", min_bar_vol_pct_of_daily=0.20)),
        ("L19_B1_CLOSE_bv5d40_bv20d25_r36", replace(b1, entry_mode="close", min_bar_vol_pct_of_daily=0.25)),
        ("L20_B1_CLOSE_bv5d45_bv20d25_r36_rv22", replace(b1, entry_mode="close", min_bar_vol_pct_of_recent_daily=0.45, min_bar_vol_pct_of_daily=0.25, rvol_threshold=22.0)),
        ("L21_B1_CLOSE_bv5d40_bv20d25_r36_noEmaT", replace(b1, entry_mode="close", min_bar_vol_pct_of_daily=0.25, require_ema_trend=False)),
        ("L22_B1_CLOSE_bv5d45_bv20d25_r40_body20", replace(b1, entry_mode="close", min_bar_vol_pct_of_recent_daily=0.45, min_bar_vol_pct_of_daily=0.25, max_risk_pct=0.040, min_body_pct=0.020)),
        ("L23_B1_CONF_bv5d45_bv20d25_r50_body20", replace(b1, min_bar_vol_pct_of_recent_daily=0.45, min_bar_vol_pct_of_daily=0.25, max_risk_pct=0.050, min_body_pct=0.020)),
    ]

    results = [
        _eval_early_variant(
            sub,
            name,
            c,
            precomputed_groups=precomp,
        )
        for name, c in variants
    ]
    out = {
        "total_symbols": total_symbols,
        "candidate_symbols": len(cand_syms),
        "nrail_audit": nrail_audit,
        "variants": results,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(out, indent=2))
    return out


def run_failed_trade_audit(bars: pd.DataFrame, out_json: str | Path) -> dict:
    """Deep 75+ feature forensic autopsy comparing failed/negative/stalled trades vs TP1 winners."""
    cfg = StrategyConfig()
    trades, metrics = run_backtest(bars, cfg)
    df = enrich_forensic_features(bars, cfg)

    gkeys = ["symbol", "timeframe"]
    skeys = ["symbol", "timeframe", "session"]
    by_s = df.groupby(gkeys, sort=False)
    by_sess = df.groupby(skeys, sort=False)

    extra: dict[str, pd.Series] = {}
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    extra["upper_wick_pct"] = (df["high"] - np.maximum(df["open"], df["close"])) / rng
    extra["lower_wick_pct"] = (np.minimum(df["open"], df["close"]) - df["low"]) / rng
    prev_close = by_s["close"].shift(1)
    extra["gap_from_prev_close_pct"] = (df["open"] - prev_close) / prev_close.replace(0, np.nan)
    extra["open_vs_prev_high_pct"] = (df["open"] - df["prev_bar_high"]) / df["prev_bar_high"].replace(0, np.nan)
    extra["prev_bar_body_pct"] = by_s["body_pct"].shift(1)
    extra["prev_bar_close_pos"] = by_s["close_pos"].shift(1)
    extra["prev_bar_atr_mult"] = by_s["atr_mult"].shift(1)
    extra["prev_bar_turnover_cr"] = by_s["turnover_cr"].shift(1)
    extra["prev_bar_open_vs_vwap_pct"] = by_s["open_vs_vwap_pct"].shift(1)
    extra["prev_bar_close_vs_vwap_pct"] = by_s["close_vs_vwap_pct"].shift(1)
    extra["prev_bar_range_pct"] = by_s["bar_range_pct"].shift(1)
    extra["prev_bar_upper_wick_pct"] = by_s["upper_wick_pct"].shift(1) if "upper_wick_pct" in df.columns else extra["upper_wick_pct"].groupby([df["symbol"], df["timeframe"]], sort=False).shift(1)
    extra["prev2_bar_rvol"] = by_s["rvol"].shift(2)
    extra["prior_12bar_max_rvol"] = by_s["rvol"].transform(lambda s: s.shift(1).rolling(12, min_periods=1).max())
    extra["prior_12bar_max_rvol_ex1"] = by_s["rvol"].transform(lambda s: s.shift(2).rolling(11, min_periods=1).max())
    prior_sess_low = by_sess["low"].transform(lambda s: s.shift(1).expanding().min())
    extra["move_from_day_low_pct"] = (df["close"] - prior_sess_low) / prior_sess_low.replace(0, np.nan)
    extra["open_from_day_low_pct"] = (df["open"] - prior_sess_low) / prior_sess_low.replace(0, np.nan)
    extra["close_vs_day_open_pct"] = (df["close"] - df["day_open"]) / df["day_open"].replace(0, np.nan)
    extra["close_vs_prev_day_close_pct"] = (df["close"] - df["prev_day_close"]) / df["prev_day_close"].replace(0, np.nan)
    pdr = (df["prev_day_high"] - df["prev_day_low"]).replace(0, np.nan)
    extra["prev_day_close_pos"] = (df["prev_day_close"] - df["prev_day_low"]) / pdr
    extra["dist_to_3d_high_pct"] = (df["close"] - df["prior_3d_high"]) / df["prior_3d_high"].replace(0, np.nan)
    # Minutes until 12:30 lunch (positive if before 12:30, negative if afternoon)
    extra["mins_before_lunch"] = (12 * 60 + 30) - (df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute)
    # Session bar index (how many bars into the session)
    extra["session_bar_num"] = by_sess.cumcount() + 1
    df = pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)

    all_feat_cols = list(dict.fromkeys(
        FEATURE_COLS
        + [
            "prev_coil_spread_pct", "prev_bar_rvol", "vol_accel_ratio",
            "upper_wick_pct", "lower_wick_pct", "gap_from_prev_close_pct",
            "open_vs_prev_high_pct", "prev_bar_body_pct", "prev_bar_close_pos",
            "prev_bar_atr_mult", "prev_bar_turnover_cr", "prev_bar_open_vs_vwap_pct",
            "prev_bar_close_vs_vwap_pct", "prev_bar_range_pct", "prev_bar_upper_wick_pct",
            "prev2_bar_rvol", "prior_12bar_max_rvol", "prior_12bar_max_rvol_ex1",
            "move_from_day_low_pct", "open_from_day_low_pct", "close_vs_day_open_pct",
            "close_vs_prev_day_close_pct", "prev_day_close_pos", "dist_to_3d_high_pct",
            "mins_before_lunch", "session_bar_num",
        ]
    ))

    trade_records: list[dict] = []
    for _, tr in trades.iterrows():
        sym = str(tr["symbol"])
        sig_ts = pd.Timestamp(tr["signal_time"])
        sub = df[(df["symbol"] == sym) & (df["timestamp"] == sig_ts)]
        if len(sub) == 0:
            continue
        r = sub.iloc[0]
        g_sym = df[(df["symbol"] == sym) & (df["session"] == r["session"])].reset_index(drop=True)
        pos_matches = g_sym.index[g_sym["timestamp"] == sig_ts].tolist()
        traj: list[dict] = []
        if pos_matches:
            p0 = pos_matches[0]
            for rel in range(-5, 13):
                idx = p0 + rel
                if 0 <= idx < len(g_sym):
                    b = g_sym.iloc[idx]
                    traj.append({
                        "rel": rel,
                        "slot": str(b["clock_slot"]),
                        "O": round(float(b["open"]), 2),
                        "H": round(float(b["high"]), 2),
                        "L": round(float(b["low"]), 2),
                        "C": round(float(b["close"]), 2),
                        "vol": int(b["volume"]),
                        "turn_L": round(float(b["turnover"]) / 1e5, 1),
                        "rvol": _safe_float(b["rvol"], 1),
                        "atr_x": _safe_float(b["atr_mult"], 1),
                        "body%": _safe_float(float(b["body_pct"]) * 100, 2),
                        "cpos": _safe_float(b["close_pos"], 2),
                        "vwap%": _safe_float(float(b["close_vs_vwap_pct"]) * 100, 2),
                        "coil%": _safe_float(float(b["coil_spread_pct"]) * 100, 2),
                        "abv3": int(b["bars_above_all3"]),
                    })

        nr = float(tr["net_return"]) * 100
        tp1 = bool(tr["tp1_hit"])
        bucket = "NEGATIVE" if nr < 0 else ("STALLED_NO_TP1" if not tp1 else "TP1_WINNER")
        feats = {c: _safe_float(r[c], 4) for c in all_feat_cols if c in df.columns}
        trade_records.append({
            "symbol": sym,
            "session": str(tr["session"]),
            "signal_track": str(tr.get("signal_track", "")),
            "signal_slot": sig_ts.strftime("%H:%M"),
            "entry_slot": pd.Timestamp(tr["entry_time"]).strftime("%H:%M"),
            "entry_price": round(float(tr["entry_price"]), 2),
            "net_return_pct": round(nr, 2),
            "mfe_pct": round(float(tr["mfe_pct"]) * 100, 2),
            "mae_pct": round(float(tr["mae_pct"]) * 100, 2),
            "risk_pct": round(float(tr["risk_pct"]) * 100, 2),
            "tp1_hit": tp1,
            "holding_bars": int(tr["holding_bars"]),
            "exit_reason": str(tr["exit_reason"]),
            "bucket": bucket,
            "features": feats,
            "trajectory": traj,
        })

    def _rank_separators(neg_rows: list[dict], win_rows: list[dict]) -> list[dict]:
        ranked: list[dict] = []
        for col in all_feat_cols:
            nv = [t["features"].get(col) for t in neg_rows if t["features"].get(col) is not None]
            wv = [t["features"].get(col) for t in win_rows if t["features"].get(col) is not None]
            if len(nv) < 2 or len(wv) < 3:
                continue
            # Exact Mann-Whitney AUC
            wins_gt = sum(1.0 if w > n else (0.5 if w == n else 0.0) for w in wv for n in nv)
            auc = wins_gt / (len(wv) * len(nv))
            sep = abs(auc - 0.5) * 2.0  # 0.0 = random, 1.0 = PERFECT 100% separation!
            ranked.append({
                "feature": col,
                "sep": round(sep, 3),
                "auc": round(auc, 3),
                "direction": "HIGHER_WINS" if auc >= 0.5 else "LOWER_WINS",
                "fail_min": round(min(nv), 4),
                "fail_med": round(float(np.median(nv)), 4),
                "fail_max": round(max(nv), 4),
                "win_min": round(min(wv), 4),
                "win_med": round(float(np.median(wv)), 4),
                "win_max": round(max(wv), 4),
            })
        ranked.sort(key=lambda x: x["sep"], reverse=True)
        return ranked

    neg_all = [t for t in trade_records if t["bucket"] == "NEGATIVE"]
    non_tp1 = [t for t in trade_records if t["bucket"] != "TP1_WINNER"]
    winners = [t for t in trade_records if t["bucket"] == "TP1_WINNER"]

    early_fail = [t for t in non_tp1 if t["signal_track"] == "early_2bar_close"]
    early_win = [t for t in winners if t["signal_track"] == "early_2bar_close"]
    core_fail = [t for t in non_tp1 if t["signal_track"] != "early_2bar_close"]
    core_win = [t for t in winners if t["signal_track"] != "early_2bar_close"]

    out = {
        "total_trades": len(trade_records),
        "negative_count": len(neg_all),
        "non_tp1_count": len(non_tp1),
        "winner_count": len(winners),
        "separators_negative_vs_winners": _rank_separators(neg_all, winners)[:30],
        "separators_non_tp1_vs_winners": _rank_separators(non_tp1, winners)[:30],
        "separators_early_track": _rank_separators(early_fail, early_win)[:25],
        "separators_core_track": _rank_separators(core_fail, core_win)[:25],
        "trades": trade_records,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(out, indent=2))
    return out


def run_anti_failure_sweep(
    bars: pd.DataFrame,
    out_json: str | Path,
) -> dict:
    """Round 7 full-NSE ablation sweep testing structurally causal anti-failure guards."""

    import math

    base = StrategyConfig()
    feat = add_features(bars, base)
    groups = [
        (sym, tf, g.reset_index(drop=True))
        for (sym, tf), g in feat.groupby(["symbol", "timeframe"], sort=False)
    ]

    gold_syms = {"INDNIPPON", "ARROWGREEN", "CENTENKA", "NRAIL", "SPMLINFRA", "SIGACHI"}

    variants: list[tuple[str, str, StrategyConfig]] = [
        ("F00_live_baseline", "Current live Dual-Track baseline (main PR #15)", base),
        ("F01_b2r_45", "Both tracks: min_body_to_range=0.45", replace(base, min_body_to_range=0.45)),
        ("F02_b2r_50", "Both tracks: min_body_to_range=0.50 (natural 50% boundary)", replace(base, min_body_to_range=0.50)),
        ("F03_b2r_55", "Both tracks: min_body_to_range=0.55", replace(base, min_body_to_range=0.55)),
        ("F04_early_prev_vwap", "Track A: Bar #1 closed above session VWAP", replace(base, require_prev_above_vwap=True)),
        ("F05_early_prev_all3", "Track A: Bar #1 closed above VWAP+EMA9+EMA15", replace(base, require_prev_above_all3=True)),
        ("F06_patr_20", "Both tracks: min_prior_atr_pct=0.20%", replace(base, min_prior_atr_pct=0.0020)),
        ("F07_core_ret10_m2", "Track B Core: prior 10d return >= -2.0%", replace(base, min_prior_10d_return_pct=-0.02)),
        ("F08_core_ret10_00", "Track B Core: prior 10d return >= 0.0% (natural zero boundary)", replace(base, min_prior_10d_return_pct=0.00)),
        ("F09_core_ret10_p1", "Track B Core: prior 10d return >= +1.0%", replace(base, min_prior_10d_return_pct=0.01)),
        ("F10_core_ema10gt20", "Track B Core: daily EMA10 >= EMA20", replace(base, require_daily_ema_uptrend=True)),
        ("F11_core_pos20_58", "Track B Core: pos_in_20d_range >= 0.58", replace(base, min_pos_in_20d_range=0.58)),
        ("F12_core_max_lrvol50", "Track B Core: max_local_rvol <= 50x", replace(base, max_local_rvol=50.0)),
        ("F13_early_b2r50_prevAll3", "b2r>=0.50 + Track A prev_above_all3", replace(base, min_body_to_range=0.50, require_prev_above_all3=True)),
        ("F14_early_b2r50_prevVwap", "b2r>=0.50 + Track A prev_above_vwap", replace(base, min_body_to_range=0.50, require_prev_above_vwap=True)),
        ("F15_full_b2r50_prevAll3_ret10_00", "b2r>=0.50 + Track A prev_above_all3 + Core ret10d>=0%", replace(base, min_body_to_range=0.50, require_prev_above_all3=True, min_prior_10d_return_pct=0.00)),
        ("F16_full_b2r50_prevVwap_ret10_00", "b2r>=0.50 + Track A prev_above_vwap + Core ret10d>=0%", replace(base, min_body_to_range=0.50, require_prev_above_vwap=True, min_prior_10d_return_pct=0.00)),
        ("F17_full_b2r45_prevAll3_ret10_m2", "Wide margin: b2r>=0.45 + Track A prev_above_all3 + Core ret10d>=-2%", replace(base, min_body_to_range=0.45, require_prev_above_all3=True, min_prior_10d_return_pct=-0.02)),
        ("F18_full_b2r50_prevAll3_ema10gt20", "b2r>=0.50 + Track A prev_above_all3 + Core daily EMA10>=EMA20", replace(base, min_body_to_range=0.50, require_prev_above_all3=True, require_daily_ema_uptrend=True)),
        ("F19_full_b2r50_prevAll3_ret10_00_patr20", "F15 + min_prior_atr_pct=0.20%", replace(base, min_body_to_range=0.50, require_prev_above_all3=True, min_prior_10d_return_pct=0.00, min_prior_atr_pct=0.0020)),
    ]

    base_keys: set[str] | None = None
    results: list[dict] = []
    for name, desc, cfg in variants:
        tr, m = run_backtest(bars, cfg, precomputed_groups=groups)
        keys = set()
        neg_list = []
        non_tp1_list = []
        core_n = 0
        early_n = 0
        golds_hit: list[str] = []
        if len(tr):
            for _, row in tr.iterrows():
                k = f"{row['symbol']}@{str(row['signal_time'])[:16]}({row['signal_track'][:5]})"
                keys.add(k)
                if str(row["signal_track"]).startswith("early"):
                    early_n += 1
                else:
                    core_n += 1
                if str(row["symbol"]) in gold_syms and str(row["symbol"]) not in golds_hit:
                    golds_hit.append(str(row["symbol"]))
                if float(row["net_return"]) < 0:
                    neg_list.append(f"{row['symbol']}({float(row['net_return'])*100:+.2f}%)")
                if not bool(row["tp1_hit"]):
                    non_tp1_list.append(f"{row['symbol']}({float(row['net_return'])*100:+.2f}%,{row['exit_reason']})")

        if base_keys is None:
            base_keys = keys
            removed = []
            added = []
        else:
            removed = sorted(base_keys - keys)
            added = sorted(keys - base_keys)

        pf = m["profit_factor"]
        results.append({
            "name": name,
            "desc": desc,
            "trades": int(m["trades"]),
            "core_trades": core_n,
            "early_trades": early_n,
            "wins": int(m["wins"]),
            "losses": int(m["losses"]),
            "breakeven": int(m["breakeven"]),
            "win_rate_pct": round(float(m["win_rate"]) * 100.0, 2),
            "tp1_rate_pct": round(float(m["tp1_hit_rate"]) * 100.0, 2),
            "profit_factor": None if (pf is None or not math.isfinite(pf)) else round(float(pf), 2),
            "pf_is_inf": bool(pf is not None and math.isinf(pf)),
            "total_net_pct": round(float(m["total_net_return"]) * 100.0, 2),
            "compounded_net_pct": None if m["compounded_net_return"] is None else round(float(m["compounded_net_return"]) * 100.0, 2),
            "avg_net_r": round(float(m["avg_net_r"]), 3),
            "avg_net_pct": round(float(m["avg_net_return"]) * 100.0, 2),
            "max_dd_pct": round(float(m["max_drawdown"]) * 100.0, 2),
            "gold_count": len(golds_hit),
            "gold_syms": sorted(golds_hit),
            "negative_trades": neg_list,
            "non_tp1_trades": non_tp1_list,
            "removed_vs_base": removed,
            "added_vs_base": added,
        })

    out = {"variants": results}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(out, indent=2))
    return out


def diagnose_symbol_session(
    bars: pd.DataFrame,
    symbol: str,
    session_date: str | None,
    start_slot: str = "11:45",
    end_slot: str = "13:15",
    out_json: str | Path | None = None,
) -> dict:
    """Exact per-bar, per-filter audit for Track 0 (bar1_ignition), Track A (early_2bar_close) & Track B (core_confirm_high)."""

    from .config import build_bar1_ignition_config, build_early_escalation_config
    from .nse_universe import fetch_nse_all_symbols, fetch_nse_intraday_universe

    sym = symbol.upper().strip()
    base = StrategyConfig()
    early = build_early_escalation_config(base)
    bar1 = build_bar1_ignition_config(base)

    in_nse_all = None
    nse_source = None
    in_intraday_universe = None
    intraday_source = None
    intraday_meta = None
    try:
        all_syms, nse_source = fetch_nse_all_symbols(fallback_file="config/symbols.txt")
        in_nse_all = sym in set(all_syms)
    except Exception as exc:
        nse_source = f"error:{exc}"
    try:
        uni_syms, meta_map, intraday_source = fetch_nse_intraday_universe(fallback_file="config/symbols.txt")
        in_intraday_universe = sym in set(uni_syms)
        m_obj = meta_map.get(sym)
        if m_obj is not None:
            intraday_meta = {
                "series": m_obj.series,
                "price_band_pct": m_obj.price_band_pct,
                "asm_gsm_flag": m_obj.asm_gsm_flag,
                "tick_size": m_obj.tick_size,
                "security_id": m_obj.security_id,
            }
    except Exception as exc:
        intraday_source = f"error:{exc}"

    sub = bars[bars["symbol"].astype(str).str.upper().str.strip() == sym].copy()
    if len(sub) == 0:
        out = {
            "symbol": sym,
            "in_nse_all": in_nse_all,
            "nse_source": nse_source,
            "rows_loaded": 0,
            "error": "No OHLCV bars loaded for symbol",
        }
        if out_json:
            Path(out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(out_json).write_text(json.dumps(out, indent=2))
        return out

    feat = add_features(sub, base)
    sessions = sorted(str(s) for s in feat["session"].unique())
    target_sess = session_date if (session_date and session_date in sessions) else sessions[-1]

    core_pass = qualify_signals(feat, base)
    early_pass = qualify_signals(feat, early)
    bar1_pass = qualify_signals(feat, bar1)

    def _fval(v):
        if v is None or (isinstance(v, (float, np.floating)) and (np.isnan(v) or np.isinf(v))):
            return None
        if isinstance(v, (np.bool_, bool)):
            return bool(v)
        if isinstance(v, (np.integer, int)):
            return int(v)
        if isinstance(v, str):
            return v
        return round(float(v), 6)

    def _audit_row(row, cfg: StrategyConfig, label: str) -> dict:
        checks: dict[str, dict] = {}
        two_bar = bool(cfg.require_two_bar_escalation)

        def add_chk(name: str, ok: bool, val, req: str):
            checks[name] = {"ok": bool(ok), "val": _fval(val), "req": req}

        add_chk("rvol", pd.notna(row["rvol"]) and row["rvol"] >= cfg.rvol_threshold, row["rvol"], f">={cfg.rvol_threshold}")
        add_chk("min_close", row["close"] >= cfg.min_close, row["close"], f">={cfg.min_close}")
        add_chk("turnover_cr", row["turnover"] >= cfg.min_turnover, row["turnover"] / 1e7, f">={cfg.min_turnover/1e7:.2f}Cr")
        brk_line = row["prior_range_high"] * (1.0 + cfg.breakout_buffer_pct) if pd.notna(row["prior_range_high"]) else np.nan
        brk_ext = (row["close"] - row["prior_range_high"]) / row["prior_range_high"] if pd.notna(row["prior_range_high"]) and row["prior_range_high"] > 0 else np.nan
        add_chk("prior_12b_breakout", pd.notna(brk_line) and row["close"] > brk_line, brk_ext, f">{cfg.breakout_buffer_pct:.4f}")
        sh_col = "prior_session_high_ex_open" if cfg.session_high_exclude_open_until else "prior_session_high"
        sh_buf = cfg.breakout_buffer_pct if cfg.session_high_buffer_pct is None else float(cfg.session_high_buffer_pct)
        sh_val = row.get(sh_col, np.nan)
        sh_ext = (row["close"] - sh_val) / sh_val if pd.notna(sh_val) and sh_val > 0 else np.nan
        add_chk("session_high_break", pd.notna(sh_val) and row["close"] > sh_val * (1.0 + sh_buf), sh_ext, f">{sh_buf:.4f} ({sh_col})")
        add_chk("body_pct", row["body_pct"] >= cfg.min_body_pct, row["body_pct"], f">={cfg.min_body_pct:.4f}")
        if cfg.max_candle_range_pct is not None and cfg.max_candle_range_pct > 0:
            crng_val = row.get("candle_range_pct", (row["high"] - row["low"]) / row["low"] if row["low"] > 0 else np.nan)
            add_chk("max_candle_range_pct", pd.notna(crng_val) and crng_val <= cfg.max_candle_range_pct, crng_val, f"<={cfg.max_candle_range_pct:.4f}")
        if cfg.min_body_to_range is not None:
            add_chk("body_to_range", pd.notna(row["body_to_range"]) and row["body_to_range"] >= cfg.min_body_to_range, row["body_to_range"], f">={cfg.min_body_to_range:.2f}")
        add_chk("close_pos", pd.notna(row["close_pos"]) and row["close_pos"] >= cfg.min_close_pos, row["close_pos"], f">={cfg.min_close_pos:.2f}")
        add_chk("candle_risk_pct", cfg.min_risk_pct <= row["candle_risk_pct"] <= cfg.max_risk_pct, row["candle_risk_pct"], f"[{cfg.min_risk_pct:.3f}, {cfg.max_risk_pct:.3f}]")
        add_chk("atr_mult", pd.notna(row["atr_mult"]) and row["atr_mult"] >= cfg.min_atr_mult, row["atr_mult"], f">={cfg.min_atr_mult:.1f}x")
        if cfg.min_prior_atr_pct is not None:
            add_chk("prior_atr_pct", pd.notna(row["prior_atr_pct"]) and row["prior_atr_pct"] >= cfg.min_prior_atr_pct, row["prior_atr_pct"], f">={cfg.min_prior_atr_pct:.4f}")
        add_chk("above_vwap", bool(row["above_vwap"]), (row["close"] - row["vwap"]) / row["vwap"] if row["vwap"] > 0 else np.nan, ">0")
        if cfg.max_vwap_ext_pct is not None:
            vwap_ext = (row["close"] - row["vwap"]) / row["vwap"] if row["vwap"] > 0 else np.nan
            add_chk("max_vwap_ext_pct", pd.notna(vwap_ext) and vwap_ext <= cfg.max_vwap_ext_pct, vwap_ext, f"<={cfg.max_vwap_ext_pct:.4f}")
        add_chk("ema_trend_ok", bool(row["ema_trend_ok"]), bool(row["ema_trend_ok"]), "close>ema9&15 & ema9>=ema20")
        coil_col = "prev_coil_spread_pct" if two_bar else "coil_spread_pct"
        if cfg.max_coil_spread_pct is not None:
            add_chk("coil_spread_pct", pd.notna(row[coil_col]) and row[coil_col] <= cfg.max_coil_spread_pct, row[coil_col], f"<={cfg.max_coil_spread_pct:.4f} ({coil_col})")
        if cfg.require_first_cross_all3:
            add_chk("bars_above_all3", 1 <= int(row["bars_above_all3"]) <= int(cfg.first_cross_max_bars), int(row["bars_above_all3"]), f"[1, {cfg.first_cross_max_bars}]")
        if two_bar:
            add_chk("prev_bar_rvol", pd.notna(row["prev_bar_rvol"]) and row["prev_bar_rvol"] >= cfg.prev_bar_min_rvol, row["prev_bar_rvol"], f">={cfg.prev_bar_min_rvol}")
            add_chk("vol_accel_ratio", pd.notna(row["vol_accel_ratio"]) and row["vol_accel_ratio"] >= cfg.min_vol_accel_ratio, row["vol_accel_ratio"], f">={cfg.min_vol_accel_ratio}")
            add_chk("close_gt_prev_high", pd.notna(row["prev_bar_high"]) and row["close"] > row["prev_bar_high"], row["close"] - row["prev_bar_high"] if pd.notna(row["prev_bar_high"]) else np.nan, ">0")
        if cfg.max_prior_vol_ratio is not None:
            eff_dry = np.fmin(row["prior_vol_dry_ratio"], row["prior_vol_dry_ratio_3d"]) if cfg.dry_ratio_mode == "min_3d_5d" else row["prior_vol_dry_ratio"]
            add_chk("dry_ratio", pd.notna(eff_dry) and eff_dry <= cfg.max_prior_vol_ratio, eff_dry, f"<={cfg.max_prior_vol_ratio:.2f} ({cfg.dry_ratio_mode})")
        if cfg.min_bar_vol_pct_of_recent_daily is not None:
            add_chk("bar_vol_pct_of_5d_daily", pd.notna(row["bar_vol_pct_of_recent_daily"]) and row["bar_vol_pct_of_recent_daily"] >= cfg.min_bar_vol_pct_of_recent_daily, row["bar_vol_pct_of_recent_daily"], f">={cfg.min_bar_vol_pct_of_recent_daily:.2f}")
        if cfg.max_avg_daily_turnover_cr is not None:
            add_chk("avg_daily_turnover_cr", pd.notna(row["avg_daily_turnover_cr"]) and row["avg_daily_turnover_cr"] <= cfg.max_avg_daily_turnover_cr, row["avg_daily_turnover_cr"], f"<={cfg.max_avg_daily_turnover_cr:.1f}Cr")
        if cfg.min_avg_daily_turnover_cr is not None:
            add_chk("min_avg_daily_turnover_cr", pd.notna(row["avg_daily_turnover_cr"]) and row["avg_daily_turnover_cr"] >= cfg.min_avg_daily_turnover_cr, row["avg_daily_turnover_cr"], f">={cfg.min_avg_daily_turnover_cr:.2f}Cr")
        if cfg.max_day_gain_from_prev_close_pct is not None:
            dg = row.get("day_gain_from_prev_close_pct", np.nan)
            add_chk("max_day_gain_pct", pd.isna(dg) or dg <= cfg.max_day_gain_from_prev_close_pct, dg, f"<={cfg.max_day_gain_from_prev_close_pct:.2f}")
        if cfg.min_prev_day_range_pct is not None:
            add_chk("prev_day_range_pct", pd.notna(row["prev_day_range_pct"]) and row["prev_day_range_pct"] >= cfg.min_prev_day_range_pct, row["prev_day_range_pct"], f">={cfg.min_prev_day_range_pct:.4f}")
        if cfg.min_prior_10d_return_pct is not None:
            p10 = row["prior_10d_return_pct"]
            add_chk("prior_10d_return_pct", pd.isna(p10) or p10 >= cfg.min_prior_10d_return_pct, p10, f">={cfg.min_prior_10d_return_pct:.4f}")
        slot = str(row["clock_slot"])
        time_ok = (not cfg.entry_start_time or slot >= cfg.entry_start_time) and (not cfg.entry_end_time or slot <= cfg.entry_end_time)
        if cfg.skip_lunch_window:
            time_ok = time_ok and not ("12:30" <= slot < "13:30")
        add_chk("time_window", time_ok, slot, f"{cfg.entry_start_time}-{cfg.entry_end_time} (no 12:30-13:30)")

        failed = [k for k, v in checks.items() if not v["ok"]]
        return {"track": label, "passed": len(failed) == 0, "failed_filters": failed, "checks": checks}

    day_df = feat[feat["session"].astype(str) == target_sess].copy()
    win_df = day_df[(day_df["clock_slot"] >= start_slot) & (day_df["clock_slot"] <= end_slot)]

    daily_ctx = (
        feat.groupby("session", sort=False)
        .agg(
            bars=("volume", "count"),
            vol=("volume", "sum"),
            turn_cr=("turnover", lambda s: float(s.sum()) / 1e7),
            hi=("high", "max"),
            lo=("low", "min"),
            cl=("close", "last"),
            dry5=("prior_vol_dry_ratio", "first"),
            dry3=("prior_vol_dry_ratio_3d", "first"),
            pdr=("prev_day_range_pct", "first"),
            ret10=("prior_10d_return_pct", "first"),
            adt_cr=("avg_daily_turnover_cr", "first"),
        )
        .tail(15)
        .reset_index()
    )

    bars_audit = []
    for idx, row in win_df.iterrows():
        bars_audit.append({
            "timestamp": str(row["timestamp"]),
            "slot": str(row["clock_slot"]),
            "O": _fval(row["open"]),
            "H": _fval(row["high"]),
            "L": _fval(row["low"]),
            "C": _fval(row["close"]),
            "V": _fval(row["volume"]),
            "turn_L": _fval(row["turnover"] / 1e5),
            "rvol": _fval(row["rvol"]),
            "vwap": _fval(row["vwap"]),
            "ema9": _fval(row["ema9"]),
            "ema15": _fval(row["ema15"]),
            "core_qualify": bool(core_pass.loc[idx]),
            "early_qualify": bool(early_pass.loc[idx]),
            "bar1_qualify": bool(bar1_pass.loc[idx]),
            "core_audit": _audit_row(row, base, "core_confirm_high"),
            "early_audit": _audit_row(row, early, "early_2bar_close"),
            "bar1_audit": _audit_row(row, bar1, "bar1_ignition"),
        })

    out = {
        "symbol": sym,
        "in_nse_all": in_nse_all,
        "nse_source": nse_source,
        "in_intraday_universe": in_intraday_universe,
        "intraday_source": intraday_source,
        "intraday_meta": intraday_meta,
        "rows_loaded": int(len(feat)),
        "sessions_count": len(sessions),
        "first_session": sessions[0],
        "last_session": sessions[-1],
        "requested_session": session_date,
        "audited_session": target_sess,
        "requested_session_present": bool(session_date in sessions) if session_date else True,
        "daily_tail": [
            {k: (str(v) if k == "session" else _fval(v)) for k, v in r.items()}
            for r in daily_ctx.to_dict(orient="records")
        ],
        "bars": bars_audit,
    }
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(out, indent=2))
    return out


def run_monster_override_sweep(
    bars: pd.DataFrame,
    out_json: str | Path,
) -> dict:
    """Full-NSE backtest sweep evaluating News/Monster Reversal Override (dry_ratio > 0.65x) & Bar-1 Ignition."""

    import math

    base = StrategyConfig()
    feat = add_features(bars, base)
    groups = [
        (sym, tf, g.reset_index(drop=True))
        for (sym, tf), g in feat.groupby(["symbol", "timeframe"], sort=False)
    ]

    variants: list[tuple[str, str, StrategyConfig]] = [
        ("V00_baseline", "Current production Dual-Track (dry <= 0.65x)", base),
        (
            "V01_both_rvol25_turn3cr",
            "Both tracks: override dry when RVOL>=25x & Turn>=₹3Cr",
            replace(base, dry_override_min_rvol=25.0, dry_override_min_turnover=30_000_000.0),
        ),
        (
            "V02_both_rvol35_turn5cr",
            "Both tracks: override dry when RVOL>=35x & Turn>=₹5Cr",
            replace(base, dry_override_min_rvol=35.0, dry_override_min_turnover=50_000_000.0),
        ),
        (
            "V03_both_rvol35_turn10cr",
            "Both tracks: override dry when RVOL>=35x & Turn>=₹10Cr",
            replace(base, dry_override_min_rvol=35.0, dry_override_min_turnover=100_000_000.0),
        ),
        (
            "V04_both_rvol50_turn10cr",
            "Both tracks: override dry when RVOL>=50x & Turn>=₹10Cr",
            replace(base, dry_override_min_rvol=50.0, dry_override_min_turnover=100_000_000.0),
        ),
        (
            "V05_early_rvol25_turn3cr",
            "Track A (Early 2-Bar coil<=0.7%) ONLY: RVOL>=25x & Turn>=₹3Cr",
            replace(base, dry_override_min_rvol=25.0, dry_override_min_turnover=30_000_000.0, dry_override_early_only=True),
        ),
        (
            "V06_early_rvol35_turn5cr",
            "Track A (Early 2-Bar coil<=0.7%) ONLY: RVOL>=35x & Turn>=₹5Cr (JBMA 10:35 spec)",
            replace(base, dry_override_min_rvol=35.0, dry_override_min_turnover=50_000_000.0, dry_override_early_only=True),
        ),
        (
            "V07_early_rvol35_turn10cr",
            "Track A (Early 2-Bar coil<=0.7%) ONLY: RVOL>=35x & Turn>=₹10Cr",
            replace(base, dry_override_min_rvol=35.0, dry_override_min_turnover=100_000_000.0, dry_override_early_only=True),
        ),
        (
            "V08_early_rvol40_turn10cr",
            "Track A (Early 2-Bar coil<=0.7%) ONLY: RVOL>=40x & Turn>=₹10Cr",
            replace(base, dry_override_min_rvol=40.0, dry_override_min_turnover=100_000_000.0, dry_override_early_only=True),
        ),
        (
            "V09_early_rvol35_turn5cr_dry2x",
            "Track A ONLY: RVOL>=35x & Turn>=₹5Cr & dry<=2.0x",
            replace(base, dry_override_min_rvol=35.0, dry_override_min_turnover=50_000_000.0, dry_override_max_ratio=2.0, dry_override_early_only=True),
        ),
        (
            "V10_early_rvol35_turn5cr_am",
            "Track A ONLY (morning <=12:30 IST): RVOL>=35x & Turn>=₹5Cr",
            replace(base, dry_override_min_rvol=35.0, dry_override_min_turnover=50_000_000.0, dry_override_early_only=True, dry_override_end_time="12:30"),
        ),
        (
            "V11_no_dry_filter_ablation",
            "Ablation: disable dry_ratio filter completely",
            replace(base, max_prior_vol_ratio=None),
        ),
        (
            "V12_bar1_ignition_dry65",
            "Baseline + Bar-1 Ignition (dry<=0.65x)",
            replace(base, enable_bar1_ignition=True),
        ),
        (
            "V13_bar1_plus_early_rvol35_5cr",
            "Bar-1 Ignition + Track A Monster Override (RVOL>=35x & Turn>=₹5Cr)",
            replace(base, enable_bar1_ignition=True, dry_override_min_rvol=35.0, dry_override_min_turnover=50_000_000.0, dry_override_early_only=True),
        ),
    ]

    base_keys: set[str] | None = None
    results: list[dict] = []

    for name, desc, cfg in variants:
        tr, m = run_backtest(bars, cfg, precomputed_groups=groups)
        keys: set[str] = set()
        rows_by_key: dict[str, dict] = {}
        if len(tr):
            for _, row in tr.iterrows():
                k = f"{row['symbol']}@{str(row['signal_time'])[:16]}"
                keys.add(k)
                rows_by_key[k] = {
                    "symbol": str(row["symbol"]),
                    "signal_time": str(row["signal_time"])[:16],
                    "track": str(row["signal_track"]),
                    "entry_price": round(float(row["entry_price"]), 2),
                    "exit_price": round(float(row["exit_price"]), 2),
                    "exit_reason": str(row["exit_reason"]),
                    "tp1_hit": bool(row["tp1_hit"]),
                    "net_return_pct": round(float(row["net_return"]) * 100.0, 2),
                    "net_r": round(float(row["net_r"]), 2),
                    "mfe_pct": round(float(row["mfe_pct"]) * 100.0, 2),
                    "mae_pct": round(float(row["mae_pct"]) * 100.0, 2),
                    "rvol": round(float(row["rvol"]), 1),
                    "dry_ratio": None if pd.isna(row["prior_vol_dry_ratio"]) else round(float(row["prior_vol_dry_ratio"]), 2),
                }

        if base_keys is None:
            base_keys = keys
            added_details = []
            removed_keys = []
        else:
            added_details = [rows_by_key[k] for k in sorted(keys - base_keys)]
            removed_keys = sorted(base_keys - keys)

        added_wins = sum(1 for x in added_details if x["net_return_pct"] > 0)
        added_losses = sum(1 for x in added_details if x["net_return_pct"] < 0)
        added_tp1 = sum(1 for x in added_details if x["tp1_hit"])
        added_net_pct = round(sum(x["net_return_pct"] for x in added_details), 2)
        added_net_r = round(sum(x["net_r"] for x in added_details), 2)

        pf = m["profit_factor"]
        results.append({
            "name": name,
            "desc": desc,
            "trades": int(m["trades"]),
            "wins": int(m["wins"]),
            "losses": int(m["losses"]),
            "win_rate_pct": round(float(m["win_rate"]) * 100.0, 2),
            "tp1_rate_pct": round(float(m["tp1_hit_rate"]) * 100.0, 2),
            "profit_factor": None if (pf is None or not math.isfinite(pf)) else round(float(pf), 2),
            "pf_is_inf": bool(pf is not None and math.isinf(pf)),
            "total_net_pct": round(float(m["total_net_return"]) * 100.0, 2),
            "compounded_net_pct": None if m["compounded_net_return"] is None else round(float(m["compounded_net_return"]) * 100.0, 2),
            "avg_net_r": round(float(m["avg_net_r"]), 3),
            "total_net_r": round(float(m["avg_net_r"]) * int(m["trades"]), 2),
            "max_dd_pct": round(float(m["max_drawdown"]) * 100.0, 2),
            "stop_exits": int(m["stop_exits"]),
            "added_count": len(added_details),
            "added_wins": added_wins,
            "added_losses": added_losses,
            "added_tp1": added_tp1,
            "added_net_pct": added_net_pct,
            "added_net_r": added_net_r,
            "removed_vs_base": removed_keys,
            "added_trades": added_details,
        })

    out = {"symbols_evaluated": len(groups), "variants": results}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(out, indent=2))
    return out


def run_extension_study(
    bars: pd.DataFrame,
    out_json: str | Path,
) -> dict:
    """Empirical backtest testing whether oversized / over-extended entry candles fail to continue."""

    import math

    from .config import build_early_escalation_config

    base = StrategyConfig()
    feat = add_features(bars, base)
    groups = [
        (sym, tf, g.reset_index(drop=True))
        for (sym, tf), g in feat.groupby(["symbol", "timeframe"], sort=False)
    ]

    # Map (symbol, signal_time_str) -> exact entry-bar microstructure features
    feat_lookup: dict[tuple[str, str], dict] = {}
    for sym, _tf, g in groups:
        for _, r in g.iterrows():
            ts_k = str(r["timestamp"])[:19]
            op = float(r["open"])
            hi = float(r["high"])
            lo = float(r["low"])
            cl = float(r["close"])
            vw = float(r["vwap"]) if pd.notna(r["vwap"]) else 0.0
            body_pct = ((cl - op) / op * 100.0) if op > 0 else 0.0
            range_pct = ((hi - lo) / lo * 100.0) if lo > 0 else 0.0
            vwap_ext_pct = ((cl - vw) / vw * 100.0) if vw > 0 else 0.0
            feat_lookup[(str(sym), ts_k)] = {
                "body_pct": round(body_pct, 2),
                "range_pct": round(range_pct, 2),
                "vwap_ext_pct": round(vwap_ext_pct, 2),
                "atr_mult": None if pd.isna(r.get("atr_mult")) else round(float(r["atr_mult"]), 2),
                "body_to_range": None if pd.isna(r.get("body_to_range")) else round(float(r["body_to_range"]), 2),
                "turnover_cr": round(float(r["turnover"]) / 1e7, 2) if pd.notna(r.get("turnover")) else 0.0,
            }

    def _enrich_trades(tr: pd.DataFrame) -> list[dict]:
        out_rows: list[dict] = []
        if len(tr) == 0:
            return out_rows
        for _, r in tr.iterrows():
            sym = str(r["symbol"])
            ts_k = str(r["signal_time"])[:19]
            fx = feat_lookup.get((sym, ts_k), {})
            ep = float(r["entry_price"])
            rsp = float(r["raw_stop_price"])
            vw = float(r["vwap"])
            raw_risk_pct = round(((ep - rsp) / ep * 100.0) if ep > 0 else 0.0, 2)
            entry_vwap_ext = round(((ep - vw) / vw * 100.0) if vw > 0 else 0.0, 2)
            out_rows.append({
                "symbol": sym,
                "signal_time": ts_k[:16],
                "track": str(r["signal_track"]),
                "entry_price": round(ep, 2),
                "exit_price": round(float(r["exit_price"]), 2),
                "exit_reason": str(r["exit_reason"]),
                "tp1_hit": bool(r["tp1_hit"]),
                "net_return_pct": round(float(r["net_return"]) * 100.0, 2),
                "net_r": round(float(r["net_r"]), 2),
                "mfe_pct": round(float(r["mfe_pct"]) * 100.0, 2),
                "mae_pct": round(float(r["mae_pct"]) * 100.0, 2),
                "rvol": round(float(r["rvol"]), 1),
                "dry_ratio": None if pd.isna(r["prior_vol_dry_ratio"]) else round(float(r["prior_vol_dry_ratio"]), 2),
                "raw_risk_pct": raw_risk_pct,
                "entry_vwap_ext_pct": entry_vwap_ext,
                "body_pct": fx.get("body_pct"),
                "range_pct": fx.get("range_pct"),
                "atr_mult": fx.get("atr_mult"),
                "turnover_cr": fx.get("turnover_cr"),
                "sl_capped": bool(r["sl_capped"]),
            })
        return out_rows

    def _bucket_stats(rows: list[dict], field: str, edges: list[tuple[str, float, float]]) -> list[dict]:
        buckets = []
        for label, lo_v, hi_v in edges:
            sub = [x for x in rows if x.get(field) is not None and lo_v <= float(x[field]) < hi_v]
            n = len(sub)
            if n == 0:
                buckets.append({"bucket": label, "trades": 0})
                continue
            wins = sum(1 for x in sub if x["net_return_pct"] > 0)
            losses = sum(1 for x in sub if x["net_return_pct"] < 0)
            tp1s = sum(1 for x in sub if x["tp1_hit"])
            stops = sum(1 for x in sub if x["exit_reason"] == "stop")
            cont_3pct = sum(1 for x in sub if x["mfe_pct"] >= 3.0)
            cont_5pct = sum(1 for x in sub if x["mfe_pct"] >= 5.0)
            buckets.append({
                "bucket": label,
                "trades": n,
                "wins": wins,
                "losses": losses,
                "win_rate_pct": round(wins / n * 100.0, 1),
                "tp1_rate_pct": round(tp1s / n * 100.0, 1),
                "stop_rate_pct": round(stops / n * 100.0, 1),
                "cont_ge3pct_rate": round(cont_3pct / n * 100.0, 1),
                "cont_ge5pct_rate": round(cont_5pct / n * 100.0, 1),
                "avg_mfe_pct": round(sum(x["mfe_pct"] for x in sub) / n, 2),
                "avg_mae_pct": round(sum(x["mae_pct"] for x in sub) / n, 2),
                "avg_net_pct": round(sum(x["net_return_pct"] for x in sub) / n, 2),
                "total_net_pct": round(sum(x["net_return_pct"] for x in sub), 2),
                "avg_net_r": round(sum(x["net_r"] for x in sub) / n, 2),
            })
        return buckets

    def _run_pool(pool_cfgs: list[StrategyConfig]) -> list[dict]:
        seen: set[tuple[str, str]] = set()
        merged: list[dict] = []
        for cfg in pool_cfgs:
            tr, _ = run_backtest(bars, cfg, precomputed_groups=groups)
            for row in _enrich_trades(tr):
                k = (row["symbol"], row["signal_time"][:10])
                if k not in seen:
                    seen.add(k)
                    merged.append(row)
        return sorted(merged, key=lambda x: (x["signal_time"], x["symbol"]))

    # Pool 1: Uncapped Coiled Dual-Track (exact strategy filters, ONLY upper candle-size / VWAP-ext caps removed)
    core_uncapped = replace(
        base,
        enable_early_escalation_track=False,
        max_risk_pct=0.25,
        max_vwap_ext_pct=None,
        max_body_pct=None,
        max_candle_range_pct=None,
        enforce_entry_risk_cap=False,
        max_trades_per_day=0,
    )
    early_uncapped = replace(
        build_early_escalation_config(base),
        max_risk_pct=0.25,
        max_vwap_ext_pct=None,
        max_body_pct=None,
        max_candle_range_pct=None,
        enforce_entry_risk_cap=False,
        max_trades_per_day=0,
    )
    coiled_pool = _run_pool([early_uncapped, core_uncapped])

    # Pool 2: Broad High-Volume NSE Breakout Pool (RVOL>=15x, Turn>=₹50L, Body>=1.5%, B/R>=50%, ClosePos>=0.70,
    # Day High + 12b break, Above VWAP/EMA9/15, NO dry cap, NO upper candle-size/VWAP cap) -> large statistical N!
    broad_cfg = replace(
        base,
        enable_early_escalation_track=False,
        entry_mode="close",
        rvol_threshold=15.0,
        min_turnover=5_000_000.0,
        max_prior_vol_ratio=None,
        min_prior_10d_return_pct=None,
        min_prev_day_range_pct=None,
        max_coil_spread_pct=None,
        min_atr_mult=3.0,
        min_body_pct=0.015,
        min_body_to_range=0.50,
        min_close_pos=0.70,
        breakout_buffer_pct=0.005,
        session_high_buffer_pct=0.005,
        min_risk_pct=0.008,
        max_risk_pct=0.25,
        max_vwap_ext_pct=None,
        max_body_pct=None,
        max_candle_range_pct=None,
        enforce_entry_risk_cap=False,
        max_trades_per_day=0,
    )
    broad_pool = _run_pool([broad_cfg])

    body_edges = [("1.5-2.5%", 1.5, 2.5), ("2.5-3.5%", 2.5, 3.5), ("3.5-4.5%", 3.5, 4.5), ("4.5-6.0%", 4.5, 6.0), (">=6.0%", 6.0, 999.0)]
    range_edges = [("<2.5%", 0.0, 2.5), ("2.5-3.5%", 2.5, 3.5), ("3.5-4.5%", 3.5, 4.5), ("4.5-6.0%", 4.5, 6.0), (">=6.0%", 6.0, 999.0)]
    risk_edges = [("<2.0%", 0.0, 2.0), ("2.0-2.5%", 2.0, 2.5), ("2.5-3.2%", 2.5, 3.2), ("3.2-4.5%", 3.2, 4.5), (">=4.5%", 4.5, 999.0)]
    vwap_edges = [("<1.5%", -99.0, 1.5), ("1.5-2.5%", 1.5, 2.5), ("2.5-3.5%", 2.5, 3.5), ("3.5-5.0%", 3.5, 5.0), (">=5.0%", 5.0, 999.0)]
    atr_edges = [("<5x", 0.0, 5.0), ("5-8x", 5.0, 8.0), ("8-12x", 8.0, 12.0), ("12-20x", 12.0, 20.0), (">=20x", 20.0, 9999.0)]

    # Production V00 Sensitivity Sweep (max_body_pct & cap variations)
    v00_variants: list[tuple[str, str, StrategyConfig]] = [
        ("E00_v00_current", "Current V00 Dual-Track (max_candle_range<=5.0%; Core risk<=3.2%/VWAP<=3.5%, Early risk<=4.5%/VWAP<=6.5%)", base),
        ("E01_max_body_2_5", "V00 + max_body_pct <= 2.5%", replace(base, max_body_pct=0.025)),
        ("E02_max_body_3_0", "V00 + max_body_pct <= 3.0%", replace(base, max_body_pct=0.030)),
        ("E03_max_body_3_5", "V00 + max_body_pct <= 3.5%", replace(base, max_body_pct=0.035)),
        ("E04_max_body_4_0", "V00 + max_body_pct <= 4.0%", replace(base, max_body_pct=0.040)),
        ("E05_max_body_4_5", "V00 + max_body_pct <= 4.5%", replace(base, max_body_pct=0.045)),
        ("E06_core_risk_2_5", "V00 + Core max_risk <= 2.5% (no SL-capped Core bars)", replace(base, max_risk_pct=0.025)),
        ("E07_core_vwap_2_5", "V00 + Core max_vwap_ext <= 2.5%", replace(base, max_vwap_ext_pct=0.025)),
        ("E08_no_range_cap", "V00 without max_candle_range_pct cap (allows >=6% blowoffs like FINEORG)", replace(base, max_candle_range_pct=None)),
    ]
    v00_sweep: list[dict] = []
    base_keys: set[str] | None = None
    for name, desc, cfg in v00_variants:
        tr, m = run_backtest(bars, cfg, precomputed_groups=groups)
        enriched = _enrich_trades(tr)
        keys = {f"{x['symbol']}@{x['signal_time']}" for x in enriched}
        if base_keys is None:
            base_keys = keys
            removed = []
            added = []
        else:
            removed = sorted(base_keys - keys)
            added = sorted(keys - base_keys)
        pf = m["profit_factor"]
        v00_sweep.append({
            "name": name,
            "desc": desc,
            "trades": int(m["trades"]),
            "wins": int(m["wins"]),
            "losses": int(m["losses"]),
            "win_rate_pct": round(float(m["win_rate"]) * 100.0, 2),
            "tp1_rate_pct": round(float(m["tp1_hit_rate"]) * 100.0, 2),
            "profit_factor": None if (pf is None or not math.isfinite(pf)) else round(float(pf), 2),
            "pf_is_inf": bool(pf is not None and math.isinf(pf)),
            "total_net_pct": round(float(m["total_net_return"]) * 100.0, 2),
            "avg_net_r": round(float(m["avg_net_r"]), 3),
            "max_dd_pct": round(float(m["max_drawdown"]) * 100.0, 2),
            "removed_vs_v00": removed,
            "added_vs_v00": added,
        })

    # Also audit FINEORG on latest available session (2026-12-24) 13:30-14:30 IST
    fineorg_diag = diagnose_symbol_session(
        bars,
        symbol="FINEORG",
        session_date="2026-12-24",
        start_slot="13:30",
        end_slot="14:30",
        out_json=None,
    )

    out = {
        "symbols_evaluated": len(groups),
        "coiled_uncapped_pool": {
            "total_trades": len(coiled_pool),
            "by_body_pct": _bucket_stats(coiled_pool, "body_pct", body_edges),
            "by_range_pct": _bucket_stats(coiled_pool, "range_pct", range_edges),
            "by_raw_risk_pct": _bucket_stats(coiled_pool, "raw_risk_pct", risk_edges),
            "by_vwap_ext_pct": _bucket_stats(coiled_pool, "entry_vwap_ext_pct", vwap_edges),
            "by_atr_mult": _bucket_stats(coiled_pool, "atr_mult", atr_edges),
            "giant_candles_ge4_5pct_range_or_ge3_5pct_vwap": [
                x for x in coiled_pool if (x["range_pct"] or 0) >= 4.5 or (x["entry_vwap_ext_pct"] or 0) >= 3.5
            ],
            "all_trades": coiled_pool,
        },
        "broad_breakout_pool": {
            "total_trades": len(broad_pool),
            "by_body_pct": _bucket_stats(broad_pool, "body_pct", body_edges),
            "by_range_pct": _bucket_stats(broad_pool, "range_pct", range_edges),
            "by_raw_risk_pct": _bucket_stats(broad_pool, "raw_risk_pct", risk_edges),
            "by_vwap_ext_pct": _bucket_stats(broad_pool, "entry_vwap_ext_pct", vwap_edges),
            "by_atr_mult": _bucket_stats(broad_pool, "atr_mult", atr_edges),
            "giant_candles_ge6pct_range": [x for x in broad_pool if (x["range_pct"] or 0) >= 6.0][:25],
        },
        "v00_sensitivity_sweep": v00_sweep,
        "fineorg_audit": {
            "audited_session": fineorg_diag.get("audited_session"),
            "in_intraday_universe": fineorg_diag.get("in_intraday_universe"),
            "daily_tail": (fineorg_diag.get("daily_tail") or [])[-5:],
            "bars": [
                {
                    "slot": b["slot"],
                    "O": b["O"],
                    "H": b["H"],
                    "L": b["L"],
                    "C": b["C"],
                    "V": b["V"],
                    "turn_L": b["turn_L"],
                    "rvol": b["rvol"],
                    "vwap": b["vwap"],
                    "core_qualify": b["core_qualify"],
                    "early_qualify": b["early_qualify"],
                    "core_failed": b["core_audit"]["failed_filters"],
                    "early_failed": b["early_audit"]["failed_filters"],
                }
                for b in (fineorg_diag.get("bars") or [])
            ],
        },
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(out, indent=2))
    return out


def run_pullback_reclaim_study(bars: pd.DataFrame, out_json: str | Path) -> dict:
    """Full-NSE no-lookahead backtest of Intraday Impulse -> Pullback (Fib/EMA/VWAP) -> Next-Candle Reclaim.

    Tests 22 systematic variants across 3 impulse pools:
      - Broad NSE massive-volume impulses (large statistical N)
      - Coiled quiet-base impulses (V00 dry<=0.65x universe)
      - Giant/overextended impulses (>=4.5% range, e.g. FINEORG 6.3% blocked from direct chasing)
    Plus exact bar-by-bar Fib/EMA/VWAP pullback audit of FINEORG (2026-12-24 13:45-15:15 IST).
    """
    import math
    from .indicators import MULTIDAY_TIMEFRAMES

    base = StrategyConfig()
    df_all = prepare_bars(bars)
    if len(df_all) == 0:
        out = {"symbols_evaluated": 0, "variants": [], "fineorg_pullback_audit": {}}
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(out, indent=2))
        return out

    # Precompute features & pre-extract ONLY candidate sessions with at least one superset impulse bar (50x speedup)
    symbols_evaluated = 0
    cand_sessions: list[dict] = []
    fineorg_df: pd.DataFrame | None = None
    for (sym, tf), raw_grp in df_all.groupby(["symbol", "timeframe"], sort=False):
        if len(raw_grp) < 30 or str(tf).lower() in MULTIDAY_TIMEFRAMES:
            continue
        feat = add_features(raw_grp, base)
        symbols_evaluated += 1
        if str(sym) == "FINEORG":
            fineorg_df = feat
        has_md = int(feat["session"].nunique()) >= 6
        imp_mask = (
            feat["rvol"].notna()
            & (feat["rvol"] >= 15.0)
            & (feat["turnover"] >= 5_000_000.0)
            & (feat["body_pct"] >= 0.015)
            & (feat["close"] >= 20.0)
            & feat["above_all3"]
        )
        if not bool(imp_mask.any()):
            continue
        hit_sessions = set(feat.loc[imp_mask, "session"].unique())
        sub_feat = feat[feat["session"].isin(hit_sessions)]
        for sess, sdf in sub_feat.groupby("session", sort=False):
            if len(sdf) < 15:
                continue
            slots = sdf["clock_slot"].astype(str).to_numpy()
            eod_candidates = np.where(slots <= "15:10")[0]
            if len(eod_candidates) == 0:
                continue
            cand_sessions.append({
                "sym": str(sym),
                "sess": str(sess),
                "has_md": has_md,
                "eod_idx": int(eod_candidates[-1]),
                "opens": sdf["open"].to_numpy(dtype=float),
                "highs": sdf["high"].to_numpy(dtype=float),
                "lows": sdf["low"].to_numpy(dtype=float),
                "closes": sdf["close"].to_numpy(dtype=float),
                "vols": sdf["volume"].to_numpy(dtype=float),
                "turns": sdf["turnover"].to_numpy(dtype=float),
                "rvols": sdf["rvol"].to_numpy(dtype=float),
                "vwaps": sdf["vwap"].to_numpy(dtype=float),
                "ema9s": sdf["ema9"].to_numpy(dtype=float),
                "ema15s": sdf["ema15"].to_numpy(dtype=float),
                "ema20s": sdf["ema20"].to_numpy(dtype=float),
                "body_pcts": sdf["body_pct"].to_numpy(dtype=float),
                "crng_pcts": sdf["candle_range_pct"].to_numpy(dtype=float),
                "pr_hi": sdf["prior_range_high"].to_numpy(dtype=float),
                "sh_hi": sdf["prior_session_high_ex_open"].to_numpy(dtype=float),
                "sh_full": sdf["prior_session_high"].to_numpy(dtype=float),
                "dry5": sdf["prior_vol_dry_ratio"].to_numpy(dtype=float),
                "dry3": sdf["prior_vol_dry_ratio_3d"].to_numpy(dtype=float),
                "pdr": sdf["prev_day_range_pct"].to_numpy(dtype=float),
                "adt": sdf["avg_daily_turnover_cr"].to_numpy(dtype=float),
                "dg": sdf["day_gain_from_prev_close_pct"].to_numpy(dtype=float),
                "slots": slots,
                "times": sdf["timestamp"].to_numpy(),
            })

    def _simulate_variant(
        name: str,
        desc: str,
        *,
        # Impulse definition
        imp_min_rvol: float = 15.0,
        imp_min_turnover: float = 5_000_000.0,
        imp_min_body_pct: float = 0.015,
        imp_min_range_pct: float | None = None,
        imp_max_dry_ratio: float | None = None,
        imp_min_pdr_pct: float | None = None,
        imp_start_time: str = "09:30",
        imp_end_time: str = "14:00",
        # Pullback support zone
        zone: str = "fib_ema",  # 'ema9', 'ema15', 'vwap', 'fib38_62', 'fib_ema', 'ema9_or_15'
        fib_min: float = 0.30,
        fib_max: float = 0.65,
        max_pb_bars: int = 18,
        max_pb_vol_ratio: float | None = None,  # avg pullback vol <= ratio * impulse vol
        require_hold_above_vwap: bool = True,
        # Reclaim trigger
        reclaim_mode: str = "green_above_ema9",  # 'green_above_ema9', 'green_after_dip', 'green_prev_high', 'confirm_high'
        min_reclaim_close_pos: float = 0.55,
        require_reclaim_vol_expand: bool = False,
        entry_end_time: str = "14:40",
        # Stop-loss & target management
        sl_buffer_pct: float = 0.0012,
        min_risk_pct: float = 0.0045,
        max_risk_pct: float = 0.025,
        exit_style: str = "tp1_2r_ema9",  # 'tp1_2r_ema9', 'tp1_2r_no_be', 'fixed_2r', 'fixed_3r', 'swing_high', 'swing_high_half_trail'
        be_trigger_r: float | None = 1.0,
        momentum_timeout_bars: int | None = 14,
        max_trades_per_day: int = 3,
        cost_bps: float = 20.0,
    ) -> tuple[dict, list[dict]]:
        cost_frac = cost_bps / 10_000.0
        raw_trades: list[dict] = []

        for cs in cand_sessions:
            sym = cs["sym"]
            sess = cs["sess"]
            has_md = cs["has_md"]
            eod_idx = cs["eod_idx"]
            opens = cs["opens"]
            highs = cs["highs"]
            lows = cs["lows"]
            closes = cs["closes"]
            vols = cs["vols"]
            turns = cs["turns"]
            rvols = cs["rvols"]
            vwaps = cs["vwaps"]
            ema9s = cs["ema9s"]
            ema15s = cs["ema15s"]
            ema20s = cs["ema20s"]
            body_pcts = cs["body_pcts"]
            crng_pcts = cs["crng_pcts"]
            pr_hi = cs["pr_hi"]
            sh_hi = cs["sh_hi"]
            sh_full = cs["sh_full"]
            dry5 = cs["dry5"]
            dry3 = cs["dry3"]
            pdr = cs["pdr"]
            adt = cs["adt"]
            dg = cs["dg"]
            slots = cs["slots"]
            times = cs["times"]

            if True:
                traded_today = False
                i = 1
                while i < eod_idx - 3 and not traded_today:
                    slot_i = slots[i]
                    if slot_i < imp_start_time or slot_i > imp_end_time:
                        i += 1
                        continue
                    # Liquidity & safety guards (match V00 universe rules)
                    if closes[i] < 20.0:
                        i += 1
                        continue
                    if has_md and np.isfinite(adt[i]) and adt[i] < 0.50:
                        i += 1
                        continue
                    if np.isfinite(dg[i]) and dg[i] > 0.14:
                        i += 1
                        continue
                    if imp_max_dry_ratio is not None and has_md:
                        eff_d = np.fmin(dry5[i], dry3[i])
                        if not np.isfinite(eff_d) or eff_d > imp_max_dry_ratio:
                            i += 1
                            continue
                    if imp_min_pdr_pct is not None and has_md:
                        if not np.isfinite(pdr[i]) or pdr[i] < imp_min_pdr_pct:
                            i += 1
                            continue

                    # Impulse candle check (strictly at bar i close)
                    sh_ref = sh_hi[i] if np.isfinite(sh_hi[i]) else sh_full[i]
                    is_imp = (
                        np.isfinite(rvols[i])
                        and rvols[i] >= imp_min_rvol
                        and turns[i] >= imp_min_turnover
                        and body_pcts[i] >= imp_min_body_pct
                        and np.isfinite(pr_hi[i])
                        and closes[i] > pr_hi[i]
                        and np.isfinite(sh_ref)
                        and closes[i] > sh_ref
                        and closes[i] > vwaps[i]
                        and closes[i] > ema9s[i]
                        and closes[i] > ema15s[i]
                        and ema9s[i] >= ema20s[i]
                    )
                    if is_imp and imp_min_range_pct is not None:
                        is_imp = np.isfinite(crng_pcts[i]) and crng_pcts[i] >= imp_min_range_pct

                    if not is_imp:
                        i += 1
                        continue

                    # Valid institutional impulse detected at bar i!
                    imp_base_low = float(min(lows[max(0, i - 1)], lows[i]))
                    imp_vol = float(vols[i])
                    imp_range_pct = float(crng_pcts[i]) * 100.0
                    swing_high = float(highs[i])
                    peak_idx = i
                    dip_seen = False
                    dip_idx = -1
                    pb_low = float("inf")
                    pb_vols: list[float] = []
                    dip_retrace_pct = 0.0

                    max_k = min(eod_idx - 1, i + max_pb_bars)
                    k = i + 1
                    while k <= max_k and not traded_today:
                        if slots[k] > entry_end_time:
                            break

                        # While still running up before any dip, update running swing high (strictly <= k)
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

                        # Hard invalidation: impulse failed completely
                        if closes[k] < imp_base_low:
                            break
                        cur_retrace_low = (swing_high - lows[k]) / imp_leg
                        cur_retrace_close = (swing_high - closes[k]) / imp_leg
                        if cur_retrace_low > max(0.786, fib_max + 0.10) or cur_retrace_close > max(0.68, fib_max + 0.05):
                            break

                        # Track pullback stats after peak_idx
                        if k > peak_idx:
                            pb_vols.append(float(vols[k]))
                            if lows[k] < pb_low:
                                pb_low = float(lows[k])

                        # Support zone check at bar k
                        e9 = ema9s[k]
                        e15 = ema15s[k]
                        vw = vwaps[k]
                        in_zone = False
                        if zone == "ema9":
                            in_zone = lows[k] <= e9 * 1.003 and closes[k] >= e15 * 0.992
                        elif zone == "ema15":
                            in_zone = lows[k] <= e15 * 1.004 and closes[k] >= vw * 0.992
                        elif zone == "vwap":
                            in_zone = lows[k] <= vw * 1.005 and closes[k] >= vw * 0.992
                        elif zone == "fib38_62":
                            in_zone = (fib_min <= cur_retrace_low <= fib_max) and (cur_retrace_close <= fib_max)
                        elif zone == "ema9_or_15":
                            in_zone = lows[k] <= e9 * 1.003 and lows[k] >= vw * 0.990
                        else:  # 'fib_ema' confluence (FINEORG profile!)
                            touches_ma = (
                                lows[k] <= e9 * 1.004
                                or lows[k] <= e15 * 1.005
                                or lows[k] <= vw * 1.006
                            )
                            in_zone = touches_ma and (fib_min <= cur_retrace_low <= fib_max) and (cur_retrace_close <= fib_max)

                        if require_hold_above_vwap and closes[k] < vw * 0.995:
                            in_zone = False

                        # Check if bar k IS a reclaim candle AFTER a prior dip bar, OR marks the dip itself
                        triggered = False
                        entry_idx = -1
                        entry_price = 0.0
                        if dip_seen and k > dip_idx:
                            # Pullback volume contraction check (prior pullback bars excluding current reclaim bar)
                            prior_pb_vols = pb_vols[:-1] if len(pb_vols) > 1 else pb_vols
                            pb_vol_ratio = (float(np.mean(prior_pb_vols)) / imp_vol) if (imp_vol > 0 and prior_pb_vols) else 1.0
                            vol_ok = True if max_pb_vol_ratio is None else (pb_vol_ratio <= max_pb_vol_ratio)

                            bar_rng = highs[k] - lows[k]
                            cpos = ((closes[k] - lows[k]) / bar_rng) if bar_rng > 0 else 0.0
                            is_green = closes[k] > opens[k] and cpos >= min_reclaim_close_pos
                            rec_vol_ok = (not require_reclaim_vol_expand) or (vols[k] >= 1.15 * vols[k - 1])

                            reclaim_ok = False
                            if vol_ok and is_green and rec_vol_ok:
                                if reclaim_mode == "green_after_dip":
                                    # Tight early reclaim right off support (like FINEORG 14:25 green bar!)
                                    reclaim_ok = closes[k] > vw and lows[k] >= pb_low * 0.998
                                elif reclaim_mode == "green_prev_high":
                                    reclaim_ok = closes[k] > highs[k - 1] and closes[k] > vw
                                elif reclaim_mode == "confirm_high":
                                    reclaim_ok = closes[k] > vw and (closes[k] > e9 or closes[k] > highs[k - 1])
                                else:  # 'green_above_ema9'
                                    reclaim_ok = closes[k] > e9 and closes[k] > vw and closes[k] > closes[k - 1]

                            if reclaim_ok:
                                if reclaim_mode == "confirm_high":
                                    if k + 1 <= eod_idx and highs[k + 1] > highs[k] and opens[k + 1] <= highs[k] * 1.015:
                                        entry_idx = k + 1
                                        entry_price = float(max(opens[k + 1], highs[k]))
                                        triggered = True
                                else:
                                    entry_idx = k
                                    entry_price = float(closes[k])
                                    triggered = True

                        if not triggered and in_zone:
                            dip_seen = True
                            if dip_idx < 0:
                                dip_idx = k
                            dip_retrace_pct = max(dip_retrace_pct, cur_retrace_low * 100.0)

                        if triggered:
                            # Compute pullback swing-low SL
                            eff_pb_low = min(pb_low, float(lows[k]))
                            stop_price = eff_pb_low * (1.0 - sl_buffer_pct)
                            raw_risk = entry_price - stop_price
                            risk_pct = raw_risk / entry_price if entry_price > 0 else 0.0
                            if risk_pct < min_risk_pct or risk_pct > max_risk_pct or raw_risk <= 0:
                                k += 1
                                continue

                            # Target & exit simulation (strictly entry_idx + 1 .. eod_idx)
                            if exit_style == "fixed_2r":
                                tp1_price = entry_price + 2.0 * raw_risk
                                tp1_partial = 1.0
                                eff_be_r = None
                                trail_ema = False
                            elif exit_style == "fixed_3r":
                                tp1_price = entry_price + 3.0 * raw_risk
                                tp1_partial = 1.0
                                eff_be_r = be_trigger_r
                                trail_ema = False
                            elif exit_style == "swing_high":
                                # Target = prior impulse swing high (user's exact FINEORG ₹7,351 box!)
                                sh_rr = (swing_high - entry_price) / raw_risk
                                if sh_rr < 1.2:
                                    k += 1
                                    continue
                                tp1_price = swing_high
                                tp1_partial = 1.0
                                eff_be_r = be_trigger_r
                                trail_ema = False
                            elif exit_style == "swing_high_half_trail":
                                sh_rr = (swing_high - entry_price) / raw_risk
                                if sh_rr < 1.2:
                                    k += 1
                                    continue
                                tp1_price = swing_high
                                tp1_partial = 0.5
                                eff_be_r = be_trigger_r
                                trail_ema = True
                            elif exit_style == "tp1_2r_no_be":
                                tp1_price = entry_price + 2.0 * raw_risk
                                tp1_partial = 0.0
                                eff_be_r = None
                                trail_ema = True
                            else:  # 'tp1_2r_ema9'
                                tp1_price = entry_price + 2.0 * raw_risk
                                tp1_partial = 0.0
                                eff_be_r = be_trigger_r
                                trail_ema = True

                            active_stop = stop_price
                            be_price = (entry_price + eff_be_r * raw_risk) if eff_be_r is not None else None
                            be_stop_level = entry_price * (1.0 + cost_frac)
                            tp1_hit = False
                            be_armed = False
                            realized_frac = 0.0
                            exit_idx = eod_idx
                            runner_exit = float(closes[eod_idx])
                            exit_reason = "eod"
                            max_hi = entry_price
                            min_lo = entry_price

                            for j in range(entry_idx + 1, eod_idx + 1):
                                op_j = float(opens[j])
                                hi_j = float(highs[j])
                                lo_j = float(lows[j])
                                cl_j = float(closes[j])
                                max_hi = max(max_hi, hi_j)
                                min_lo = min(min_lo, lo_j)

                                # 1) Hard SL first (gap-down aware)
                                if lo_j <= active_stop:
                                    exit_idx = j
                                    runner_exit = min(op_j, active_stop) if op_j > 0 else active_stop
                                    exit_reason = "be_stop" if (be_armed and active_stop >= entry_price) else "stop"
                                    break

                                # 2) TP1 / fixed target check
                                if (not tp1_hit) and hi_j >= tp1_price:
                                    tp1_hit = True
                                    if tp1_partial >= 1.0:
                                        exit_idx = j
                                        runner_exit = tp1_price
                                        exit_reason = "target"
                                        break
                                    elif tp1_partial > 0.0:
                                        realized_frac = tp1_partial
                                        active_stop = max(active_stop, be_stop_level)
                                        be_armed = True

                                # 3) BE arm check
                                if (not be_armed) and be_price is not None and hi_j >= be_price:
                                    be_armed = True
                                    active_stop = max(active_stop, be_stop_level)

                                # 4) EMA9 trail after TP1
                                if trail_ema and tp1_hit and cl_j < float(ema9s[j]):
                                    exit_idx = j
                                    runner_exit = cl_j
                                    exit_reason = "ema9_trail"
                                    break

                                # 5) Momentum timeout
                                held = j - entry_idx
                                if (
                                    momentum_timeout_bars is not None
                                    and (not tp1_hit)
                                    and held >= momentum_timeout_bars
                                    and max_hi < (entry_price + 1.0 * raw_risk)
                                ):
                                    exit_idx = j
                                    runner_exit = cl_j
                                    exit_reason = "time_stop"
                                    break

                            if exit_reason == "target":
                                eff_exit = tp1_price
                            elif realized_frac > 0.0:
                                eff_exit = realized_frac * tp1_price + (1.0 - realized_frac) * runner_exit
                            else:
                                eff_exit = runner_exit

                            gross_ret = (eff_exit - entry_price) / entry_price
                            net_ret = gross_ret - cost_frac
                            net_r = (net_ret * entry_price) / raw_risk
                            mfe_pct = (max_hi - entry_price) / entry_price
                            mae_pct = (min_lo - entry_price) / entry_price
                            mfe_r = (max_hi - entry_price) / raw_risk

                            prior_pb_vols = pb_vols[:-1] if len(pb_vols) > 1 else pb_vols
                            pb_vol_ratio = (float(np.mean(prior_pb_vols)) / imp_vol) if (imp_vol > 0 and prior_pb_vols) else 1.0

                            raw_trades.append({
                                "symbol": sym,
                                "session": str(sess),
                                "imp_time": str(pd.Timestamp(times[i]))[:16],
                                "entry_time": str(pd.Timestamp(times[entry_idx]))[:16],
                                "exit_time": str(pd.Timestamp(times[exit_idx]))[:16],
                                "entry_slot": str(slots[entry_idx]),
                                "entry_price": round(entry_price, 2),
                                "stop_price": round(stop_price, 2),
                                "swing_high": round(swing_high, 2),
                                "exit_price": round(eff_exit, 2),
                                "risk_pct": round(risk_pct * 100.0, 2),
                                "imp_range_pct": round(imp_range_pct, 2),
                                "imp_rvol": round(float(rvols[i]), 1),
                                "retrace_pct": round(dip_retrace_pct, 1),
                                "pb_vol_ratio": round(pb_vol_ratio, 2),
                                "pb_bars": int(k - peak_idx),
                                "tp1_hit": bool(tp1_hit),
                                "exit_reason": exit_reason,
                                "net_return_pct": round(net_ret * 100.0, 2),
                                "net_r": round(net_r, 2),
                                "mfe_pct": round(mfe_pct * 100.0, 2),
                                "mae_pct": round(mae_pct * 100.0, 2),
                                "mfe_r": round(mfe_r, 2),
                            })
                            traded_today = True
                            break

                        k += 1
                    i = max(i + 1, k)

        # Sort chronologically and apply optional max_trades_per_day cap
        raw_trades.sort(key=lambda x: (x["entry_time"], x["symbol"]))
        if max_trades_per_day and max_trades_per_day > 0:
            per_day: dict[str, int] = {}
            trades: list[dict] = []
            for tr in raw_trades:
                d = tr["session"]
                if per_day.get(d, 0) < max_trades_per_day:
                    per_day[d] = per_day.get(d, 0) + 1
                    trades.append(tr)
        else:
            trades = raw_trades

        n_tr = len(trades)
        if n_tr == 0:
            summary = {
                "name": name,
                "desc": desc,
                "raw_candidates": len(raw_trades),
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "win_rate_pct": 0.0,
                "tp1_rate_pct": 0.0,
                "stop_rate_pct": 0.0,
                "profit_factor": 0.0,
                "total_net_pct": 0.0,
                "avg_net_pct": 0.0,
                "avg_net_r": 0.0,
                "avg_risk_pct": 0.0,
                "avg_mfe_r": 0.0,
                "max_dd_pct": 0.0,
                "fineorg_trade": None,
            }
            return summary, []

        wins = sum(1 for x in trades if x["net_return_pct"] > 0)
        losses = sum(1 for x in trades if x["net_return_pct"] < 0)
        tp1s = sum(1 for x in trades if x["tp1_hit"])
        stops = sum(1 for x in trades if x["exit_reason"] == "stop")
        gp = sum(x["net_return_pct"] for x in trades if x["net_return_pct"] > 0)
        gl = abs(sum(x["net_return_pct"] for x in trades if x["net_return_pct"] < 0))
        pf = (gp / gl) if gl > 0 else (float("inf") if gp > 0 else 0.0)

        # Max drawdown on fixed-notional equity curve
        eq = 0.0
        peak_eq = 0.0
        max_dd = 0.0
        for x in trades:
            eq += x["net_return_pct"]
            peak_eq = max(peak_eq, eq)
            max_dd = max(max_dd, peak_eq - eq)

        fo_tr = next((x for x in raw_trades if x["symbol"] == "FINEORG" and x["session"] == "2026-12-24"), None)
        summary = {
            "name": name,
            "desc": desc,
            "raw_candidates": len(raw_trades),
            "trades": n_tr,
            "wins": wins,
            "losses": losses,
            "win_rate_pct": round(wins / n_tr * 100.0, 2),
            "tp1_rate_pct": round(tp1s / n_tr * 100.0, 2),
            "stop_rate_pct": round(stops / n_tr * 100.0, 2),
            "profit_factor": None if not math.isfinite(pf) else round(pf, 2),
            "pf_is_inf": bool(math.isinf(pf)),
            "total_net_pct": round(sum(x["net_return_pct"] for x in trades), 2),
            "avg_net_pct": round(sum(x["net_return_pct"] for x in trades) / n_tr, 2),
            "avg_net_r": round(sum(x["net_r"] for x in trades) / n_tr, 3),
            "avg_risk_pct": round(sum(x["risk_pct"] for x in trades) / n_tr, 2),
            "avg_mfe_r": round(sum(x["mfe_r"] for x in trades) / n_tr, 2),
            "max_dd_pct": round(max_dd, 2),
            "fineorg_trade": fo_tr,
        }
        return summary, trades

    specs: list[tuple[str, str, dict]] = [
        # Block 1: Broad NSE Massive-Volume Impulses (RVOL>=15x, Turn>=₹50L, NO dry cap) -> large statistical N!
        ("P01_broad_ema9_reclaim", "Broad Impulse -> EMA9 Dip + Green Reclaim above EMA9 (TP1 2R + EMA9 trail)", dict(zone="ema9", reclaim_mode="green_above_ema9", max_trades_per_day=0)),
        ("P02_broad_ema15_reclaim", "Broad Impulse -> EMA15 Dip + Green Reclaim above EMA9", dict(zone="ema15", reclaim_mode="green_above_ema9", max_trades_per_day=0)),
        ("P03_broad_vwap_reclaim", "Broad Impulse -> VWAP Dip + Green Reclaim above EMA9", dict(zone="vwap", reclaim_mode="green_above_ema9", max_trades_per_day=0)),
        ("P04_broad_fib38_62_reclaim", "Broad Impulse -> Fib 38.2%-61.8% Dip + Green Reclaim above EMA9", dict(zone="fib38_62", fib_min=0.35, fib_max=0.65, reclaim_mode="green_above_ema9", max_trades_per_day=0)),
        ("P05_broad_fib_ema_confl", "Broad Impulse -> Fib(30-65%)+EMA/VWAP Confluence + Green Reclaim", dict(zone="fib_ema", fib_min=0.30, fib_max=0.65, reclaim_mode="green_above_ema9", max_trades_per_day=0)),
        ("P06_broad_fib_ema_drypb", "Broad Impulse -> Fib+EMA Confluence + Quiet Pullback (<50% vol) + Reclaim", dict(zone="fib_ema", max_pb_vol_ratio=0.50, reclaim_mode="green_above_ema9", max_trades_per_day=0)),
        ("P07_broad_fib_ema_drypb_early", "Broad Impulse -> Fib+EMA + Quiet PB (<50%) + Early Green Reclaim off dip (FINEORG 14:25 style)", dict(zone="fib_ema", max_pb_vol_ratio=0.50, reclaim_mode="green_after_dip", max_trades_per_day=0)),
        ("P08_broad_fib_ema_drypb_prevhi", "Broad Impulse -> Fib+EMA + Quiet PB (<50%) + Close > Prev Bar High", dict(zone="fib_ema", max_pb_vol_ratio=0.50, reclaim_mode="green_prev_high", max_trades_per_day=0)),
        ("P09_broad_fib_ema_drypb_confirm", "Broad Impulse -> Fib+EMA + Quiet PB (<50%) + Confirm High Next Bar", dict(zone="fib_ema", max_pb_vol_ratio=0.50, reclaim_mode="confirm_high", max_trades_per_day=0)),
        ("P10_broad_fib_ema_drypb_swinghi", "Broad Impulse -> Fib+EMA + Quiet PB + Target = Prior Swing High (FINEORG box)", dict(zone="fib_ema", max_pb_vol_ratio=0.50, reclaim_mode="green_after_dip", exit_style="swing_high", max_trades_per_day=0)),
        ("P11_broad_fib_ema_drypb_sh_half", "Broad Impulse -> Fib+EMA + Quiet PB + 50% at Swing High + 50% EMA9 Trail", dict(zone="fib_ema", max_pb_vol_ratio=0.50, reclaim_mode="green_after_dip", exit_style="swing_high_half_trail", max_trades_per_day=0)),
        ("P12_broad_fib_ema_drypb_noBE", "Broad Impulse -> Fib+EMA + Quiet PB + NO BE Stop (TP1 2R + EMA9 trail)", dict(zone="fib_ema", max_pb_vol_ratio=0.50, reclaim_mode="green_above_ema9", exit_style="tp1_2r_no_be", max_trades_per_day=0)),
        ("P13_broad_fib_ema_drypb_fix2R", "Broad Impulse -> Fib+EMA + Quiet PB + Fixed 1:2 Target", dict(zone="fib_ema", max_pb_vol_ratio=0.50, reclaim_mode="green_above_ema9", exit_style="fixed_2r", max_trades_per_day=0)),
        ("P14_broad_fib_ema_drypb_fix3R", "Broad Impulse -> Fib+EMA + Quiet PB + Fixed 1:3 Target", dict(zone="fib_ema", max_pb_vol_ratio=0.50, reclaim_mode="green_above_ema9", exit_style="fixed_3r", max_trades_per_day=0)),
        ("P15_broad_turn1cr_drypb", "Institutional Impulse (Turn>=₹1Cr) -> Fib+EMA + Quiet PB (<40%) + Reclaim", dict(imp_min_turnover=10_000_000.0, zone="fib_ema", max_pb_vol_ratio=0.40, reclaim_mode="green_above_ema9", max_trades_per_day=0)),

        # Block 2: Coiled Quiet-Base Impulses (V00 Universe: dry<=0.65x, pdr>=2.0%)
        ("P16_coiled_ema9_reclaim", "Coiled Base (dry<=0.65x) -> EMA9 Dip + Reclaim", dict(imp_max_dry_ratio=0.65, imp_min_pdr_pct=0.020, zone="ema9", reclaim_mode="green_above_ema9", max_trades_per_day=3)),
        ("P17_coiled_fib_ema_drypb", "Coiled Base (dry<=0.65x) -> Fib+EMA + Quiet PB (<50%) + Reclaim above EMA9", dict(imp_max_dry_ratio=0.65, imp_min_pdr_pct=0.020, zone="fib_ema", max_pb_vol_ratio=0.50, reclaim_mode="green_above_ema9", max_trades_per_day=3)),
        ("P18_coiled_fib_ema_early_sh", "Coiled Base (dry<=0.65x) -> Fib+EMA + Early Reclaim + Swing High Target (FINEORG exact)", dict(imp_max_dry_ratio=0.65, imp_min_pdr_pct=0.020, zone="fib_ema", max_pb_vol_ratio=0.50, reclaim_mode="green_after_dip", exit_style="swing_high", max_trades_per_day=3)),
        ("P19_coiled_fib_ema_early_2r", "Coiled Base (dry<=0.65x) -> Fib+EMA + Early Reclaim + TP1 2R & EMA9 Trail", dict(imp_max_dry_ratio=0.65, imp_min_pdr_pct=0.020, zone="fib_ema", max_pb_vol_ratio=0.50, reclaim_mode="green_after_dip", exit_style="tp1_2r_ema9", max_trades_per_day=3)),
        ("P20_coiled_fib_ema_confirm", "Coiled Base (dry<=0.65x) -> Fib+EMA + Quiet PB + Confirm High Next Bar", dict(imp_max_dry_ratio=0.65, imp_min_pdr_pct=0.020, zone="fib_ema", max_pb_vol_ratio=0.50, reclaim_mode="confirm_high", max_trades_per_day=3)),

        # Block 3: Giant / Over-Extended Impulse Pool (>=4.5% candle range, e.g. FINEORG 6.3% blocked from chasing!)
        ("P21_giant_broad_fib_ema_early", "Giant Impulse (>=4.5% range) -> Fib+EMA + Quiet PB + Early Reclaim (TP1 2R+EMA9)", dict(imp_min_range_pct=0.045, zone="fib_ema", max_pb_vol_ratio=0.50, reclaim_mode="green_after_dip", max_trades_per_day=0)),
        ("P22_giant_coiled_fib_ema_early", "Coiled Giant Impulse (>=4.5% range, dry<=0.65x like FINEORG) -> Fib+EMA + Early Reclaim", dict(imp_min_range_pct=0.045, imp_max_dry_ratio=0.65, imp_min_pdr_pct=0.020, zone="fib_ema", max_pb_vol_ratio=0.50, reclaim_mode="green_after_dip", max_trades_per_day=3)),
    ]

    variant_summaries: list[dict] = []
    stored_trades: dict[str, list[dict]] = {}
    for vname, vdesc, kw in specs:
        summ, trs = _simulate_variant(vname, vdesc, **kw)
        variant_summaries.append(summ)
        if vname in (
            "P06_broad_fib_ema_drypb",
            "P07_broad_fib_ema_drypb_early",
            "P17_coiled_fib_ema_drypb",
            "P18_coiled_fib_ema_early_sh",
            "P19_coiled_fib_ema_early_2r",
            "P21_giant_broad_fib_ema_early",
            "P22_giant_coiled_fib_ema_early",
        ):
            stored_trades[vname] = trs

    # Diagnostic bucket breakdowns on flagship broad pullback pool (P06 & P07)
    def _pb_buckets(trs: list[dict], field: str, edges: list[tuple[str, float, float]]) -> list[dict]:
        rows = []
        for label, lo_v, hi_v in edges:
            sub = [x for x in trs if x.get(field) is not None and lo_v <= float(x[field]) < hi_v]
            n = len(sub)
            if n == 0:
                rows.append({"bucket": label, "trades": 0})
                continue
            wins = sum(1 for x in sub if x["net_return_pct"] > 0)
            stops = sum(1 for x in sub if x["exit_reason"] == "stop")
            tp1s = sum(1 for x in sub if x["tp1_hit"])
            rows.append({
                "bucket": label,
                "trades": n,
                "win_rate_pct": round(wins / n * 100.0, 1),
                "tp1_rate_pct": round(tp1s / n * 100.0, 1),
                "stop_rate_pct": round(stops / n * 100.0, 1),
                "avg_net_pct": round(sum(x["net_return_pct"] for x in sub) / n, 2),
                "total_net_pct": round(sum(x["net_return_pct"] for x in sub), 2),
                "avg_net_r": round(sum(x["net_r"] for x in sub) / n, 2),
            })
        return rows

    p06_trs = stored_trades.get("P06_broad_fib_ema_drypb", [])
    p07_trs = stored_trades.get("P07_broad_fib_ema_drypb_early", [])
    diagnostics = {
        "p06_by_retrace_fib": _pb_buckets(p06_trs, "retrace_pct", [("30-40%", 30, 40), ("40-50%", 40, 50), ("50-65%", 50, 70)]),
        "p06_by_pb_vol_ratio": _pb_buckets(p06_trs, "pb_vol_ratio", [("<0.25x", 0, 0.25), ("0.25-0.40x", 0.25, 0.40), ("0.40-0.50x", 0.40, 0.51)]),
        "p06_by_imp_range": _pb_buckets(p06_trs, "imp_range_pct", [("<3.5%", 0, 3.5), ("3.5-5.0%", 3.5, 5.0), (">=5.0%", 5.0, 999)]),
        "p07_by_retrace_fib": _pb_buckets(p07_trs, "retrace_pct", [("30-40%", 30, 40), ("40-50%", 40, 50), ("50-65%", 50, 70)]),
        "p07_by_imp_range": _pb_buckets(p07_trs, "imp_range_pct", [("<3.5%", 0, 3.5), ("3.5-5.0%", 3.5, 5.0), (">=5.0%", 5.0, 999)]),
    }

    # Exact bar-by-bar audit of FINEORG 2026-12-24 13:45-15:15 IST
    fineorg_audit: dict = {}
    if fineorg_df is not None:
        sub_fo = fineorg_df[
            (fineorg_df["session"].astype(str) == "2026-12-24")
            & (fineorg_df["clock_slot"] >= "13:45")
            & (fineorg_df["clock_slot"] <= "15:15")
        ]
        if len(sub_fo) > 0:
            base_lo = float(sub_fo["low"].iloc[:2].min())
            run_hi = base_lo
            bars_out = []
            for _, r in sub_fo.iterrows():
                run_hi = max(run_hi, float(r["high"]))
                leg = run_hi - base_lo
                fib_382 = round(run_hi - 0.382 * leg, 2) if leg > 0 else None
                fib_500 = round(run_hi - 0.500 * leg, 2) if leg > 0 else None
                fib_618 = round(run_hi - 0.618 * leg, 2) if leg > 0 else None
                retr_lo = round((run_hi - float(r["low"])) / leg * 100.0, 1) if leg > 0 else 0.0
                bars_out.append({
                    "slot": str(r["clock_slot"]),
                    "O": round(float(r["open"]), 2),
                    "H": round(float(r["high"]), 2),
                    "L": round(float(r["low"]), 2),
                    "C": round(float(r["close"]), 2),
                    "V": int(r["volume"]),
                    "ema9": round(float(r["ema9"]), 2),
                    "ema15": round(float(r["ema15"]), 2),
                    "vwap": round(float(r["vwap"]), 2),
                    "run_hi": round(run_hi, 2),
                    "fib_382": fib_382,
                    "fib_500": fib_500,
                    "fib_618": fib_618,
                    "retr_low_pct": retr_lo,
                })
            fineorg_audit = {"base_low": round(base_lo, 2), "bars": bars_out}

    out = {
        "symbols_evaluated": symbols_evaluated,
        "candidate_impulse_sessions": len(cand_sessions),
        "variants": variant_summaries,
        "diagnostics": diagnostics,
        "coiled_trades": {
            k: stored_trades[k]
            for k in (
                "P17_coiled_fib_ema_drypb",
                "P18_coiled_fib_ema_early_sh",
                "P19_coiled_fib_ema_early_2r",
                "P22_giant_coiled_fib_ema_early",
            )
            if k in stored_trades
        },
        "broad_top_samples": {
            "P06_sample": p06_trs[:25],
            "P07_sample": p07_trs[:25],
            "P21_giant_sample": stored_trades.get("P21_giant_broad_fib_ema_early", [])[:25],
        },
        "fineorg_pullback_audit": fineorg_audit,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(out, indent=2))
    return out


def run_volscan_pullback_study(bars: pd.DataFrame, out_json: str | Path) -> dict:
    """Backtest Pullback (Fib / EMA9 / EMA15 / VWAP) + Next-Candle Reclaim STRICTLY on actual Volscan signal stocks.

    Evaluates 3 exact Volscan signal pools on their volume breakout day (no generic non-Volscan noise):
      1. V00_prod: Current production Volscan signals (max_candle_range_pct = 5.0%, ~15 stocks)
      2. V00_plus_giant_range: V00 signals with ONLY max_candle_range_pct=None (adds FINEORG 6.3% & blocked giant Volscan bars)
      3. V00_uncapped_all: Full coiled Volscan signals with upper range/risk/VWAP caps removed (~26 true coiled Volscan rockets)

    For every single Volscan stock-day, compares:
      - Direct Volscan entry (baseline)
      - Multiple Pullback + Reclaim strategies (EMA9, EMA15/VWAP, Fib 38.2-61.8%, Fib+EMA confluence,
        next-bar break of dip high [exact FINEORG ₹7,109.5 entry!], green reclaim close, confirm_high,
        Swing-High target, TP1 2R + EMA9 trail, No-BE, Fixed 2R/3R)
      - Hybrid: V00 Direct on <5% signals + Pullback-Reclaim ONLY on blocked >=5% giant Volscan signals (like FINEORG!)
      - Stock-by-stock diagnostic table showing every single Volscan stock (including which rockets NEVER pulled back).
    """
    import math
    from .config import build_early_escalation_config
    from .indicators import MULTIDAY_TIMEFRAMES

    v00_prod = StrategyConfig()
    v00_plus_giant = replace(v00_prod, max_candle_range_pct=None)
    v00_uncapped_core = replace(
        v00_prod,
        enable_early_escalation_track=False,
        max_candle_range_pct=None,
        max_risk_pct=0.25,
        max_vwap_ext_pct=None,
        enforce_entry_risk_cap=False,
        max_trades_per_day=0,
    )
    v00_uncapped_early = replace(
        build_early_escalation_config(v00_prod),
        max_candle_range_pct=None,
        max_risk_pct=0.25,
        max_vwap_ext_pct=None,
        enforce_entry_risk_cap=False,
        max_trades_per_day=0,
    )

    df_all = prepare_bars(bars)
    if len(df_all) == 0:
        out = {"symbols_evaluated": 0, "pools": {}}
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(out, indent=2))
        return out

    # Single-pass feature precomputation per symbol
    groups: list[tuple[str, str, pd.DataFrame]] = []
    feat_by_sym: dict[str, pd.DataFrame] = {}
    for (sym, tf), raw_grp in df_all.groupby(["symbol", "timeframe"], sort=False):
        if len(raw_grp) < 30 or str(tf).lower() in MULTIDAY_TIMEFRAMES:
            continue
        feat = add_features(raw_grp, v00_prod)
        groups.append((str(sym), str(tf), feat))
        feat_by_sym[str(sym)] = feat

    def _collect_signal_days(cfg_list: list[StrategyConfig], label: str) -> list[dict]:
        """Collect unique (symbol, session) Volscan signal days with exact first signal bar & baseline direct result."""
        # Run direct backtest for baseline comparison
        direct_by_key: dict[tuple[str, str], dict] = {}
        for cfg in cfg_list:
            tr, _ = run_backtest(bars, cfg, precomputed_groups=groups)
            for _, r in tr.iterrows():
                k = (str(r["symbol"]), str(r["signal_time"])[:10])
                if k not in direct_by_key:
                    direct_by_key[k] = {
                        "signal_time": str(r["signal_time"])[:16],
                        "track": str(r["signal_track"]),
                        "entry_price": round(float(r["entry_price"]), 2),
                        "exit_price": round(float(r["exit_price"]), 2),
                        "exit_reason": str(r["exit_reason"]),
                        "tp1_hit": bool(r["tp1_hit"]),
                        "net_return_pct": round(float(r["net_return"]) * 100.0, 2),
                        "net_r": round(float(r["net_r"]), 2),
                        "mfe_pct": round(float(r["mfe_pct"]) * 100.0, 2),
                    }

        # Extract exact qualifying signal bars from features
        sig_days: dict[tuple[str, str], dict] = {}
        for sym, tf, feat in groups:
            sig_mask = pd.Series(False, index=feat.index, dtype=bool)
            track_arr = pd.Series("", index=feat.index, dtype=object)
            for cfg in cfg_list:
                cm = qualify_signals(feat, cfg)
                if getattr(cfg, "enable_early_escalation_track", False):
                    em = qualify_signals(feat, build_early_escalation_config(cfg))
                else:
                    em = pd.Series(False, index=feat.index, dtype=bool)
                track_arr = track_arr.where(~em | (track_arr != ""), "early_2bar_close")
                track_arr = track_arr.where(~cm | (track_arr != ""), f"core_{cfg.entry_mode}")
                sig_mask |= (cm | em)

            if not bool(sig_mask.any()):
                continue
            hit_rows = feat.loc[sig_mask]
            for sess, s_hits in hit_rows.groupby("session", sort=False):
                k = (sym, str(sess))
                if k in sig_days:
                    continue
                first_row = s_hits.iloc[0]
                first_ts = first_row["timestamp"]
                sdf = feat[feat["session"] == sess].reset_index(drop=True)
                pos_arr = np.where(sdf["timestamp"].to_numpy() == first_ts)[0]
                if len(pos_arr) == 0:
                    continue
                sig_idx = int(pos_arr[0])
                crng = float(first_row["candle_range_pct"]) * 100.0 if pd.notna(first_row.get("candle_range_pct")) else 0.0
                sig_days[k] = {
                    "symbol": sym,
                    "session": str(sess),
                    "signal_time": str(pd.Timestamp(first_ts))[:16],
                    "signal_slot": str(first_row["clock_slot"]),
                    "sig_idx": sig_idx,
                    "track": str(track_arr.loc[first_row.name]),
                    "sig_range_pct": round(crng, 2),
                    "sig_body_pct": round(float(first_row["body_pct"]) * 100.0, 2),
                    "sig_rvol": round(float(first_row["rvol"]), 1),
                    "direct_trade": direct_by_key.get(k),
                    "sdf": sdf,
                }
        return sorted(sig_days.values(), key=lambda x: (x["signal_time"], x["symbol"]))

    pool_prod = _collect_signal_days([v00_prod], "V00_prod")
    pool_plus_giant = _collect_signal_days([v00_plus_giant], "V00_plus_giant_range")
    pool_uncapped = _collect_signal_days([v00_uncapped_early, v00_uncapped_core], "V00_uncapped_all")

    def _sim_pullback_on_pool(
        sig_days: list[dict],
        name: str,
        desc: str,
        *,
        zone: str = "ema9_or_fib",  # 'ema9', 'ema15_vwap', 'fib38_62', 'fib_ema_confl', 'ema9_or_fib'
        fib_min: float = 0.30,
        fib_max: float = 0.65,
        max_pb_bars: int = 30,
        max_pb_vol_ratio: float | None = None,
        require_hold_above_vwap: bool = True,
        reclaim_mode: str = "confirm_dip_high",  # 'confirm_dip_high', 'green_after_dip', 'green_above_ema9', 'green_prev_high', 'confirm_green_high'
        min_reclaim_close_pos: float = 0.35,
        entry_end_time: str = "14:50",
        sl_buffer_pct: float = 0.0012,
        min_risk_pct: float = 0.0040,
        max_risk_pct: float = 0.030,
        exit_style: str = "tp1_2r_ema9",  # 'tp1_2r_ema9', 'tp1_2r_no_be', 'fixed_2r', 'fixed_3r', 'swing_high', 'swing_high_half_trail'
        be_trigger_r: float | None = 1.0,
        momentum_timeout_bars: int | None = 14,
        only_giant_range_ge: float | None = None,
        cost_bps: float = 20.0,
    ) -> tuple[dict, list[dict], list[dict]]:
        cost_frac = cost_bps / 10_000.0
        trades: list[dict] = []
        stock_audit: list[dict] = []

        for sd in sig_days:
            if only_giant_range_ge is not None and sd["sig_range_pct"] < only_giant_range_ge:
                continue
            sdf = sd["sdf"]
            i = sd["sig_idx"]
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

            eod_cands = np.where(slots <= "15:10")[0]
            if len(eod_cands) == 0:
                continue
            eod_idx = int(eod_cands[-1])
            if i >= eod_idx - 2:
                stock_audit.append({
                    "symbol": sd["symbol"], "session": sd["session"], "sig_time": sd["signal_time"],
                    "sig_range_pct": sd["sig_range_pct"], "direct_net_pct": (sd["direct_trade"] or {}).get("net_return_pct"),
                    "pb_status": "too_late_for_pullback",
                })
                continue

            imp_base_low = float(min(lows[max(0, i - 1)], lows[i]))
            imp_vol = float(vols[i])
            swing_high = float(highs[i])
            peak_idx = i
            dip_seen = False
            dip_idx = -1
            dip_bar_high = float("inf")
            pb_low = float("inf")
            pb_vols: list[float] = []
            max_retrace_seen = 0.0
            ever_touched_ema9 = False
            ever_touched_ema15 = False
            ever_touched_vwap = False
            ever_hit_fib38 = False

            max_k = min(eod_idx - 1, i + max_pb_bars)
            k = i + 1
            trade_rec: dict | None = None
            status = "never_pulled_back"

            while k <= max_k:
                if slots[k] > entry_end_time:
                    break

                # Before dip is seen, advance running swing high strictly <= k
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
                    status = "broke_impulse_base"
                    break

                cur_retrace_low = (swing_high - lows[k]) / imp_leg
                cur_retrace_close = (swing_high - closes[k]) / imp_leg
                max_retrace_seen = max(max_retrace_seen, cur_retrace_low * 100.0)

                e9 = float(ema9s[k])
                e15 = float(ema15s[k])
                vw = float(vwaps[k])
                if lows[k] <= e9 * 1.003:
                    ever_touched_ema9 = True
                if lows[k] <= e15 * 1.004:
                    ever_touched_ema15 = True
                if lows[k] <= vw * 1.005:
                    ever_touched_vwap = True
                if cur_retrace_low >= 0.35:
                    ever_hit_fib38 = True

                if cur_retrace_low > max(0.786, fib_max + 0.12) or cur_retrace_close > max(0.68, fib_max + 0.05):
                    status = "pullback_too_deep"
                    break

                if k > peak_idx:
                    pb_vols.append(float(vols[k]))
                    if lows[k] < pb_low:
                        pb_low = float(lows[k])

                # Check support dip zone
                touches_ma = (lows[k] <= e9 * 1.004) or (lows[k] <= e15 * 1.005) or (lows[k] <= vw * 1.006)
                if zone == "ema9":
                    in_zone = lows[k] <= e9 * 1.004 and closes[k] >= vw * 0.992
                elif zone == "ema15_vwap":
                    in_zone = (lows[k] <= e15 * 1.005 or lows[k] <= vw * 1.006) and closes[k] >= vw * 0.990
                elif zone == "fib38_62":
                    in_zone = (fib_min <= cur_retrace_low <= fib_max) and (cur_retrace_close <= fib_max)
                elif zone == "fib_ema_confl":
                    in_zone = touches_ma and (fib_min <= cur_retrace_low <= fib_max) and (cur_retrace_close <= fib_max)
                else:  # 'ema9_or_fib' (either touches EMA9/15/VWAP OR dips into Fib 30-65%)
                    in_zone = (touches_ma and cur_retrace_low >= 0.22) or (fib_min <= cur_retrace_low <= fib_max)

                if require_hold_above_vwap and closes[k] < vw * 0.995:
                    in_zone = False

                # Check reclaim trigger AFTER dip_seen
                triggered = False
                entry_idx = -1
                entry_price = 0.0
                if dip_seen and k > dip_idx:
                    prior_pb_vols = pb_vols[:-1] if len(pb_vols) > 1 else pb_vols
                    pb_vol_ratio = (float(np.mean(prior_pb_vols)) / imp_vol) if (imp_vol > 0 and prior_pb_vols) else 1.0
                    vol_ok = True if max_pb_vol_ratio is None else (pb_vol_ratio <= max_pb_vol_ratio)

                    bar_rng = highs[k] - lows[k]
                    cpos = ((closes[k] - lows[k]) / bar_rng) if bar_rng > 0 else 0.0
                    is_green = closes[k] > opens[k] and cpos >= min_reclaim_close_pos

                    if vol_ok:
                        if reclaim_mode == "confirm_dip_high":
                            # Next bar breaks above prior dip candle's high (EXACT FINEORG 14:25 ₹7,109.5 entry!)
                            if highs[k] > dip_bar_high and opens[k] <= dip_bar_high * 1.015 and lows[k] > pb_low * 0.990:
                                entry_idx = k
                                entry_price = float(max(opens[k], dip_bar_high))
                                triggered = True
                            elif in_zone and highs[k] < dip_bar_high:
                                # Tighten trigger to lower high of continued dip
                                dip_bar_high = float(highs[k])
                                dip_idx = k
                        elif reclaim_mode == "green_after_dip":
                            if is_green and closes[k] > vw:
                                entry_idx = k
                                entry_price = float(closes[k])
                                triggered = True
                        elif reclaim_mode == "green_above_ema9":
                            if is_green and closes[k] > e9 and closes[k] > vw and closes[k] > closes[k - 1]:
                                entry_idx = k
                                entry_price = float(closes[k])
                                triggered = True
                        elif reclaim_mode == "green_prev_high":
                            if is_green and closes[k] > highs[k - 1] and closes[k] > vw:
                                entry_idx = k
                                entry_price = float(closes[k])
                                triggered = True
                        elif reclaim_mode == "confirm_green_high":
                            if is_green and closes[k] > vw and (closes[k] > e9 or closes[k] > highs[k - 1]):
                                if k + 1 <= eod_idx and highs[k + 1] > highs[k] and opens[k + 1] <= highs[k] * 1.015:
                                    entry_idx = k + 1
                                    entry_price = float(max(opens[k + 1], highs[k]))
                                    triggered = True

                if not triggered and in_zone:
                    if not dip_seen:
                        dip_seen = True
                        dip_idx = k
                        dip_bar_high = float(highs[k])
                        status = "dipped_no_reclaim"
                    elif reclaim_mode == "confirm_dip_high" and highs[k] < dip_bar_high:
                        dip_bar_high = float(highs[k])
                        dip_idx = k

                if triggered:
                    eff_pb_low = min(pb_low, float(lows[k]))
                    stop_price = eff_pb_low * (1.0 - sl_buffer_pct)
                    raw_risk = entry_price - stop_price
                    risk_pct = raw_risk / entry_price if entry_price > 0 else 0.0
                    if risk_pct < min_risk_pct or risk_pct > max_risk_pct or raw_risk <= 0:
                        status = f"risk_out_of_bounds({risk_pct*100:.2f}%)"
                        k += 1
                        continue

                    if exit_style == "fixed_2r":
                        tp1_price = entry_price + 2.0 * raw_risk
                        tp1_partial = 1.0
                        eff_be_r = None
                        trail_ema = False
                    elif exit_style == "fixed_3r":
                        tp1_price = entry_price + 3.0 * raw_risk
                        tp1_partial = 1.0
                        eff_be_r = be_trigger_r
                        trail_ema = False
                    elif exit_style == "swing_high":
                        if (swing_high - entry_price) / raw_risk < 1.1:
                            status = "swing_high_rr_too_low"
                            k += 1
                            continue
                        tp1_price = swing_high
                        tp1_partial = 1.0
                        eff_be_r = be_trigger_r
                        trail_ema = False
                    elif exit_style == "swing_high_half_trail":
                        if (swing_high - entry_price) / raw_risk < 1.1:
                            status = "swing_high_rr_too_low"
                            k += 1
                            continue
                        tp1_price = swing_high
                        tp1_partial = 0.5
                        eff_be_r = be_trigger_r
                        trail_ema = True
                    elif exit_style == "tp1_2r_no_be":
                        tp1_price = entry_price + 2.0 * raw_risk
                        tp1_partial = 0.0
                        eff_be_r = None
                        trail_ema = True
                    else:  # 'tp1_2r_ema9'
                        tp1_price = entry_price + 2.0 * raw_risk
                        tp1_partial = 0.0
                        eff_be_r = be_trigger_r
                        trail_ema = True

                    active_stop = stop_price
                    be_price = (entry_price + eff_be_r * raw_risk) if eff_be_r is not None else None
                    be_stop_level = entry_price * (1.0 + cost_frac)
                    tp1_hit = False
                    be_armed = False
                    realized_frac = 0.0
                    exit_idx = eod_idx
                    runner_exit = float(closes[eod_idx])
                    exit_reason = "eod"
                    max_hi = entry_price
                    min_lo = entry_price

                    # For intrabar entry (confirm_dip_high on bar k), check bar k remainder conservatively if close < stop
                    start_j = entry_idx + 1
                    for j in range(start_j, eod_idx + 1):
                        op_j = float(opens[j])
                        hi_j = float(highs[j])
                        lo_j = float(lows[j])
                        cl_j = float(closes[j])
                        max_hi = max(max_hi, hi_j)
                        min_lo = min(min_lo, lo_j)

                        if lo_j <= active_stop:
                            exit_idx = j
                            runner_exit = min(op_j, active_stop) if op_j > 0 else active_stop
                            exit_reason = "be_stop" if (be_armed and active_stop >= entry_price) else "stop"
                            break

                        if (not tp1_hit) and hi_j >= tp1_price:
                            tp1_hit = True
                            if tp1_partial >= 1.0:
                                exit_idx = j
                                runner_exit = tp1_price
                                exit_reason = "target"
                                break
                            elif tp1_partial > 0.0:
                                realized_frac = tp1_partial
                                active_stop = max(active_stop, be_stop_level)
                                be_armed = True

                        if (not be_armed) and be_price is not None and hi_j >= be_price:
                            be_armed = True
                            active_stop = max(active_stop, be_stop_level)

                        if trail_ema and tp1_hit and cl_j < float(ema9s[j]):
                            exit_idx = j
                            runner_exit = cl_j
                            exit_reason = "ema9_trail"
                            break

                        held = j - entry_idx
                        if (
                            momentum_timeout_bars is not None
                            and (not tp1_hit)
                            and held >= momentum_timeout_bars
                            and max_hi < (entry_price + 1.0 * raw_risk)
                        ):
                            exit_idx = j
                            runner_exit = cl_j
                            exit_reason = "time_stop"
                            break

                    if exit_reason == "target":
                        eff_exit = tp1_price
                    elif realized_frac > 0.0:
                        eff_exit = realized_frac * tp1_price + (1.0 - realized_frac) * runner_exit
                    else:
                        eff_exit = runner_exit

                    gross_ret = (eff_exit - entry_price) / entry_price
                    net_ret = gross_ret - cost_frac
                    net_r = (net_ret * entry_price) / raw_risk
                    mfe_pct = (max_hi - entry_price) / entry_price
                    mfe_r = (max_hi - entry_price) / raw_risk
                    prior_pb_vols = pb_vols[:-1] if len(pb_vols) > 1 else pb_vols
                    pb_vol_ratio = (float(np.mean(prior_pb_vols)) / imp_vol) if (imp_vol > 0 and prior_pb_vols) else 1.0

                    trade_rec = {
                        "symbol": sd["symbol"],
                        "session": sd["session"],
                        "sig_time": sd["signal_time"],
                        "sig_range_pct": sd["sig_range_pct"],
                        "entry_time": str(pd.Timestamp(times[entry_idx]))[:16],
                        "exit_time": str(pd.Timestamp(times[exit_idx]))[:16],
                        "entry_price": round(entry_price, 2),
                        "stop_price": round(stop_price, 2),
                        "swing_high": round(swing_high, 2),
                        "exit_price": round(eff_exit, 2),
                        "risk_pct": round(risk_pct * 100.0, 2),
                        "retrace_pct": round(max_retrace_seen, 1),
                        "pb_vol_ratio": round(pb_vol_ratio, 2),
                        "tp1_hit": bool(tp1_hit),
                        "exit_reason": exit_reason,
                        "net_return_pct": round(net_ret * 100.0, 2),
                        "net_r": round(net_r, 2),
                        "mfe_pct": round(mfe_pct * 100.0, 2),
                        "mfe_r": round(mfe_r, 2),
                        "direct_net_pct": (sd["direct_trade"] or {}).get("net_return_pct"),
                    }
                    trades.append(trade_rec)
                    status = f"TRADED({exit_reason} {net_ret*100:+.2f}%)"
                    break

                k += 1

            stock_audit.append({
                "symbol": sd["symbol"],
                "session": sd["session"],
                "sig_time": sd["signal_time"],
                "track": sd["track"],
                "sig_range_pct": sd["sig_range_pct"],
                "direct_net_pct": (sd["direct_trade"] or {}).get("net_return_pct"),
                "direct_exit": (sd["direct_trade"] or {}).get("exit_reason"),
                "max_retrace_pct": round(max_retrace_seen, 1),
                "touched_ema9": ever_touched_ema9,
                "touched_ema15": ever_touched_ema15,
                "touched_vwap": ever_touched_vwap,
                "hit_fib38": ever_hit_fib38,
                "pb_status": status,
                "pb_trade": trade_rec,
            })

        n_tr = len(trades)
        if n_tr == 0:
            summ = {
                "name": name, "desc": desc, "pool_signal_days": len(sig_days), "trades": 0,
                "wins": 0, "losses": 0, "win_rate_pct": 0.0, "tp1_rate_pct": 0.0, "stop_rate_pct": 0.0,
                "profit_factor": 0.0, "total_net_pct": 0.0, "avg_net_pct": 0.0, "avg_net_r": 0.0,
                "avg_risk_pct": 0.0, "max_dd_pct": 0.0, "fineorg_trade": None,
            }
            return summ, [], stock_audit

        wins = sum(1 for x in trades if x["net_return_pct"] > 0)
        losses = sum(1 for x in trades if x["net_return_pct"] < 0)
        tp1s = sum(1 for x in trades if x["tp1_hit"])
        stops = sum(1 for x in trades if x["exit_reason"] == "stop")
        gp = sum(x["net_return_pct"] for x in trades if x["net_return_pct"] > 0)
        gl = abs(sum(x["net_return_pct"] for x in trades if x["net_return_pct"] < 0))
        pf = (gp / gl) if gl > 0 else (float("inf") if gp > 0 else 0.0)
        eq = 0.0
        peak_eq = 0.0
        max_dd = 0.0
        for x in trades:
            eq += x["net_return_pct"]
            peak_eq = max(peak_eq, eq)
            max_dd = max(max_dd, peak_eq - eq)

        fo_tr = next((x for x in trades if x["symbol"] == "FINEORG" and x["session"] == "2026-12-24"), None)
        summ = {
            "name": name,
            "desc": desc,
            "pool_signal_days": len(sig_days),
            "trades": n_tr,
            "wins": wins,
            "losses": losses,
            "win_rate_pct": round(wins / n_tr * 100.0, 2),
            "tp1_rate_pct": round(tp1s / n_tr * 100.0, 2),
            "stop_rate_pct": round(stops / n_tr * 100.0, 2),
            "profit_factor": None if not math.isfinite(pf) else round(pf, 2),
            "pf_is_inf": bool(math.isinf(pf)),
            "total_net_pct": round(sum(x["net_return_pct"] for x in trades), 2),
            "avg_net_pct": round(sum(x["net_return_pct"] for x in trades) / n_tr, 2),
            "avg_net_r": round(sum(x["net_r"] for x in trades) / n_tr, 3),
            "avg_risk_pct": round(sum(x["risk_pct"] for x in trades) / n_tr, 2),
            "max_dd_pct": round(max_dd, 2),
            "fineorg_trade": fo_tr,
        }
        return summ, trades, stock_audit

    def _baseline_summary(sig_days: list[dict], label: str) -> dict:
        trs = [sd["direct_trade"] for sd in sig_days if sd["direct_trade"] is not None]
        n = len(trs)
        if n == 0:
            return {"label": label, "signal_days": len(sig_days), "trades": 0}
        wins = sum(1 for x in trs if x["net_return_pct"] > 0)
        losses = sum(1 for x in trs if x["net_return_pct"] < 0)
        tp1s = sum(1 for x in trs if x["tp1_hit"])
        gp = sum(x["net_return_pct"] for x in trs if x["net_return_pct"] > 0)
        gl = abs(sum(x["net_return_pct"] for x in trs if x["net_return_pct"] < 0))
        pf = (gp / gl) if gl > 0 else float("inf")
        return {
            "label": label,
            "signal_days": len(sig_days),
            "trades": n,
            "wins": wins,
            "losses": losses,
            "win_rate_pct": round(wins / n * 100.0, 2),
            "tp1_rate_pct": round(tp1s / n * 100.0, 2),
            "profit_factor": None if not math.isfinite(pf) else round(pf, 2),
            "pf_is_inf": bool(math.isinf(pf)),
            "total_net_pct": round(sum(x["net_return_pct"] for x in trs), 2),
            "avg_net_pct": round(sum(x["net_return_pct"] for x in trs) / n, 2),
            "avg_net_r": round(sum(x["net_r"] for x in trs) / n, 3),
        }

    variant_defs: list[tuple[str, str, dict]] = [
        ("VP01_ema9_dip_high_2r", "EMA9 dip -> Next bar breaks dip high (TP1 2R + EMA9 trail)", dict(zone="ema9", reclaim_mode="confirm_dip_high", exit_style="tp1_2r_ema9")),
        ("VP02_ema9_dip_high_noBE", "EMA9 dip -> Next bar breaks dip high (NO BE, TP1 2R + EMA9 trail)", dict(zone="ema9", reclaim_mode="confirm_dip_high", exit_style="tp1_2r_no_be")),
        ("VP03_ema9_dip_high_sh", "EMA9 dip -> Next bar breaks dip high (Target = Prior Swing High)", dict(zone="ema9", reclaim_mode="confirm_dip_high", exit_style="swing_high")),
        ("VP04_ema9_green_close_2r", "EMA9 dip -> Green reclaim close above EMA9 (TP1 2R + EMA9 trail)", dict(zone="ema9", reclaim_mode="green_above_ema9", exit_style="tp1_2r_ema9")),
        ("VP05_fib_ema_dip_high_2r", "Fib(30-65%)+EMA/VWAP dip -> Next bar breaks dip high (FINEORG exact, TP1 2R+EMA9)", dict(zone="fib_ema_confl", reclaim_mode="confirm_dip_high", exit_style="tp1_2r_ema9")),
        ("VP06_fib_ema_dip_high_sh", "Fib(30-65%)+EMA/VWAP dip -> Next bar breaks dip high (FINEORG Swing High target)", dict(zone="fib_ema_confl", reclaim_mode="confirm_dip_high", exit_style="swing_high")),
        ("VP07_fib_ema_dip_high_noBE", "Fib(30-65%)+EMA/VWAP dip -> Next bar breaks dip high (NO BE, TP1 2R+EMA9)", dict(zone="fib_ema_confl", reclaim_mode="confirm_dip_high", exit_style="tp1_2r_no_be")),
        ("VP08_fib_ema_dip_high_fix2r", "Fib(30-65%)+EMA/VWAP dip -> Next bar breaks dip high (Fixed 1:2 target)", dict(zone="fib_ema_confl", reclaim_mode="confirm_dip_high", exit_style="fixed_2r")),
        ("VP09_fib_ema_early_green_2r", "Fib(30-65%)+EMA/VWAP dip -> Early green reclaim close (TP1 2R+EMA9)", dict(zone="fib_ema_confl", reclaim_mode="green_after_dip", exit_style="tp1_2r_ema9")),
        ("VP10_fib_ema_early_green_sh", "Fib(30-65%)+EMA/VWAP dip -> Early green reclaim close (Swing High target)", dict(zone="fib_ema_confl", reclaim_mode="green_after_dip", exit_style="swing_high")),
        ("VP11_fib_ema_above_ema9_2r", "Fib(30-65%)+EMA/VWAP dip -> Green reclaim > EMA9 (TP1 2R+EMA9)", dict(zone="fib_ema_confl", reclaim_mode="green_above_ema9", exit_style="tp1_2r_ema9")),
        ("VP12_fib_ema_drypb50_dh_2r", "Fib+EMA + Quiet PB (<50% vol) -> Next bar breaks dip high (TP1 2R+EMA9)", dict(zone="fib_ema_confl", max_pb_vol_ratio=0.50, reclaim_mode="confirm_dip_high", exit_style="tp1_2r_ema9")),
        ("VP13_ema15_vwap_dip_high_2r", "Deep EMA15/VWAP dip -> Next bar breaks dip high (TP1 2R+EMA9)", dict(zone="ema15_vwap", reclaim_mode="confirm_dip_high", exit_style="tp1_2r_ema9")),
        ("VP14_ema9_or_fib_dh_2r", "ANY EMA9/15/VWAP or Fib(30-65%) dip -> Next bar breaks dip high (TP1 2R+EMA9)", dict(zone="ema9_or_fib", reclaim_mode="confirm_dip_high", exit_style="tp1_2r_ema9")),
        ("VP15_ema9_or_fib_dh_noBE", "ANY EMA9/15/VWAP or Fib(30-65%) dip -> Next bar breaks dip high (NO BE)", dict(zone="ema9_or_fib", reclaim_mode="confirm_dip_high", exit_style="tp1_2r_no_be")),
        ("VP16_ema9_or_fib_sh_half", "ANY EMA9/15/VWAP or Fib dip -> 50% Swing High + 50% EMA9 trail", dict(zone="ema9_or_fib", reclaim_mode="confirm_dip_high", exit_style="swing_high_half_trail")),
    ]

    pools_out: dict[str, dict] = {}
    for pool_name, pool_days in [
        ("V00_prod", pool_prod),
        ("V00_plus_giant_range", pool_plus_giant),
        ("V00_uncapped_all", pool_uncapped),
    ]:
        v_summaries = []
        v_trades: dict[str, list[dict]] = {}
        audit_table: list[dict] = []
        for vn, vd, kw in variant_defs:
            s, trs, aud = _sim_pullback_on_pool(pool_days, vn, vd, **kw)
            v_summaries.append(s)
            if vn in ("VP01_ema9_dip_high_2r", "VP05_fib_ema_dip_high_2r", "VP06_fib_ema_dip_high_sh", "VP14_ema9_or_fib_dh_2r", "VP15_ema9_or_fib_dh_noBE"):
                v_trades[vn] = trs
            if vn == "VP05_fib_ema_dip_high_2r":
                audit_table = aud

        # Also test Hybrid (blocked giant >=5.0% candles ONLY!)
        giant_only_variants = []
        for vn, vd, kw in [
            ("HYB_giant_fib_ema_dh_2r", "ONLY blocked >=5% Volscan giants -> Fib+EMA dip high break (TP1 2R+EMA9)", dict(zone="fib_ema_confl", reclaim_mode="confirm_dip_high", exit_style="tp1_2r_ema9", only_giant_range_ge=5.0)),
            ("HYB_giant_fib_ema_dh_sh", "ONLY blocked >=5% Volscan giants -> Fib+EMA dip high break (Swing High)", dict(zone="fib_ema_confl", reclaim_mode="confirm_dip_high", exit_style="swing_high", only_giant_range_ge=5.0)),
            ("HYB_giant_ema9_dh_noBE", "ONLY blocked >=5% Volscan giants -> EMA9/Fib dip high break (NO BE)", dict(zone="ema9_or_fib", reclaim_mode="confirm_dip_high", exit_style="tp1_2r_no_be", only_giant_range_ge=5.0)),
        ]:
            gs, gtrs, _ = _sim_pullback_on_pool(pool_days, vn, vd, **kw)
            gs["trades_list"] = gtrs
            giant_only_variants.append(gs)

        pools_out[pool_name] = {
            "baseline_direct": _baseline_summary(pool_days, f"{pool_name}_direct"),
            "variants": v_summaries,
            "giant_only_hybrid": giant_only_variants,
            "key_trades": v_trades,
            "stock_by_stock_audit": audit_table,
        }

    out = {
        "symbols_evaluated": len(groups),
        "pools": pools_out,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(out, indent=2))
    return out







