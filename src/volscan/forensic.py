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
    """Round 3 Early-Ignition Background-Edge Sweep (I00-I35) on full NSE 5m universe."""
    total_symbols = int(bars["symbol"].astype(str).str.upper().str.strip().nunique())
    h25 = StrategyConfig(min_prev_day_range_pct=None, enable_early_escalation_track=False)

    # Base Early-Ignition Bar-#1 template (derived directly from 2,458-stock forensic findings)
    ebase = replace(
        h25,
        rvol_threshold=15.0,
        dry_ratio_mode="min_3d_5d",
        max_prior_vol_ratio=0.65,
        min_turnover=2_000_000.0,          # ₹20L floor (relative daily-vol shock does the real institutional sizing!)
        min_bar_vol_pct_of_recent_daily=0.15,  # >= 15% of 5d avg FULL-DAY volume in ONE 5m candle!
        min_body_pct=0.010,
        min_close_pos=0.65,
        min_atr_mult=5.0,
        breakout_buffer_pct=0.005,
        require_session_high_break=True,
        session_high_exclude_open_until="09:30",
        session_high_buffer_pct=0.000,
        require_ema_trend=False,           # Don't block flat/pulled-back coils where EMA9 < EMA20 on bar #1!
        require_first_cross_all3=True,
        first_cross_max_bars=1,
        max_coil_spread_pct=0.007,
        max_risk_pct=0.036,
        enforce_entry_risk_cap=True,
        entry_mode="confirm_high",
        momentum_timeout_bars=12,
        momentum_min_r=1.0,
        max_trades_per_day=3,
    )

    # Single-pass feature precomputation across all NSE symbols (100x faster than 36 full runs!)
    tf_series = bars["timeframe"].astype(str) if "timeframe" in bars.columns else pd.Series("5m", index=bars.index)
    sym_series = bars["symbol"].astype(str).str.upper().str.strip()
    precomp_exop: list[tuple[str, str, pd.DataFrame]] = []
    precomp_full: list[tuple[str, str, pd.DataFrame]] = []
    cand_syms: set[str] = set()
    for (sym, tf), raw_grp in bars.groupby([sym_series, tf_series], sort=False):
        if len(raw_grp) < 2:
            continue
        g_ex = add_features(raw_grp, ebase)
        if len(g_ex) < 2:
            continue
        has_cand = bool(
            (
                (g_ex["rvol"] >= 14.5)
                & (g_ex["turnover"] >= 4_500_000.0)
                & (g_ex["atr_mult"] >= 3.2)
                & g_ex["above_all3"]
            ).any()
        )
        if not has_cand and str(sym) not in EXPLOSIVE_GOLD:
            continue
        cand_syms.add(str(sym))
        precomp_exop.append((sym, tf, g_ex))
        g_fu = g_ex.copy()
        g_fu["prior_session_high"] = g_fu.groupby("session", sort=False)["high"].transform(
            lambda s: s.shift(1).expanding().max()
        )
        precomp_full.append((sym, tf, g_fu))
    sub = bars.head(1)  # unused when precomputed_groups is passed

    # Precision 2-Bar Escalation base (J20 winner + fixed 0.5% breakout buffer so ARROWGREEN 12:20's +0.973% passes!)
    esc = replace(
        h25,
        require_two_bar_escalation=True,
        prev_bar_min_rvol=3.0,
        min_vol_accel_ratio=1.5,
        rvol_threshold=15.0,
        dry_ratio_mode="min_3d_5d",
        max_prior_vol_ratio=0.65,
        min_turnover=5_000_000.0,              # ₹50L+ institutional escalation
        min_bar_vol_pct_of_recent_daily=0.40,  # 40%+ of 5-day avg daily volume in ONE 5m bar!
        min_prev_day_range_pct=0.020,          # Prior day range >= 2.0% (elastic stock!)
        min_body_pct=0.015,
        min_close_pos=0.65,
        min_atr_mult=3.5,
        breakout_buffer_pct=0.005,             # 0.5% above prior 12-bar high (prevents clipping ARROWGREEN 12:20 +0.97%!)
        require_session_high_break=True,
        session_high_exclude_open_until="09:30",
        session_high_buffer_pct=0.005,
        require_ema_trend=True,
        require_first_cross_all3=True,
        first_cross_max_bars=4,
        max_coil_spread_pct=0.007,             # Bar T-1's coil spread <= 0.7%
        max_risk_pct=0.045,                    # Admits NRAIL 14:20 (4.37%), SPMLINFRA (3.21%), ARROWGREEN (2.35%), SIGACHI (2.04%), CENTENKA (2.27%)!
        enforce_entry_risk_cap=True,
        entry_mode="close",                    # Enter at T0+1 CLOSE — 1 FULL BAR EARLIER than H25!
        momentum_timeout_bars=12,
        momentum_min_r=1.0,
        max_trades_per_day=3,
    )

    variants: list[tuple[str, StrategyConfig]] = [
        # Control & J01 benchmark
        ("K00_H25_control", h25),
        ("K01_H25_pdr20", replace(h25, min_prev_day_range_pct=0.020)),

        # Block A: Precision 2-Bar Escalation CLOSE (T0+1 close — 1 BAR EARLIER than H25!)
        ("K02_ESC_bv40_r45_brk05", esc),
        ("K03_ESC_bv40_r45_brk05_cap5", replace(esc, max_trades_per_day=5)),
        ("K04_ESC_bv40_r40_brk05", replace(esc, max_risk_pct=0.040)),
        ("K05_ESC_bv40_r48_brk05_cap5", replace(esc, max_risk_pct=0.048, max_trades_per_day=5)),
        ("K06_ESC_bv40_r45_brk00_cap5", replace(esc, breakout_buffer_pct=0.000, max_trades_per_day=5)),
        ("K07_ESC_bv35_r45_brk05_cap5", replace(esc, min_bar_vol_pct_of_recent_daily=0.35, max_trades_per_day=5)),
        ("K08_ESC_bv50_r45_brk05_cap5", replace(esc, min_bar_vol_pct_of_recent_daily=0.50, max_trades_per_day=5)),
        ("K09_ESC_bv40_r45_adt25_cap5", replace(esc, max_avg_daily_turnover_cr=25.0, max_trades_per_day=5)),
        ("K10_ESC_bv40_r45_atr40_cap5", replace(esc, min_atr_mult=4.0, max_trades_per_day=5)),
        ("K11_ESC_bv40_r45_cpos70_cap5", replace(esc, min_close_pos=0.70, max_trades_per_day=5)),
        ("K12_ESC_bv40_r45_abv3_cap5", replace(esc, first_cross_max_bars=3, max_trades_per_day=5)),
        ("K13_ESC_bv40_r45_acc18_cap5", replace(esc, min_vol_accel_ratio=1.8, max_trades_per_day=5)),
        ("K14_ESC_bv40_r45_pr5_cap5", replace(esc, prev_bar_min_rvol=5.0, max_trades_per_day=5)),
        ("K15_ESC_bv40_r45_t60L_cap5", replace(esc, min_turnover=6_000_000.0, max_trades_per_day=5)),
        ("K16_ESC_bv40_r45_fullDH05_cap5", replace(esc, session_high_exclude_open_until=None, session_high_buffer_pct=0.005, max_trades_per_day=5)),
        ("K17_ESC_bv40_r45_fullDH10_cap5", replace(esc, session_high_exclude_open_until=None, session_high_buffer_pct=0.010, max_trades_per_day=5)),
        ("K18_ESC_bv35_r45_fullDH05_adt25_cap5", replace(esc, min_bar_vol_pct_of_recent_daily=0.35, session_high_exclude_open_until=None, session_high_buffer_pct=0.005, max_avg_daily_turnover_cr=25.0, max_trades_per_day=5)),
        ("K19_ESC_bv40_r45_atr40_cpos70_adt25", replace(esc, min_atr_mult=4.0, min_close_pos=0.70, max_avg_daily_turnover_cr=25.0, max_trades_per_day=5)),
        ("K20_ESC_bv40_r45_be075_cap5", replace(esc, be_trigger_r=0.75, max_trades_per_day=5)),
        ("K21_ESC_bv40_r45_tp1_15_cap5", replace(esc, tp1_rr=1.5, max_trades_per_day=5)),
        ("K22_ESC_bv40_r45_bv20d10_cap5", replace(esc, min_bar_vol_pct_of_daily=0.10, max_trades_per_day=5)),
        ("K23_ESC_bv20d15_r45_brk05_cap5", replace(esc, min_bar_vol_pct_of_recent_daily=None, min_bar_vol_pct_of_daily=0.15, max_trades_per_day=5)),

        # Block B: Surgical Upgrades ON TOP OF H25 (confirm_high, testing min_3d_5d dry + pdr20 + adt25 + bv5d + risk)
        ("K24_H25_pdr20_min35", replace(h25, min_prev_day_range_pct=0.020, dry_ratio_mode="min_3d_5d")),
        ("K25_H25_pdr20_min35_brk05_sh05", replace(h25, min_prev_day_range_pct=0.020, dry_ratio_mode="min_3d_5d", breakout_buffer_pct=0.005, session_high_buffer_pct=0.005)),
        ("K26_H25_pdr20_min35_atr45", replace(h25, min_prev_day_range_pct=0.020, dry_ratio_mode="min_3d_5d", min_atr_mult=4.5)),
        ("K27_H25_pdr20_min35_atr45_brk08", replace(h25, min_prev_day_range_pct=0.020, dry_ratio_mode="min_3d_5d", min_atr_mult=4.5, breakout_buffer_pct=0.008, session_high_buffer_pct=0.008)),
        ("K28_H25_pdr20_min35_adt25", replace(h25, min_prev_day_range_pct=0.020, dry_ratio_mode="min_3d_5d", max_avg_daily_turnover_cr=25.0)),
        ("K29_H25_pdr20_min35_t50L_bv40", replace(h25, min_prev_day_range_pct=0.020, dry_ratio_mode="min_3d_5d", min_turnover=5_000_000.0, min_bar_vol_pct_of_recent_daily=0.40)),
        ("K30_H25_pdr20_min35_t50L_bv40_atr45_brk08", replace(h25, min_prev_day_range_pct=0.020, dry_ratio_mode="min_3d_5d", min_turnover=5_000_000.0, min_bar_vol_pct_of_recent_daily=0.40, min_atr_mult=4.5, breakout_buffer_pct=0.008, session_high_buffer_pct=0.008)),
        ("K31_H25_pdr20_min35_t50L_bv40_atr45_r38", replace(h25, min_prev_day_range_pct=0.020, dry_ratio_mode="min_3d_5d", min_turnover=5_000_000.0, min_bar_vol_pct_of_recent_daily=0.40, min_atr_mult=4.5, max_risk_pct=0.038)),
        ("K32_H25_pdr20_min35_t50L_bv40_adt25_r38", replace(h25, min_prev_day_range_pct=0.020, dry_ratio_mode="min_3d_5d", min_turnover=5_000_000.0, min_bar_vol_pct_of_recent_daily=0.40, max_avg_daily_turnover_cr=25.0, max_risk_pct=0.038)),
        ("K33_H25_pdr20_abv6", replace(h25, min_prev_day_range_pct=0.020, require_first_cross_all3=True, first_cross_max_bars=6)),
        ("K34_H25_pdr20_min35_abv5_brk08_atr45", replace(h25, min_prev_day_range_pct=0.020, dry_ratio_mode="min_3d_5d", require_first_cross_all3=True, first_cross_max_bars=5, breakout_buffer_pct=0.008, session_high_buffer_pct=0.008, min_atr_mult=4.5)),
        ("K35_H25_CLOSE_pdr20_bv40_min35", replace(h25, entry_mode="close", min_prev_day_range_pct=0.020, dry_ratio_mode="min_3d_5d", min_bar_vol_pct_of_recent_daily=0.40)),
    ]

    results = [
        _eval_early_variant(
            sub,
            name,
            c,
            precomputed_groups=precomp_full if c.session_high_exclude_open_until is None else precomp_exop,
        )
        for name, c in variants
    ]
    out = {
        "total_symbols": total_symbols,
        "candidate_symbols": len(cand_syms),
        "variants": results,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(out, indent=2))
    return out

