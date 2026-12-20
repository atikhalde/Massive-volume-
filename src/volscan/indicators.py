from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"timestamp", "symbol", "open", "high", "low", "close", "volume"}
MULTIDAY_TIMEFRAMES = {"1d", "1wk", "1mo", "d", "daily"}


def prepare_bars(bars: pd.DataFrame, timeframe: str | None = None) -> pd.DataFrame:
    """Validate, normalize and sort OHLCV bars. Timestamps should be candle-start times."""

    missing = REQUIRED_COLUMNS - set(bars.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    out = bars.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    if out["timestamp"].isna().any():
        raise ValueError("Some timestamps could not be parsed")
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["open", "high", "low", "close", "volume"])
    out = out[(out["volume"] >= 0) & (out["high"] >= out["low"]) & (out["open"] > 0) & (out["close"] > 0)]
    out["symbol"] = out["symbol"].astype(str).str.upper().str.strip()
    if timeframe is not None:
        out["timeframe"] = timeframe
    elif "timeframe" not in out:
        out["timeframe"] = "5m"
    out = out.sort_values(["symbol", "timeframe", "timestamp"], kind="stable")
    return out.reset_index(drop=True)


def add_features(bars: pd.DataFrame, config) -> pd.DataFrame:
    """Add no-lookahead relative volume, liquidity, candle quality, VWAP, ATR, EMAs & breakout columns."""

    df = prepare_bars(bars)
    gkeys = ["symbol", "timeframe"]
    df["session"] = df["timestamp"].dt.date
    df["clock_slot"] = df["timestamp"].dt.strftime("%H:%M")

    by_symbol = df.groupby(gkeys, sort=False, group_keys=False)

    df["prior_range_high"] = by_symbol["high"].transform(
        lambda s: s.shift(1).rolling(config.breakout_lookback, min_periods=config.breakout_lookback).max()
    )
    df["prior_range_low"] = by_symbol["low"].transform(
        lambda s: s.shift(1).rolling(config.breakout_lookback, min_periods=config.breakout_lookback).min()
    )

    # Same-time-of-day baseline across sessions, with a rolling-bar fallback for new history.
    same_slot = df.groupby(["symbol", "timeframe", "clock_slot"], sort=False)["volume"]
    same_slot_base = same_slot.transform(
        lambda s: s.shift(1).rolling(config.baseline_bars, min_periods=config.min_baseline_observations).median()
    )
    rolling_base = by_symbol["volume"].transform(
        lambda s: s.shift(1).rolling(config.baseline_bars, min_periods=config.min_baseline_observations).median()
    )
    df["volume_baseline"] = same_slot_base.fillna(rolling_base)
    df["rvol"] = df["volume"] / df["volume_baseline"].replace(0, np.nan)
    df["turnover"] = df["close"] * df["volume"]

    # Candle expansion & quality metrics (prevents flat dojis and upper-wick fakeouts)
    candle_range = (df["high"] - df["low"]).replace(0, np.nan)
    df["body_pct"] = (df["close"] - df["open"]) / df["open"]
    df["close_pos"] = (df["close"] - df["low"]) / candle_range
    sl_buf = float(getattr(config, "sl_buffer_pct", 0.0002))
    df["candle_risk_pct"] = (df["close"] - df["low"] * (1.0 - sl_buf)) / df["close"]

    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    df["price_volume"] = typical * df["volume"]
    session_keys = ["symbol", "timeframe", "session"]
    df["cum_pv"] = df.groupby(session_keys, sort=False)["price_volume"].cumsum()
    df["cum_volume"] = df.groupby(session_keys, sort=False)["volume"].cumsum()
    session_vwap = df["cum_pv"] / df["cum_volume"].replace(0, np.nan)

    # For daily/weekly/monthly bars, each session has 1 bar; use rolling 20-bar VWAP instead.
    is_multiday = df["timeframe"].astype(str).str.lower().isin(MULTIDAY_TIMEFRAMES)
    if is_multiday.any():
        roll_pv = by_symbol["price_volume"].transform(lambda s: s.rolling(20, min_periods=1).sum())
        roll_vol = by_symbol["volume"].transform(lambda s: s.rolling(20, min_periods=1).sum())
        rolling_vwap = roll_pv / roll_vol.replace(0, np.nan)
        df["vwap"] = np.where(is_multiday, rolling_vwap, session_vwap)
    else:
        df["vwap"] = session_vwap

    prev_close = by_symbol["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.groupby([df["symbol"], df["timeframe"]], sort=False).transform(
        lambda s: s.rolling(config.atr_period, min_periods=max(2, config.atr_period // 2)).mean()
    )
    df["prior_atr"] = by_symbol["atr"].shift(1)
    df["atr_mult"] = (df["high"] - df["low"]) / df["prior_atr"].replace(0, np.nan)

    # No-lookahead intraday session high before the current candle
    df["prior_session_high"] = df.groupby(session_keys, sort=False)["high"].transform(
        lambda s: s.shift(1).expanding().max()
    )
    df["is_session_high_break"] = df["close"] > (df["prior_session_high"] * (1 + config.breakout_buffer_pct))

    df["ema9"] = by_symbol["close"].transform(lambda s: s.ewm(span=9, adjust=False).mean())
    df["ema20"] = by_symbol["close"].transform(lambda s: s.ewm(span=20, adjust=False).mean())
    trail_span = max(2, int(getattr(config, "trail_ema_period", 9)))
    if trail_span == 9:
        df["trail_ema"] = df["ema9"]
    elif trail_span == 20:
        df["trail_ema"] = df["ema20"]
    else:
        df["trail_ema"] = by_symbol["close"].transform(
            lambda s: s.ewm(span=trail_span, adjust=False).mean()
        )
    df["breakout_line"] = df["prior_range_high"] * (1 + config.breakout_buffer_pct)
    df["is_breakout"] = df["close"] > df["breakout_line"]
    df["above_vwap"] = df["close"] > df["vwap"]
    df["ema_trend_ok"] = (df["close"] > df["ema9"]) & (df["ema9"] >= df["ema20"])
    return df


def qualify_signals(features: pd.DataFrame, config) -> pd.Series:
    """Apply all SIGACHI-style volume, liquidity, candle quality, trend and time filters."""

    valid = (
        features["rvol"].notna()
        & features["rvol"].ge(config.rvol_threshold)
        & features["is_breakout"]
        & features["close"].ge(config.min_close)
    )
    if config.min_volume > 0:
        valid &= features["volume"].ge(config.min_volume)
    if config.min_turnover > 0:
        valid &= features["turnover"].ge(config.min_turnover)
    if config.min_body_pct > 0:
        valid &= features["body_pct"].ge(config.min_body_pct)
    if config.min_close_pos > 0:
        valid &= features["close_pos"].notna() & features["close_pos"].ge(config.min_close_pos)
    if config.min_risk_pct > 0:
        valid &= features["candle_risk_pct"].ge(config.min_risk_pct)
    if config.max_risk_pct > 0:
        valid &= features["candle_risk_pct"].le(config.max_risk_pct)
    if getattr(config, "min_atr_mult", 0.0) > 0:
        valid &= features["atr_mult"].notna() & features["atr_mult"].ge(config.min_atr_mult)
    if config.require_above_vwap:
        valid &= features["above_vwap"]
    if getattr(config, "require_ema_trend", False):
        valid &= features["ema_trend_ok"]

    # Apply intraday-only filters (Day High breakout & entry time window) only on intraday timeframes.
    is_intraday = ~features["timeframe"].astype(str).str.lower().isin(MULTIDAY_TIMEFRAMES)
    if getattr(config, "require_session_high_break", False):
        valid &= (~is_intraday) | (features["prior_session_high"].notna() & features["is_session_high_break"])
    if config.entry_start_time:
        valid &= (~is_intraday) | (features["clock_slot"] >= config.entry_start_time)
    if config.entry_end_time:
        valid &= (~is_intraday) | (features["clock_slot"] <= config.entry_end_time)

    return valid
