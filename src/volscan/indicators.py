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


_DAILY_CONTEXT_COLUMNS = (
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


def _session_context_columns(daily_vol: pd.DataFrame, config, group_keys: list[str]) -> pd.DataFrame:
    """Add completed-prior-session context columns to a per-session table.

    Input rows are one per (group, session) with session_volume / session_turnover /
    session_high / session_low / session_close already aggregated. Every output value
    for session S is derived only from sessions < S (all rolled/shifted), so merging
    it onto session S rows is strictly no-lookahead — including when S's own daily
    bar is present in the source series.
    """
    dry_days = max(1, int(getattr(config, "dry_days", 5)))
    dry_base_days = max(dry_days + 1, int(getattr(config, "dry_baseline_days", 20)))
    by_sym_day = daily_vol.groupby(group_keys, sort=False)
    daily_vol["session_range_pct"] = (
        (daily_vol["session_high"] - daily_vol["session_low"]) / daily_vol["session_close"].replace(0, np.nan)
    )
    daily_vol["prev_day_range_pct"] = by_sym_day["session_range_pct"].shift(1)
    daily_vol["recent_daily_vol"] = by_sym_day["session_volume"].transform(
        lambda s: s.shift(1).rolling(dry_days, min_periods=min(2, dry_days)).mean()
    )
    daily_vol["recent_3d_daily_vol"] = by_sym_day["session_volume"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=2).mean()
    )
    daily_vol["baseline_daily_vol"] = by_sym_day["session_volume"].transform(
        lambda s: s.shift(1).rolling(dry_base_days, min_periods=min(5, dry_base_days)).mean()
    )
    daily_vol["prior_vol_dry_ratio"] = daily_vol["recent_daily_vol"] / daily_vol["baseline_daily_vol"].replace(0, np.nan)
    daily_vol["prior_vol_dry_ratio_3d"] = daily_vol["recent_3d_daily_vol"] / daily_vol["baseline_daily_vol"].replace(0, np.nan)
    daily_vol["avg_daily_turnover_cr"] = (
        by_sym_day["session_turnover"].transform(
            lambda s: s.shift(1).rolling(dry_base_days, min_periods=min(5, dry_base_days)).mean()
        )
        / 1e7
    )
    prev_d_close = by_sym_day["session_close"].shift(1)
    prev_6d_close = by_sym_day["session_close"].shift(6)
    prev_11d_close = by_sym_day["session_close"].shift(11)
    daily_vol["prev_day_close"] = prev_d_close
    daily_vol["prior_5d_return_pct"] = (prev_d_close - prev_6d_close) / prev_6d_close.replace(0, np.nan)
    daily_vol["prior_10d_return_pct"] = (prev_d_close - prev_11d_close) / prev_11d_close.replace(0, np.nan)
    d_ema10 = by_sym_day["session_close"].transform(lambda s: s.shift(1).ewm(span=10, adjust=False).mean())
    d_ema20 = by_sym_day["session_close"].transform(lambda s: s.shift(1).ewm(span=20, adjust=False).mean())
    daily_vol["daily_ema10_above_20"] = d_ema10.ge(d_ema20)
    prior_20d_hi = by_sym_day["session_high"].transform(lambda s: s.shift(1).rolling(20, min_periods=10).max())
    prior_20d_lo = by_sym_day["session_low"].transform(lambda s: s.shift(1).rolling(20, min_periods=10).min())
    daily_vol["pos_in_20d_range"] = (prev_d_close - prior_20d_lo) / (prior_20d_hi - prior_20d_lo).replace(0, np.nan)
    return daily_vol


def apply_daily_bars_context(features: pd.DataFrame, daily_bars: pd.DataFrame, config) -> pd.DataFrame:
    """Overlay live-parity daily context computed from true daily (1d) bars.

    Mirrors the live scanner (live_yahoo.compute_daily_context_from_daily_bars +
    scanner._apply_daily_context): prev-day range, dryness, avg turnover, prior
    returns etc. come from the daily series, whose H/L can differ slightly from
    5m aggregates (auction / sub-5m prints) and flip near-threshold filters.
    Only (symbol, session) rows present in `daily_bars` with at least one prior
    completed daily session are overlaid; everything else keeps the values already
    in `features` (intraday-aggregated), so callers without daily data are unaffected.
    Also sets `_daily_hist_days` (history gate used by qualify_signals) and recomputes
    volume-% / day-gain columns when they already exist on precomputed feature frames.
    """
    if features is None or len(features) == 0 or daily_bars is None or len(daily_bars) == 0:
        return features
    if "session" not in features.columns:
        return features
    daily = prepare_bars(daily_bars)
    if len(daily) == 0:
        return features
    daily = daily.copy()
    daily["session"] = daily["timestamp"].dt.date
    daily["turnover"] = daily["close"] * daily["volume"]
    sess = (
        daily.groupby(["symbol", "session"], sort=False)
        .agg(
            session_volume=("volume", "sum"),
            session_turnover=("turnover", "sum"),
            session_high=("high", "max"),
            session_low=("low", "min"),
            session_close=("close", "last"),
        )
        .reset_index()
        .sort_values(["symbol", "session"], kind="stable")
        .reset_index(drop=True)
    )
    sess = _session_context_columns(sess, config, ["symbol"])
    sess["_daily_hist_days"] = sess.groupby("symbol", sort=False).cumcount() + 1
    ctx = sess.set_index(["symbol", "session"])

    out = features.copy()
    idx = pd.MultiIndex.from_frame(out[["symbol", "session"]])
    if "prev_day_close" in ctx.columns:
        has_prior = ctx["prev_day_close"].reindex(idx).notna().to_numpy(dtype=bool)
    else:
        has_prior = np.zeros(len(out), dtype=bool)
    for col in _DAILY_CONTEXT_COLUMNS:
        if col not in out.columns or col not in ctx.columns:
            continue
        reindexed = ctx[col].reindex(idx)
        if col == "daily_ema10_above_20":
            vals = pd.to_numeric(reindexed, errors="coerce").to_numpy(dtype=float)
            mask = has_prior & ~np.isnan(vals)
            if mask.any():
                cur = pd.to_numeric(out[col], errors="coerce").fillna(0).to_numpy(dtype=float).copy()
                cur[mask] = vals[mask]
                out[col] = cur.astype(bool)
            continue
        vals = pd.to_numeric(reindexed, errors="coerce").to_numpy(dtype=float)
        mask = has_prior & ~np.isnan(vals)
        if mask.any():
            cur = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float).copy()
            cur[mask] = vals[mask]
            out[col] = cur
    if "_daily_hist_days" in ctx.columns:
        hist_vals = pd.to_numeric(ctx["_daily_hist_days"].reindex(idx), errors="coerce").to_numpy(dtype=float)
        if "_daily_hist_days" not in out.columns:
            out["_daily_hist_days"] = 0
        cur_hist = pd.to_numeric(out["_daily_hist_days"], errors="coerce").fillna(0).to_numpy(dtype=float).copy()
        mask_hist = ~np.isnan(hist_vals)
        if mask_hist.any():
            cur_hist[mask_hist] = hist_vals[mask_hist]
            out["_daily_hist_days"] = cur_hist
    if "bar_vol_pct_of_daily" in out.columns and "baseline_daily_vol" in out.columns:
        out["bar_vol_pct_of_daily"] = out["volume"] / out["baseline_daily_vol"].replace(0, np.nan)
    if "bar_vol_pct_of_recent_daily" in out.columns and "recent_daily_vol" in out.columns:
        out["bar_vol_pct_of_recent_daily"] = out["volume"] / out["recent_daily_vol"].replace(0, np.nan)
    if "day_gain_from_prev_close_pct" in out.columns and "prev_day_close" in out.columns:
        out["day_gain_from_prev_close_pct"] = (
            (out["close"] - out["prev_day_close"]) / out["prev_day_close"].replace(0, np.nan)
        )
    return out


def add_features(bars: pd.DataFrame, config, *, daily_bars: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add no-lookahead relative volume, liquidity, candle quality, VWAP, ATR, EMAs & breakout columns.

    When `daily_bars` (true 1d bars) are supplied, the completed-prior-session
    daily-context columns are overlaid from the daily series for live parity
    (see apply_daily_bars_context); otherwise they are aggregated from `bars`.
    """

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

    # Volume baseline: same-clock-slot median (default), rolling prior SMA, or Chartink inclusive SMA.
    base_mode = str(getattr(config, "volume_baseline_mode", "median")).lower().strip()
    min_obs = int(config.min_baseline_observations)
    if base_mode == "sma_inclusive":
        df["volume_baseline"] = by_symbol["volume"].transform(
            lambda s: s.rolling(config.baseline_bars, min_periods=min_obs).mean()
        )
    elif base_mode == "sma":
        df["volume_baseline"] = by_symbol["volume"].transform(
            lambda s: s.shift(1).rolling(config.baseline_bars, min_periods=min_obs).mean()
        )
    else:
        same_slot = df.groupby(["symbol", "timeframe", "clock_slot"], sort=False)["volume"]
        same_slot_base = same_slot.transform(
            lambda s: s.shift(1).rolling(config.baseline_bars, min_periods=min_obs).median()
        )
        rolling_base = by_symbol["volume"].transform(
            lambda s: s.shift(1).rolling(config.baseline_bars, min_periods=min_obs).median()
        )
        df["volume_baseline"] = same_slot_base.fillna(rolling_base)
    df["rvol"] = df["volume"] / df["volume_baseline"].replace(0, np.nan)
    df["turnover"] = df["close"] * df["volume"]

    # No-lookahead prior-days volume dryness, daily turnover tier & 5d pullback context
    daily_vol = (
        df.groupby(["symbol", "timeframe", "session"], sort=False)
        .agg(
            session_volume=("volume", "sum"),
            session_turnover=("turnover", "sum"),
            session_high=("high", "max"),
            session_low=("low", "min"),
            session_close=("close", "last"),
        )
        .reset_index()
    )
    daily_vol = _session_context_columns(daily_vol, config, gkeys)
    df = df.merge(
        daily_vol[["symbol", "timeframe", "session", *_DAILY_CONTEXT_COLUMNS]],
        on=["symbol", "timeframe", "session"],
        how="left",
    )
    if daily_bars is not None and len(daily_bars) > 0:
        df = apply_daily_bars_context(df, daily_bars, config)
    by_symbol = df.groupby(gkeys, sort=False, group_keys=False)
    df["bar_vol_pct_of_daily"] = df["volume"] / df["baseline_daily_vol"].replace(0, np.nan)
    df["bar_vol_pct_of_recent_daily"] = df["volume"] / df["recent_daily_vol"].replace(0, np.nan)
    df["day_gain_from_prev_close_pct"] = (
        (df["close"] - df["prev_day_close"]) / df["prev_day_close"].replace(0, np.nan)
    )

    # Candle expansion & quality metrics (prevents flat dojis and upper-wick fakeouts)
    candle_range = (df["high"] - df["low"]).replace(0, np.nan)
    df["body_pct"] = (df["close"] - df["open"]) / df["open"]
    df["candle_range_pct"] = (df["high"] - df["low"]) / df["low"].replace(0, np.nan)
    df["body_to_range"] = (df["close"] - df["open"]) / candle_range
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
    df["prior_atr_pct"] = df["prior_atr"] / prev_close.replace(0, np.nan)
    df["atr_mult"] = (df["high"] - df["low"]) / df["prior_atr"].replace(0, np.nan)

    # No-lookahead intraday session highs before the current candle:
    # always compute both full session high AND ex-open (09:30+) session high so dual-track runs in 1 pass.
    ex_open_until = str(getattr(config, "session_high_exclude_open_until", None) or "09:30")
    df["prior_session_high"] = df.groupby(session_keys, sort=False)["high"].transform(
        lambda s: s.shift(1).expanding().max()
    )
    sess_hi_ex_src = df["high"].where(df["clock_slot"] >= ex_open_until, np.nan)
    df["prior_session_high_ex_open"] = sess_hi_ex_src.groupby(
        [df["symbol"], df["timeframe"], df["session"]], sort=False
    ).transform(lambda s: s.shift(1).expanding().max())
    active_sess_hi = (
        df["prior_session_high_ex_open"]
        if getattr(config, "session_high_exclude_open_until", None)
        else df["prior_session_high"]
    )
    df["is_session_high_break"] = df["close"] > (active_sess_hi * (1 + config.breakout_buffer_pct))

    df["ema9"] = by_symbol["close"].transform(lambda s: s.ewm(span=9, adjust=False).mean())
    df["ema15"] = by_symbol["close"].transform(lambda s: s.ewm(span=15, adjust=False).mean())
    df["ema20"] = by_symbol["close"].transform(lambda s: s.ewm(span=20, adjust=False).mean())
    trail_span = max(2, int(getattr(config, "trail_ema_period", 9)))
    if trail_span == 9:
        df["trail_ema"] = df["ema9"]
    elif trail_span == 15:
        df["trail_ema"] = df["ema15"]
    elif trail_span == 20:
        df["trail_ema"] = df["ema20"]
    else:
        df["trail_ema"] = by_symbol["close"].transform(
            lambda s: s.ewm(span=trail_span, adjust=False).mean()
        )
    df["breakout_line"] = df["prior_range_high"] * (1 + config.breakout_buffer_pct)
    df["is_breakout"] = df["close"] > df["breakout_line"]
    df["above_vwap"] = df["close"] > df["vwap"]
    df["above_ema9_ema15"] = (df["close"] > df["ema9"]) & (df["close"] > df["ema15"])
    df["above_all3"] = df["above_vwap"] & df["above_ema9_ema15"]
    df["ema_trend_ok"] = df["above_ema9_ema15"] & (df["ema9"] >= df["ema20"])

    # No-lookahead First-Cross & Tight-Coil compression features
    prev_above_vwap = by_symbol["above_vwap"].shift(1).fillna(False).astype(bool)
    prev_above_all3 = by_symbol["above_all3"].shift(1).fillna(False).astype(bool)
    prev2_above_all3 = by_symbol["above_all3"].shift(2).fillna(False).astype(bool)
    df["prev_above_vwap"] = prev_above_vwap
    df["prev_above_all3"] = prev_above_all3
    df["first_cross_all3"] = df["above_all3"] & (~prev_above_all3)
    df["first2_cross_all3"] = df["above_all3"] & ((~prev_above_all3) | (~prev2_above_all3))

    # Count consecutive prior bars NOT above all 3 (EMA9, EMA15, VWAP) right before current bar (no lookahead).
    not_above = (~df["above_all3"]).to_numpy(dtype=bool)
    sym_ids = df["symbol"].to_numpy()
    tf_ids = df["timeframe"].to_numpy()
    bars_below = np.zeros(len(df), dtype=int)
    run = 0
    for idx in range(len(df)):
        if idx > 0 and (sym_ids[idx] != sym_ids[idx - 1] or tf_ids[idx] != tf_ids[idx - 1]):
            run = 0
        bars_below[idx] = run
        run = (run + 1) if not_above[idx] else 0
    df["bars_below_all3"] = bars_below

    # Count consecutive bars ABOVE all 3 (1 = strict first cross candle, 2 = 2nd bar, 3 = 3rd bar, etc.).
    bars_above = np.zeros(len(df), dtype=np.int32)
    above_arr = df["above_all3"].to_numpy(dtype=bool)
    sess_ids = df["session"].to_numpy()
    run_up = 0
    for idx in range(len(df)):
        if idx > 0 and (
            sym_ids[idx] != sym_ids[idx - 1]
            or tf_ids[idx] != tf_ids[idx - 1]
            or sess_ids[idx] != sess_ids[idx - 1]
        ):
            run_up = 0
        run_up = (run_up + 1) if above_arr[idx] else 0
        bars_above[idx] = run_up
    df["bars_above_all3"] = bars_above

    # Distance from candle low to top of the (EMA9, EMA15, VWAP) cluster: <= 0.0 means the candle literally crossed through!
    cluster_top = np.maximum(np.maximum(df["ema9"], df["ema15"]), df["vwap"])
    df["low_above_cluster_pct"] = (df["low"] - cluster_top) / df["close"].replace(0, np.nan)
    df["prior_day_high_ext_pct"] = (df["close"] - df["prior_session_high"]) / df["prior_session_high"].replace(0, np.nan)

    # Track whether this is the VERY FIRST triple-cross of the session (starting from 09:45+ so open noise is ignored).
    after_open_fc = (df["first_cross_all3"] & (df["clock_slot"] >= "09:45")).astype(int)
    fc_cum = after_open_fc.groupby([df["symbol"], df["timeframe"], df["session"]], sort=False).cumsum()
    df["is_first_cross_of_day"] = (after_open_fc == 1) & (fc_cum == 1)

    # Prior-bar session open change & VWAP slope (identifies flat sideways bases vs already-pumped spikes or falling knives)
    sess_open = df.groupby(session_keys, sort=False)["open"].transform("first")
    df["prior_day_chg_pct"] = (prev_close - sess_open) / sess_open.replace(0, np.nan)
    prev_vwap = by_symbol["vwap"].shift(1)
    vwap_6ago = by_symbol["vwap"].shift(7)
    df["vwap_slope_pct"] = (prev_vwap - vwap_6ago) / vwap_6ago.replace(0, np.nan)
    df["open_vs_prev_vwap_pct"] = (df["open"] - prev_vwap) / prev_vwap.replace(0, np.nan)
    df["swing_low_3"] = by_symbol["low"].transform(lambda s: s.rolling(3, min_periods=1).min())

    prev_ema9 = by_symbol["ema9"].shift(1)
    prev_ema15 = by_symbol["ema15"].shift(1)
    coil_hi = np.maximum(np.maximum(prev_ema9, prev_ema15), prev_vwap)
    coil_lo = np.minimum(np.minimum(prev_ema9, prev_ema15), prev_vwap)
    df["coil_spread_pct"] = (coil_hi - coil_lo) / prev_close.replace(0, np.nan)
    df["prev_coil_spread_pct"] = by_symbol["coil_spread_pct"].shift(1)
    df["prev_bar_rvol"] = by_symbol["rvol"].shift(1)
    df["prev_bar_high"] = by_symbol["high"].shift(1)
    df["prev_bar_vol"] = by_symbol["volume"].shift(1)
    df["vol_accel_ratio"] = df["volume"] / df["prev_bar_vol"].replace(0, np.nan)
    df["same_session_prev"] = df["session"] == by_symbol["session"].shift(1)
    df["prior_range_pct"] = (df["prior_range_high"] - df["prior_range_low"]) / prev_close.replace(0, np.nan)
    local_vol_base = by_symbol["volume"].transform(
        lambda s: s.shift(1).rolling(config.breakout_lookback, min_periods=3).mean()
    )
    df["local_rvol"] = df["volume"] / local_vol_base.replace(0, np.nan)
    return df


def qualify_signals(features: pd.DataFrame, config) -> pd.Series:
    """Apply all SIGACHI-style volume, liquidity, candle quality, trend and time filters."""

    valid = (
        features["rvol"].notna()
        & features["rvol"].ge(config.rvol_threshold)
        & features["close"].ge(config.min_close)
    )
    if getattr(config, "require_breakout", True):
        brk_line = features["prior_range_high"] * (1.0 + config.breakout_buffer_pct)
        valid &= brk_line.notna() & features["close"].gt(brk_line)
    if getattr(config, "require_first_cross_all3", False):
        max_fc_bars = max(1, int(getattr(config, "first_cross_max_bars", 1)))
        min_below = max(1, int(getattr(config, "first_cross_min_below_bars", 1)))
        if "bars_above_all3" in features.columns:
            valid &= (features["bars_above_all3"] >= 1) & (features["bars_above_all3"] <= max_fc_bars)
            if min_below > 1 and "bars_below_all3" in features.columns:
                if max_fc_bars == 1:
                    valid &= features["bars_below_all3"] >= min_below
                else:
                    bb_grp = features.groupby(["symbol", "timeframe"], sort=False)["bars_below_all3"]
                    bb_ok = features["bars_below_all3"] >= min_below
                    for lag in range(1, max_fc_bars):
                        bb_ok |= bb_grp.shift(lag).fillna(0) >= min_below
                    valid &= bb_ok
        elif max_fc_bars >= 2 and "first2_cross_all3" in features.columns:
            valid &= features["first2_cross_all3"]
        else:
            valid &= features["first_cross_all3"]
    max_low_clust = getattr(config, "max_low_above_cluster_pct", None)
    if max_low_clust is not None and "low_above_cluster_pct" in features.columns:
        valid &= features["low_above_cluster_pct"].notna() & features["low_above_cluster_pct"].le(max_low_clust)
    max_body = getattr(config, "max_body_pct", None)
    if max_body is not None and max_body > 0:
        valid &= features["body_pct"].le(max_body)
    max_crng = getattr(config, "max_candle_range_pct", None)
    if max_crng is not None and max_crng > 0:
        is_intraday_cr = ~features["timeframe"].astype(str).str.lower().isin(MULTIDAY_TIMEFRAMES)
        crng = (
            features["candle_range_pct"]
            if "candle_range_pct" in features.columns
            else (features["high"] - features["low"]) / features["low"].replace(0, np.nan)
        )
        valid &= (~is_intraday_cr) | (crng.notna() & crng.le(max_crng))
    max_rvol_val = getattr(config, "max_rvol", None)
    if max_rvol_val is not None and max_rvol_val > 0:
        valid &= features["rvol"].le(max_rvol_val)
    max_sh_ext = getattr(config, "max_session_high_ext_pct", None)
    if max_sh_ext is not None and "prior_day_high_ext_pct" in features.columns:
        is_intraday_sh = ~features["timeframe"].astype(str).str.lower().isin(MULTIDAY_TIMEFRAMES)
        valid &= (~is_intraday_sh) | (
            features["prior_day_high_ext_pct"].notna() & features["prior_day_high_ext_pct"].le(max_sh_ext)
        )
    if getattr(config, "only_first_cross_of_day", False) and "is_first_cross_of_day" in features.columns:
        valid &= features["is_first_cross_of_day"]
    if getattr(config, "require_flat_base_open", False) and "prior_day_chg_pct" in features.columns:
        valid &= features["prior_day_chg_pct"].notna() & features["prior_day_chg_pct"].between(-0.015, 0.020)
    if getattr(config, "require_vwap_non_falling", False) and "vwap_slope_pct" in features.columns:
        valid &= features["vwap_slope_pct"].notna() & features["vwap_slope_pct"].ge(-0.001)
    max_coil = getattr(config, "max_coil_spread_pct", None)
    two_bar = bool(getattr(config, "require_two_bar_escalation", False))
    if two_bar and "vol_accel_ratio" in features.columns:
        valid &= (
            features["same_session_prev"].fillna(False)
            & features["prev_bar_rvol"].notna()
            & features["prev_bar_rvol"].ge(float(getattr(config, "prev_bar_min_rvol", 3.0)))
            & features["vol_accel_ratio"].notna()
            & features["vol_accel_ratio"].ge(float(getattr(config, "min_vol_accel_ratio", 1.5)))
            & features["prev_bar_high"].notna()
            & features["close"].gt(features["prev_bar_high"])
        )
        if getattr(config, "require_prev_above_vwap", False) and "prev_above_vwap" in features.columns:
            valid &= features["prev_above_vwap"].fillna(False)
        if getattr(config, "require_prev_above_all3", False) and "prev_above_all3" in features.columns:
            valid &= features["prev_above_all3"].fillna(False)
    if max_coil is not None and max_coil > 0:
        is_intraday_coil = ~features["timeframe"].astype(str).str.lower().isin(MULTIDAY_TIMEFRAMES)
        coil_col = "prev_coil_spread_pct" if (two_bar and "prev_coil_spread_pct" in features.columns) else "coil_spread_pct"
        valid &= (~is_intraday_coil) | (features[coil_col].notna() & features[coil_col].le(max_coil))
    max_pr = getattr(config, "max_prior_range_pct", None)
    if max_pr is not None and max_pr > 0:
        valid &= features["prior_range_pct"].notna() & features["prior_range_pct"].le(max_pr)
    min_lrvol = getattr(config, "min_local_rvol", None)
    if min_lrvol is not None and min_lrvol > 0:
        valid &= features["local_rvol"].notna() & features["local_rvol"].ge(min_lrvol)
    max_lrvol = getattr(config, "max_local_rvol", None)
    if max_lrvol is not None and max_lrvol > 0 and "local_rvol" in features.columns:
        valid &= features["local_rvol"].notna() & features["local_rvol"].le(max_lrvol)
    if config.min_volume > 0:
        valid &= features["volume"].ge(config.min_volume)
    if config.min_turnover > 0:
        valid &= features["turnover"].ge(config.min_turnover)
    if config.min_body_pct > 0:
        valid &= features["body_pct"].ge(config.min_body_pct)
    min_b2r = getattr(config, "min_body_to_range", None)
    if min_b2r is not None and min_b2r > 0 and "body_to_range" in features.columns:
        valid &= features["body_to_range"].notna() & features["body_to_range"].ge(min_b2r)
    if config.min_close_pos > 0:
        valid &= features["close_pos"].notna() & features["close_pos"].ge(config.min_close_pos)
    if config.min_risk_pct > 0:
        valid &= features["candle_risk_pct"].ge(config.min_risk_pct)
    if config.max_risk_pct > 0:
        valid &= features["candle_risk_pct"].le(config.max_risk_pct)
    if getattr(config, "min_atr_mult", 0.0) > 0:
        valid &= features["atr_mult"].notna() & features["atr_mult"].ge(config.min_atr_mult)
    min_patr = getattr(config, "min_prior_atr_pct", None)
    if min_patr is not None and min_patr > 0 and "prior_atr_pct" in features.columns:
        valid &= features["prior_atr_pct"].notna() & features["prior_atr_pct"].ge(min_patr)
    if config.require_above_vwap:
        valid &= features["above_vwap"]
    if getattr(config, "require_above_ema9_ema15", True):
        valid &= features["above_ema9_ema15"]
    if getattr(config, "require_ema_trend", False):
        valid &= features["ema_trend_ok"]
    session_count = features.groupby(["symbol", "timeframe"], sort=False)["session"].transform("nunique")
    if "_daily_hist_days" in features.columns:
        session_count = np.maximum(session_count, features["_daily_hist_days"].fillna(0).astype(int))
    has_multiday_hist = session_count >= 6
    max_dry = getattr(config, "max_prior_vol_ratio", None)
    if max_dry is not None and max_dry > 0:
        # Enforce strictly whenever multi-day history (>= 6 sessions) is present; skip gracefully on 1-day samples.
        dry_mode = str(getattr(config, "dry_ratio_mode", "5d")).lower().strip()
        if dry_mode == "min_3d_5d" and "prior_vol_dry_ratio_3d" in features.columns:
            eff_dry = np.fmin(features["prior_vol_dry_ratio"], features["prior_vol_dry_ratio_3d"])
        else:
            eff_dry = features["prior_vol_dry_ratio"]
        dry_ok = eff_dry.notna() & eff_dry.le(max_dry)
        ov_rvol = getattr(config, "dry_override_min_rvol", None)
        ov_turn = getattr(config, "dry_override_min_turnover", None)
        ov_early_only = bool(getattr(config, "dry_override_early_only", False))
        ov_allowed_for_track = (not ov_early_only) or bool(getattr(config, "require_two_bar_escalation", False))
        if ov_allowed_for_track and ov_rvol is not None and ov_turn is not None and ov_rvol > 0 and ov_turn > 0:
            ov_ok = (
                features["rvol"].notna()
                & features["rvol"].ge(ov_rvol)
                & features["turnover"].ge(ov_turn)
            )
            ov_max_dry = getattr(config, "dry_override_max_ratio", None)
            if ov_max_dry is not None and ov_max_dry > 0:
                ov_ok &= eff_dry.notna() & eff_dry.le(ov_max_dry)
            ov_end = getattr(config, "dry_override_end_time", None)
            if ov_end and "clock_slot" in features.columns:
                is_intraday_ovt = ~features["timeframe"].astype(str).str.lower().isin(MULTIDAY_TIMEFRAMES)
                ov_ok &= (~is_intraday_ovt) | (features["clock_slot"] <= ov_end)
            dry_ok = dry_ok | ov_ok
        valid &= (~has_multiday_hist) | dry_ok
    min_bvd = getattr(config, "min_bar_vol_pct_of_daily", None)
    if min_bvd is not None and min_bvd > 0 and "bar_vol_pct_of_daily" in features.columns:
        valid &= (~has_multiday_hist) | (
            features["bar_vol_pct_of_daily"].notna() & features["bar_vol_pct_of_daily"].ge(min_bvd)
        )
    min_bvrd = getattr(config, "min_bar_vol_pct_of_recent_daily", None)
    if min_bvrd is not None and min_bvrd > 0 and "bar_vol_pct_of_recent_daily" in features.columns:
        valid &= (~has_multiday_hist) | (
            features["bar_vol_pct_of_recent_daily"].notna() & features["bar_vol_pct_of_recent_daily"].ge(min_bvrd)
        )
    max_adt = getattr(config, "max_avg_daily_turnover_cr", None)
    if max_adt is not None and max_adt > 0 and "avg_daily_turnover_cr" in features.columns:
        valid &= (~has_multiday_hist) | (
            features["avg_daily_turnover_cr"].notna() & features["avg_daily_turnover_cr"].le(max_adt)
        )
    min_adt = getattr(config, "min_avg_daily_turnover_cr", None)
    if min_adt is not None and min_adt > 0 and "avg_daily_turnover_cr" in features.columns:
        is_intraday_adt = ~features["timeframe"].astype(str).str.lower().isin(MULTIDAY_TIMEFRAMES)
        valid &= (~is_intraday_adt) | (~has_multiday_hist) | (
            features["avg_daily_turnover_cr"].notna() & features["avg_daily_turnover_cr"].ge(min_adt)
        )
    max_day_gain = getattr(config, "max_day_gain_from_prev_close_pct", None)
    if max_day_gain is not None and max_day_gain > 0 and "day_gain_from_prev_close_pct" in features.columns:
        is_intraday_dg = ~features["timeframe"].astype(str).str.lower().isin(MULTIDAY_TIMEFRAMES)
        has_prev_day = session_count >= 2
        valid &= (~is_intraday_dg) | (~has_prev_day) | (
            features["day_gain_from_prev_close_pct"].isna()
            | features["day_gain_from_prev_close_pct"].le(max_day_gain)
        )
    max_p5r = getattr(config, "max_prior_5d_return_pct", None)
    if max_p5r is not None and "prior_5d_return_pct" in features.columns:
        valid &= (~has_multiday_hist) | (
            features["prior_5d_return_pct"].notna() & features["prior_5d_return_pct"].le(max_p5r)
        )
    has_12d_hist = session_count >= 12
    min_p10r = getattr(config, "min_prior_10d_return_pct", None)
    if min_p10r is not None and "prior_10d_return_pct" in features.columns:
        valid &= (~has_12d_hist) | features["prior_10d_return_pct"].isna() | features["prior_10d_return_pct"].ge(min_p10r)
    if getattr(config, "require_daily_ema_uptrend", False) and "daily_ema10_above_20" in features.columns:
        valid &= (~has_12d_hist) | features["daily_ema10_above_20"].fillna(True)
    min_pos20 = getattr(config, "min_pos_in_20d_range", None)
    if min_pos20 is not None and "pos_in_20d_range" in features.columns:
        valid &= (~has_12d_hist) | features["pos_in_20d_range"].isna() | features["pos_in_20d_range"].ge(min_pos20)
    min_pdr = getattr(config, "min_prev_day_range_pct", None)
    if min_pdr is not None and min_pdr > 0 and "prev_day_range_pct" in features.columns:
        valid &= (~has_multiday_hist) | (
            features["prev_day_range_pct"].notna() & features["prev_day_range_pct"].ge(min_pdr)
        )
    max_ovw = getattr(config, "max_open_vs_vwap_pct", None)
    if max_ovw is not None and "open_vs_prev_vwap_pct" in features.columns:
        is_intraday_ov = ~features["timeframe"].astype(str).str.lower().isin(MULTIDAY_TIMEFRAMES)
        valid &= (~is_intraday_ov) | (
            features["open_vs_prev_vwap_pct"].notna() & features["open_vs_prev_vwap_pct"].le(max_ovw)
        )

    # Apply intraday-only filters (Day High breakout & entry time window) only on intraday timeframes.
    is_intraday = ~features["timeframe"].astype(str).str.lower().isin(MULTIDAY_TIMEFRAMES)
    if getattr(config, "require_session_high_break", False):
        sh_buf = getattr(config, "session_high_buffer_pct", None)
        eff_sh_buf = config.breakout_buffer_pct if sh_buf is None else float(sh_buf)
        use_ex_open = bool(getattr(config, "session_high_exclude_open_until", None))
        sh_col = (
            "prior_session_high_ex_open"
            if (use_ex_open and "prior_session_high_ex_open" in features.columns)
            else "prior_session_high"
        )
        sess_brk = features[sh_col] * (1.0 + eff_sh_buf)
        valid &= (~is_intraday) | (sess_brk.notna() & features["close"].gt(sess_brk))
    if config.entry_start_time:
        valid &= (~is_intraday) | (features["clock_slot"] >= config.entry_start_time)
    if config.entry_end_time:
        valid &= (~is_intraday) | (features["clock_slot"] <= config.entry_end_time)
    if getattr(config, "skip_lunch_window", False):
        valid &= (~is_intraday) | ~((features["clock_slot"] >= "12:30") & (features["clock_slot"] < "13:30"))
    max_vwap_ext = getattr(config, "max_vwap_ext_pct", None)
    if max_vwap_ext is not None and max_vwap_ext > 0:
        vwap_ext = (features["close"] - features["vwap"]) / features["vwap"].replace(0, np.nan)
        valid &= vwap_ext.notna() & vwap_ext.le(max_vwap_ext)

    return valid


def add_cumulative_ignition_columns(features: pd.DataFrame, config) -> pd.DataFrame:
    """Add rolling cumulative-ignition columns for the 1m "grind" track.

    For each bar (within its symbol/timeframe group, same-session only):
    - ``cum_window_low``: min low over the last ``cum_window_bars`` bars
      (structural coil base used for gain measurement and the stop anchor).
    - ``cum_gain_pct``: close / cum_window_low - 1 over that window.
    - ``cum_vol_share``: window volume / recent (5d avg) daily volume.
    - ``cum_turnover``: window turnover sum (rupees).
    - ``coil_range_pre``: (max high - min low) / min low over the
      ``cum_coil_lookback_bars`` bars immediately BEFORE the window
      (the quiet base the grind emerges from).

    Windows/coil ranges that cross a session boundary are NaN (never fires
    on the first bars of a session using yesterday's prices). Mutates and
    returns ``features``; callers should pass a copy when the frame is shared.
    """

    feats = features
    if len(feats) == 0:
        return feats
    window = max(2, int(getattr(config, "cum_window_bars", 6)))
    coil_lb = max(2, int(getattr(config, "cum_coil_lookback_bars", 12)))
    keys = ["symbol", "timeframe"]
    grp = feats.groupby(keys, sort=False)

    feats["cum_window_low"] = grp["low"].transform(
        lambda s: s.rolling(window, min_periods=window).min()
    )
    feats["cum_gain_pct"] = feats["close"] / feats["cum_window_low"].replace(0, np.nan) - 1.0

    roll_vol = grp["volume"].transform(lambda s: s.rolling(window, min_periods=window).sum())
    # Denominator: recent (5d) daily vol, falling back per-row to baseline (20d)
    # daily vol when recent is missing/zero (e.g. context hiccups) so the
    # cumulative track degrades gracefully instead of going permanently blind.
    denom = None
    if "recent_daily_vol" in feats.columns:
        denom = feats["recent_daily_vol"]
    if "baseline_daily_vol" in feats.columns:
        base_d = feats["baseline_daily_vol"]
        denom = base_d if denom is None else denom.where(denom.notna() & (denom > 0), base_d)
    if denom is not None:
        feats["cum_vol_share"] = roll_vol / denom.replace(0, np.nan)
    else:
        feats["cum_vol_share"] = np.nan

    if "turnover" in feats.columns:
        feats["cum_turnover"] = grp["turnover"].transform(
            lambda s: s.rolling(window, min_periods=window).sum()
        )
    else:
        feats["cum_turnover"] = np.nan

    feats["_cum_coil_hi"] = grp["high"].transform(
        lambda s: s.rolling(coil_lb, min_periods=coil_lb).max()
    )
    feats["_cum_coil_lo"] = grp["low"].transform(
        lambda s: s.rolling(coil_lb, min_periods=coil_lb).min()
    )
    grp2 = feats.groupby(keys, sort=False)
    coil_hi = grp2["_cum_coil_hi"].shift(window)
    coil_lo = grp2["_cum_coil_lo"].shift(window)
    feats["coil_range_pre"] = (coil_hi - coil_lo) / coil_lo.replace(0, np.nan)
    feats = feats.drop(columns=["_cum_coil_hi", "_cum_coil_lo"])

    if "session" in feats.columns:
        # Window must lie entirely inside the current session.
        sess_at_window_start = grp["session"].shift(window - 1)
        same_window = (sess_at_window_start == feats["session"]).fillna(False)
        for col in ("cum_window_low", "cum_gain_pct", "cum_vol_share", "cum_turnover"):
            feats.loc[~same_window, col] = np.nan
        # Coil range must also lie inside the current session.
        sess_at_coil_start = grp["session"].shift(window + coil_lb - 1)
        same_coil = (sess_at_coil_start == feats["session"]).fillna(False)
        feats.loc[~same_coil, "coil_range_pre"] = np.nan
    return feats


def cumulative_ignition_mask(features: pd.DataFrame, config) -> pd.Series:
    """Cumulative (multi-bar grind) ignition gates on top of ``qualify_signals``.

    Requires the rolling columns from ``add_cumulative_ignition_columns``:
    enough cumulative gain off the coil base, enough cumulative volume and
    turnover, a quiet pre-window coil, and a fresh session-high break.
    """

    idx = features.index

    def _col(name: str) -> pd.Series:
        if name in features.columns:
            return features[name]
        return pd.Series(np.nan, index=idx, dtype=float)

    sh_col = (
        "prior_session_high_ex_open"
        if "prior_session_high_ex_open" in features.columns
        else "prior_session_high"
    )
    dayhigh_buf = float(getattr(config, "cum_dayhigh_buffer_pct", 0.003))
    mask = (
        _col("cum_gain_pct").ge(float(getattr(config, "cum_min_gain_pct", 0.018)))
        & _col("cum_vol_share").ge(float(getattr(config, "cum_min_vol_share", 0.08)))
        & _col("cum_turnover").ge(float(getattr(config, "cum_min_turnover", 3_000_000.0)))
        & _col("coil_range_pre").notna()
        & _col("coil_range_pre").le(float(getattr(config, "coil_max_range_pct", 0.012)))
        & _col(sh_col).notna()
        & features["close"].gt(_col(sh_col) * (1.0 + dayhigh_buf))
    )
    return mask.fillna(False)
