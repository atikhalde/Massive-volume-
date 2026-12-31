from dataclasses import dataclass, replace


@dataclass(frozen=True)
class StrategyConfig:
    """Dual-Track SIGACHI Massive-Volume Early-Ignition & Institutional Surge Engine."""

    # Signal detection — Core Institutional Surge (K01: H25 + Prior-Day Range Elasticity >= 2.0%)
    rvol_threshold: float = 15.0           # Massive 5m volume surge (>= 15x SMA(50); UNCAPPED so 30x-100x SIGACHI blasts fire!)
    max_rvol: float | None = None          # Never cap massive volume (SIGACHI was 98.9x!)
    breakout_lookback: int = 12            # Prior 12 bars (1h on 5m) consolidation range
    baseline_bars: int = 50                # 50-bar rolling volume baseline (~4h intraday SMA50)
    volume_baseline_mode: str = "sma"      # 'sma' (prior 50 bars), 'sma_inclusive' (Chartink), or 'median'
    min_baseline_observations: int = 3
    dry_days: int = 5                      # Recent completed days checked for dry volume
    dry_baseline_days: int = 20            # Reference daily volume baseline window (days)
    dry_ratio_mode: str = "5d"             # '5d' (5d/20d) or 'min_3d_5d' (min of 3d/20d & 5d/20d)
    max_prior_vol_ratio: float | None = 0.65  # Prior 5d avg daily vol <= 65% of 20d avg (dead-quiet base before SIGACHI blast)
    min_bar_vol_pct_of_daily: float | None = None         # Optional: 5m bar vol >= X fraction of 20d avg FULL-DAY vol (e.g. 0.05 = 5%)
    min_bar_vol_pct_of_recent_daily: float | None = None  # Optional: 5m bar vol >= X fraction of 5d avg FULL-DAY vol (e.g. 0.40 = 40%)
    max_avg_daily_turnover_cr: float | None = None        # Optional: cap normal 20d avg daily turnover in ₹ Cr (focus on thin/sleepy rockets)
    max_prior_5d_return_pct: float | None = None          # Optional: require prior 5-day return <= cap (e.g. 0.02 = quiet/pulled-back base)
    min_prev_day_range_pct: float | None = 0.020          # Prior-day (H-L)/C >= 2.0% (proven background elasticity filter: eliminates sluggish duds!)
    require_two_bar_escalation: bool = False              # Single-track 2-bar Coil->Ignition->Escalation mode
    min_vol_accel_ratio: float = 1.5                      # When require_two_bar_escalation=True: cur vol >= X * prev vol
    prev_bar_min_rvol: float = 3.0                        # When require_two_bar_escalation=True: prev ignition bar rvol >= X
    enable_early_escalation_track: bool = True            # Dual-track: also fire Track A (2-Bar Coiled Escalation at T0+1 CLOSE — 1 bar earlier!)
    enable_bar1_ignition: bool = False                    # Optional Track 0: 1st accumulation candle emerging out of tight coil (enabled live by default)
    enable_1m_ignition_aggressive: bool = False           # Optional ADDITIONAL alert: 1m ignition-candle CLOSE entry (1m bars only; original 5m tracks untouched)
    enable_1m_ignition_confirmed: bool = False            # Optional ADDITIONAL alert: 1m ignition + NEXT-1m high-break confirmation (1m bars only; original 5m tracks untouched)
    enable_1m_ignition_cum: bool = False                  # Optional ADDITIONAL alert: 1m CUMULATIVE (multi-bar grind) ignition at detection-bar CLOSE (1m bars only; original 5m tracks untouched)
    cum_window_bars: int = 6                              # Cumulative ignition: rolling window (1m bars) for gain/volume/turnover aggregation
    cum_coil_lookback_bars: int = 12                      # Cumulative ignition: quiet-coil bars immediately before the window
    cum_min_gain_pct: float = 0.018                       # Cumulative ignition: close >= window-low * (1 + this)  (e.g. 0.018 = +1.8%)
    cum_min_vol_share: float = 0.08                       # Cumulative ignition: window volume >= X * recent (5d avg) daily volume
    cum_min_turnover: float = 3_000_000.0                 # Cumulative ignition: window turnover >= ₹30L
    coil_max_range_pct: float = 0.012                     # Cumulative ignition: pre-window coil range <= 1.2%
    cum_dayhigh_buffer_pct: float = 0.003                 # Cumulative ignition: close > prior session high * (1 + this)
    dry_override_min_rvol: float | None = None            # Optional News/Monster Reversal Override: bypass dry_ratio when RVOL >= X AND Turnover >= Y
    dry_override_min_turnover: float | None = None        # Optional News/Monster Reversal Override min rupee turnover (e.g. 50_000_000 = ₹5 Cr)
    dry_override_max_ratio: float | None = None           # Optional upper cap on dry_ratio even under override (e.g. 2.0x)
    dry_override_early_only: bool = False                 # When True, override applies ONLY to Track A (tight-coil 2-bar escalation), not Core
    dry_override_end_time: str | None = None              # Optional HH:MM cutoff for override (e.g. '12:30' morning coil only)
    min_close: float = 20.0                # Ignore sub-₹20 penny stocks (avoids wide tick-spread slippage > 0.25%/tick)
    min_volume: float = 0.0                # Liquidity enforced via min_turnover so ₹400+ stocks aren't penalized
    min_turnover: float = 10_000_000.0     # Minimum candle rupee turnover (₹1.0 Crore institutional surge)
    min_avg_daily_turnover_cr: float | None = 0.50  # Min 20d avg daily turnover ₹0.50 Cr (blocks dead illiquid microcaps)
    max_day_gain_from_prev_close_pct: float | None = 0.14  # Block entries already > +14% vs prev close (avoids 15-20% upper-circuit MIS blocks)
    intraday_only_universe: bool = True    # Exclude all non-intraday stocks (T2T/BE/BZ/ASM/GSM/ESM/2%-5% circuit bands)
    min_circuit_band_pct: float = 10.0     # Minimum NSE daily price band % (drops 2% & 5% circuit-locked stocks; keeps 10%, 20% & F&O No-Band)
    breakout_buffer_pct: float = 0.015     # Decisive breakout: close clears prior 12-bar high & Day High by >= 1.5%
    min_body_pct: float = 0.015            # Explosive green body: (close - open) / open >= 1.5%
    max_body_pct: float | None = None      # Do not cap explosive green breakout candles
    max_candle_range_pct: float | None = 0.05  # Max single-candle (H-L)/L range 5.0%: blocks climax blowoffs (e.g. FINEORG 6.3%, 0% WR >=6%)
    min_body_to_range: float | None = 0.50 # Candle purity: (close - open)/(high - low) >= 50% (blocks two-sided climax spinning-tops)
    min_close_pos: float = 0.70            # Close in top 30% of candle (minimal upper wick)
    min_risk_pct: float = 0.010            # Min SL distance 1.0% (filters flat/tight chop)
    max_risk_pct: float = 0.032            # Max SL distance 3.2% (blocks wide >3.2% overextended top-tick chases)
    min_atr_mult: float = 5.0              # Sudden expansion >= 5x prior ATR out of quiet coil
    min_prior_atr_pct: float | None = 0.0020  # Prior 14-bar ATR >= 0.20% of price (avoids dead illiquid ticks with spoofed atr_mult)
    min_prior_10d_return_pct: float | None = 0.0  # Track B Core only: prior completed 10d return >= 0% (avoids downtrend overhead supply)
    require_daily_ema_uptrend: bool = False        # Optional multi-day trend guard: prior completed daily EMA10 >= EMA20 (Core only)
    min_pos_in_20d_range: float | None = None      # Optional multi-day position guard: prior close in upper part of 20d range
    max_local_rvol: float | None = None            # Optional cap on local_rvol vs prior 12 bars (blocks isolated lunch block prints)
    require_prev_above_vwap: bool = False          # Optional Track A guard: Bar #1 already closed above session VWAP
    require_prev_above_all3: bool = False          # Optional Track A guard: Bar #1 already closed above VWAP + EMA9 + EMA15
    require_session_high_break: bool = True  # Must break fresh intraday Day High (zero overhead supply)
    session_high_buffer_pct: float | None = None  # Defaults to breakout_buffer_pct (+1.5% clear Day High break)
    session_high_exclude_open_until: str | None = None  # Optional HH:MM (e.g. '09:30') to ignore opening-noise spike in Day High
    max_session_high_ext_pct: float | None = None # No artificial Day High upper cap
    max_open_vs_vwap_pct: float | None = None     # Optional anti-late-entry cap: (bar open - prev_vwap)/prev_vwap <= cap
    require_above_vwap: bool = True        # Entry candle must close above session VWAP (or 20-bar VWAP on 1d)
    require_above_ema9_ema15: bool = True  # Entry candle must close above both EMA9 and EMA15
    require_ema_trend: bool = True         # Close > EMA9 >= EMA20 upward momentum alignment
    require_first_cross_all3: bool = False # Allow bar #2/#3 explosive confirmation (e.g. SIGACHI 14:25 98.9x blast)
    first_cross_min_below_bars: int = 1    # Minimum prior consecutive bars not above all 3 before first cross
    first_cross_max_bars: int = 1          # Used when require_first_cross_all3=True
    only_first_cross_of_day: bool = False  # Optional: restrict to very first triple-cross of the session
    require_flat_base_open: bool = False   # Optional: require prior close within [-1.5%, +2.0%] of session open
    require_vwap_non_falling: bool = False # Optional: require session VWAP flat/rising vs 6 bars ago
    require_breakout: bool = True          # Require close > prior_range_high * (1 + breakout_buffer_pct)
    max_coil_spread_pct: float | None = 0.008  # Tight-coil guard: prior-bar (EMA9, EMA15, VWAP) spread <= 0.8%
    max_prior_range_pct: float | None = None   # Optional max prior consolidation range (high-low)/close
    min_local_rvol: float | None = None        # Optional min volume vs prior 12-bar quiet coil average
    max_low_above_cluster_pct: float | None = None  # Optional max (low - max(EMA9,EMA15,VWAP))/close
    entry_start_time: str | None = "10:00" # Entry allowed only after 10:00 IST
    entry_end_time: str | None = "14:30"   # Skip late-session exhaustion (14:35-15:30)
    skip_lunch_window: bool = True         # Skip 12:30-13:30 IST lunchtime chop
    max_vwap_ext_pct: float | None = 0.035 # Avoid chasing candles already > 3.5% extended above VWAP
    atr_period: int = 14

    # Execution & Fast 5-15 Bar Quick-Move Risk Rules (confirm_high, Hybrid 2.5% SL cap, BE @ +1R, 12-bar timeout, 15:10 EOD, max 3/day)
    entry_mode: str = "confirm_high"       # 'confirm_high' (next bar breaks signal high), 'close', or 'pullback_mid'
    sl_mode: str = "candle_low"            # 'candle_low' (proven best), 'candle_mid', or 'ema9'
    sl_buffer_pct: float = 0.0002          # 0.02% buffer below signal candle low
    max_sl_pct: float | None = 0.025       # Hybrid SL cap: keep structural candle_low when <= 2.5%, cap oversized bars at 2.5%
    max_entry_slippage_pct: float = 0.0035 # Protective buy-limit cap (+0.35% above signal entry) for live algo orders
    tp1_rr: float = 2.0                    # TP1 threshold at 1:2 risk-to-reward to arm EMA9 trailing
    tp1_partial_pct: float = 0.0           # 0.0 = trail 100% on EMA9 after TP1 for maximum rocket capture (e.g. +8.8% SIGACHI)
    trail_ema_period: int = 9              # Trail runner until any 5m candle closes below EMA9
    trail_after_tp1_only: bool = True      # Arm EMA9 trail only once TP1 (1:2) is reached
    trail_trigger_r: float | None = None   # Optional custom R-multiple to arm EMA trailing
    be_trigger_r: float | None = 1.0       # Move SL to net breakeven once trade hits +1.0R (protects green trades)
    move_sl_to_breakeven_after_tp1: bool = False  # Handled earlier by be_trigger_r=1.0
    momentum_timeout_bars: int | None = 12 # Fast-move filter: exit stalled trades if MFE < +1.0R after 12 bars (60 min)
    momentum_min_r: float = 1.0            # Minimum favorable excursion (in R) required within momentum_timeout_bars
    max_hold_bars: int | None = None       # Optional hard max holding bars cap (None = let confirmed rockets ride EMA9)
    max_trades_per_day: int | None = 3     # Chronological cap per session (1-3 max daily SIGACHI-type trades)
    enforce_entry_risk_cap: bool = True    # Enforce actual (entry_price - raw_stop_price)/entry_price <= max_risk_pct
    eod_time: str | None = "15:10"         # Mandatory intraday exit 5m BEFORE Dhan 15:15 RMS square-off & NSE CAS auction
    round_trip_cost_bps: float = 20.0


def build_early_escalation_config(base: StrategyConfig) -> StrategyConfig:
    """Build verified Track A (Early 2-Bar Coiled Escalation) config from a base StrategyConfig.

    Fires at Bar T (T0+1) CLOSE — 1 full bar earlier than confirm_high — when:
    - Bar T-1 emerged out of a razor-tight EMA9/EMA15/VWAP coil (<= 0.7%) with ignition RVOL >= 5x
    - Bar T accelerates volume >= 1.5x over Bar T-1, closes above Bar T-1 high, clears ex-open Day High (+0.5%),
      prints >= 50% of prior 5-day average FULL-DAY volume in a single 5m candle, with turnover >= ₹50L & VWAP ext <= 6.5%
    - Background elasticity: prior-day range >= 2.0%, 3d/5d volume dryness <= 65%, sleepy stock (<= ₹25Cr/day avg)
    """

    return replace(
        base,
        enable_early_escalation_track=False,
        require_two_bar_escalation=True,
        prev_bar_min_rvol=5.0,
        min_vol_accel_ratio=1.5,
        rvol_threshold=max(15.0, base.rvol_threshold),
        dry_ratio_mode="min_3d_5d",
        max_prior_vol_ratio=0.65 if base.max_prior_vol_ratio is None else base.max_prior_vol_ratio,
        min_turnover=min(5_000_000.0, base.min_turnover) if base.min_turnover > 0 else 5_000_000.0,
        min_bar_vol_pct_of_recent_daily=0.50,
        max_avg_daily_turnover_cr=25.0,
        min_prev_day_range_pct=0.020 if base.min_prev_day_range_pct is None else base.min_prev_day_range_pct,
        min_body_pct=0.015,
        min_close_pos=0.65,
        min_atr_mult=4.0,
        breakout_buffer_pct=0.005,
        require_session_high_break=True,
        session_high_exclude_open_until="09:30",
        session_high_buffer_pct=0.005,
        require_ema_trend=True,
        require_first_cross_all3=True,
        first_cross_max_bars=4,
        max_coil_spread_pct=0.007,
        max_risk_pct=max(0.045, base.max_risk_pct),
        max_vwap_ext_pct=0.065,
        min_prior_10d_return_pct=None,
        require_daily_ema_uptrend=False,
        min_pos_in_20d_range=None,
        max_local_rvol=None,
        enforce_entry_risk_cap=True,
        entry_mode="close",
    )


def build_bar1_ignition_config(base: StrategyConfig) -> StrategyConfig:
    """Build Track 0 (Bar-1 Accumulation Ignition) config from a base StrategyConfig.

    Targets the VERY FIRST accumulation candle emerging out of a dead-quiet tight coil
    (e.g. OSWALPUMPS 11:45 at ₹205-207) BEFORE Bar #2 runs away near exhaustion:
    - Dead-quiet base: 3d/5d volume dryness <= 0.65x, prior-day range >= 2.0%, ₹0.50Cr-₹25Cr/day turnover
    - Razor-tight coil: prior-bar (EMA9, EMA15, VWAP) spread <= 0.7%, strict first cross (<= 2 bars above all 3)
    - Institutional start: pace-projected 5m RVOL >= 6.0x SMA(50), >= 12% of 5d daily vol,
      and >= ₹25L ACTUAL realized turnover already traded on the candle
    - Anti-chase protection: VWAP extension <= +2.5% and raw candle risk <= 3.0% (capped at Hybrid 2.5% SL)
    """

    return replace(
        base,
        enable_early_escalation_track=False,
        enable_bar1_ignition=False,
        require_two_bar_escalation=False,
        rvol_threshold=6.0,
        dry_ratio_mode="min_3d_5d",
        max_prior_vol_ratio=0.65 if base.max_prior_vol_ratio is None else base.max_prior_vol_ratio,
        min_turnover=min(2_500_000.0, base.min_turnover) if base.min_turnover > 0 else 2_500_000.0,
        min_bar_vol_pct_of_recent_daily=0.12,
        max_avg_daily_turnover_cr=25.0,
        min_prev_day_range_pct=0.020 if base.min_prev_day_range_pct is None else base.min_prev_day_range_pct,
        min_body_pct=0.008,
        min_body_to_range=0.50,
        min_close_pos=0.70,
        min_atr_mult=2.5,
        breakout_buffer_pct=0.005,
        require_session_high_break=True,
        session_high_exclude_open_until="09:30",
        session_high_buffer_pct=0.005,
        require_above_vwap=True,
        require_above_ema9_ema15=True,
        require_ema_trend=True,
        require_first_cross_all3=True,
        first_cross_max_bars=2,
        max_coil_spread_pct=0.007,
        min_risk_pct=0.008,
        max_risk_pct=min(0.030, base.max_risk_pct) if base.max_risk_pct > 0 else 0.030,
        max_vwap_ext_pct=0.025,
        min_prior_10d_return_pct=None,
        require_daily_ema_uptrend=False,
        min_pos_in_20d_range=None,
        max_local_rvol=None,
        enforce_entry_risk_cap=True,
        entry_mode="close",
    )


def build_1m_ignition_config(base: StrategyConfig, entry_mode: str = "close") -> StrategyConfig:
    """Build the ADDITIONAL 1-minute ignition configs (aggressive / confirmed) from a base config.

    Derived from Track 0 (Bar-1 Accumulation Ignition) with 1m scaling:
    - Same dead-quiet coil + institutional-start gates as Bar-1 (dryness <= 0.65x,
      coil spread <= 0.7%, first triple-cross <= 2 bars, VWAP extension <= +2.5%,
      RVOL >= 6.0x, actual candle turnover >= ₹25L, prev-day range >= 2.0%).
    - Relaxed single-1m-bar volume share: >= 5% of the 5d avg FULL-DAY volume in one
      1-minute candle (Bar-1's 12% is calibrated for a full 5m candle).
    - ``entry_mode="close"``        -> AGGRESSIVE alert on the ignition-candle close.
    - ``entry_mode="confirm_high"`` -> CONFIRMED alert: entry only when a subsequent
      1m bar breaks the ignition candle high (buy-stop at the signal high).

    These tracks evaluate ONLY on 1m bars (``scan_bars`` enforces this), are OFF by
    default, and never alter the original 5m Core/Early/Bar-1 behaviour. Bar-count
    features (breakout lookback, volume baseline, EMAs) inherit the base config's
    feature computation — on a 1m feed they are naturally denominated in 1m bars.
    Exit/timeout semantics likewise inherit the base config; on 1m data, set e.g.
    ``momentum_timeout_bars=20`` for a 20-minute fast-move window.
    """

    if entry_mode not in ("close", "confirm_high"):
        raise ValueError(f"Unsupported 1m ignition entry_mode: {entry_mode!r} (expected 'close' or 'confirm_high')")
    return replace(
        build_bar1_ignition_config(base),
        entry_mode=entry_mode,
        min_bar_vol_pct_of_recent_daily=0.05,
        enable_1m_ignition_aggressive=False,
        enable_1m_ignition_confirmed=False,
        enable_1m_ignition_cum=False,
    )


def build_1m_cumulative_ignition_config(base: StrategyConfig) -> StrategyConfig:
    """Build the ADDITIONAL 1m CUMULATIVE ignition config (multi-bar "grind" pattern).

    Some breakouts do not print one explosive 1m bar: price grinds up over
    3-6 one-minute bars out of a dead-quiet coil (e.g. DBL on 2026-12-31:
    +0.5%/+0.5%/+0.1%/+0.1%/+1.1%/+1.0% bodies from 10:40-10:45, each bar too
    small for the single-bar ignition gates, yet +1.9% cumulative in 3 bars).
    The single-bar tracks therefore systematically miss this pattern until the
    5m signal fires much higher.

    This track instead aggregates the rolling ``cum_window_bars`` window
    (see ``add_cumulative_ignition_columns`` / ``cumulative_ignition_mask``):
    - Cumulative gain >= ``cum_min_gain_pct`` off the window low, cumulative
      volume >= ``cum_min_vol_share`` of recent daily volume, cumulative
      turnover >= ``cum_min_turnover``, after a quiet coil (pre-window range
      <= ``coil_max_range_pct``) and a fresh session-high break.
    - Entry at the detection-bar CLOSE; stop anchored at the WINDOW low
      (structural coil base, wider than the detection bar's own low).
    - Anti-chase relaxed vs single-bar ignition: VWAP extension <= +3.5%
      (grinds legitimately extend VWAP before volume confirms), no
      first-cross bar-count limit (the grind IS the confirmation), structural
      risk cap 4.5%.

    All other Bar-1-derived daily gates (dryness min(3d,5d) <= 0.65, prev-day
    range >= 2%, avg-turnover bounds, entry window/lunch) are inherited.
    Evaluates ONLY on 1m bars; OFF by default in library/backtest.
    """

    return replace(
        build_1m_ignition_config(base, entry_mode="close"),
        entry_mode="close",
        enable_1m_ignition_cum=False,
        # Single-bar gates are replaced by the cumulative mask; keep only
        # sanity floors so one wild bar cannot qualify alone.
        rvol_threshold=2.0,
        min_turnover=0.0,
        min_body_pct=0.0,
        min_body_to_range=0.0,
        min_close_pos=0.50,
        min_atr_mult=1.0,
        min_prior_atr_pct=None,
        min_bar_vol_pct_of_recent_daily=0.0,
        max_coil_spread_pct=None,
        require_first_cross_all3=False,
        require_session_high_break=False,  # enforced (0.3% buffer) in cumulative_ignition_mask
        breakout_buffer_pct=0.003,
        max_vwap_ext_pct=0.035,
        min_risk_pct=0.003,
        max_risk_pct=0.045,
    )


@dataclass(frozen=True)
class AppConfig:
    timezone: str = "Asia/Kolkata"
    telegram_enabled: bool = True
    scanner_timeframes: tuple[str, ...] = ("1m", "5m")
