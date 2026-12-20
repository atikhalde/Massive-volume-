from dataclasses import dataclass


@dataclass(frozen=True)
class StrategyConfig:
    """Optimized SIGACHI-only massive volume breakout & execution parameters (all configurable)."""

    # Signal detection — tuned for accuracy on rare, explosive SIGACHI-like breakouts out of dry volume bases
    rvol_threshold: float = 15.0           # Massive 5m volume surge (>= 15x rolling SMA(50) baseline)
    breakout_lookback: int = 12            # Prior 12 bars (1h on 5m) consolidation range
    baseline_bars: int = 50                # 50-bar rolling volume baseline (~4h intraday SMA50)
    volume_baseline_mode: str = "sma"      # 'sma' (prior 50 bars), 'sma_inclusive' (Chartink), or 'median'
    min_baseline_observations: int = 3
    dry_days: int = 5                      # Recent completed days checked for dry volume
    dry_baseline_days: int = 20            # Reference daily volume baseline window (days)
    max_prior_vol_ratio: float | None = 0.65  # Prior 5d avg daily vol <= 65% of 20d avg (dry base before ignition)
    min_close: float = 10.0                # Ignore sub-₹10 penny stocks
    min_volume: float = 0.0                # Liquidity enforced via min_turnover (₹25L) so ₹400+ stocks aren't penalized
    min_turnover: float = 2_500_000.0      # Minimum candle rupee turnover (₹25 Lakh)
    breakout_buffer_pct: float = 0.015     # Decisive breakout: close clears prior high & Day High by >= 1.5%
    min_body_pct: float = 0.015            # Explosive green body: (close - open) / open >= 1.5%
    min_close_pos: float = 0.70            # Close in top 30% of candle (minimal upper wick)
    min_risk_pct: float = 0.010            # Min SL distance 1.0% (filters flat/tight chop)
    max_risk_pct: float = 0.045            # Max SL distance 4.5% (avoids chasing blown-out spikes)
    min_atr_mult: float = 3.0              # Sudden expansion >= 3x prior ATR out of quiet base
    require_session_high_break: bool = True  # Must break fresh intraday Day High (not mid-day bounce)
    require_above_vwap: bool = True        # Entry candle must close above session VWAP (or 20-bar VWAP on 1d)
    require_above_ema9_ema15: bool = True  # Entry candle must close above both EMA9 and EMA15
    require_ema_trend: bool = True         # Close > EMA9 >= EMA20 upward momentum alignment
    require_first_cross_all3: bool = False # Entry ONLY on first candle crossing above EMA9, EMA15 & VWAP
    first_cross_min_below_bars: int = 1    # Minimum prior consecutive bars not above all 3 before first cross
    first_cross_max_bars: int = 1          # 1 = strict first cross candle; 2 = first 2 candles after cross
    only_first_cross_of_day: bool = False  # Restrict to the very first triple-cross of the session (after entry_start)
    require_flat_base_open: bool = False   # Require prior close within [-1.5%, +2.0%] of session open (no gap/already-pumped chase)
    require_vwap_non_falling: bool = False # Require session VWAP flat/rising vs 6 bars ago (avoid falling knives)
    require_breakout: bool = True          # Require close > prior_range_high * (1 + breakout_buffer_pct)
    session_high_buffer_pct: float | None = None  # Optional separate buffer for Day High check (e.g. -0.005 = within 0.5% of Day High)
    max_coil_spread_pct: float | None = 0.008  # Anti-late-chase guard: prior-bar (EMA9, EMA15, VWAP) spread <= 0.8%
    max_prior_range_pct: float | None = None   # Optional max prior consolidation range (high-low)/close
    min_local_rvol: float | None = None        # Optional min volume vs prior 12-bar quiet coil average
    max_low_above_cluster_pct: float | None = None  # Optional max (low - max(EMA9,EMA15,VWAP))/close (<=0 means literal cross through cluster)
    max_body_pct: float | None = None          # Optional upper cap on body_pct to block climax exhaustion bars
    max_rvol: float | None = None              # Optional upper cap on RVOL to block climax exhaustion spikes
    max_session_high_ext_pct: float | None = None  # Optional upper cap on (close - prior_session_high)/prior_session_high
    entry_start_time: str | None = "10:00" # Entry allowed only after 10:00 IST
    entry_end_time: str | None = "14:30"   # Skip late-session exhaustion (14:35-15:30)
    skip_lunch_window: bool = True         # Skip 12:30-13:30 IST lunchtime chop (boosts WR + PF in Nov & Dec)
    max_vwap_ext_pct: float | None = 0.035 # Avoid chasing candles already > 3.5% extended above VWAP
    atr_period: int = 14

    # Optimized execution & risk rules (next-bar high confirmation, candle-low SL, BE @ +1R, 100% EMA9 trail after TP1)
    entry_mode: str = "confirm_high"       # 'confirm_high' (next bar breaks signal high), 'close', or 'pullback_mid'
    sl_mode: str = "candle_low"            # 'candle_low' (proven best), 'candle_mid', or 'ema9'
    sl_buffer_pct: float = 0.0002          # 0.02% buffer below signal candle low
    tp1_rr: float = 2.0                    # TP1 threshold at 1:2 risk-to-reward to arm EMA9 trailing
    tp1_partial_pct: float = 0.0           # 0.0 = trail 100% on EMA9 after TP1 for maximum move capture (e.g. +8.8% SIGACHI)
    trail_ema_period: int = 9              # Trail runner until any 5m candle closes below EMA9
    trail_after_tp1_only: bool = True      # Arm EMA9 trail only once TP1 (1:2) is reached (prevents premature shakeouts)
    trail_trigger_r: float | None = None   # Optional custom R-multiple to arm EMA trailing
    be_trigger_r: float | None = 1.0       # Move SL to net breakeven once trade hits +1.0R (protects green trades)
    move_sl_to_breakeven_after_tp1: bool = False  # Handled earlier by be_trigger_r=1.0
    eod_time: str | None = None            # Optional HH:MM EOD exit cutoff (None = last bar of session)
    round_trip_cost_bps: float = 20.0


@dataclass(frozen=True)
class AppConfig:
    timezone: str = "Asia/Kolkata"
    telegram_enabled: bool = True
    scanner_timeframes: tuple[str, ...] = ("1m", "5m")
