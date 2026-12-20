from dataclasses import dataclass


@dataclass(frozen=True)
class StrategyConfig:
    """Optimized SIGACHI-only massive volume breakout & execution parameters (all configurable)."""

    # Signal detection — Strict First-Cross (EMA9 + EMA15 + VWAP) Institutional Breakout Champion (S02)
    rvol_threshold: float = 8.0            # Institutional 5m volume surge (>= 8x rolling SMA(50) baseline)
    max_rvol: float | None = 30.0          # Cap climax exhaustion spikes (> 30x RVOL on bar #1 mean-reverts)
    breakout_lookback: int = 12            # Prior 12 bars (1h on 5m) consolidation range
    baseline_bars: int = 50                # 50-bar rolling volume baseline (~4h intraday SMA50)
    volume_baseline_mode: str = "sma"      # 'sma' (prior 50 bars), 'sma_inclusive' (Chartink), or 'median'
    min_baseline_observations: int = 3
    dry_days: int = 5                      # Recent completed days checked for dry volume (when enabled)
    dry_baseline_days: int = 20            # Reference daily volume baseline window (days)
    max_prior_vol_ratio: float | None = None  # Optional dry-base filter (disabled by default; liquidity + coil filter noise)
    min_close: float = 10.0                # Ignore sub-₹10 penny stocks
    min_volume: float = 0.0                # Liquidity enforced via min_turnover (₹50L) so high-priced stocks aren't penalized
    min_turnover: float = 5_000_000.0      # Minimum candle rupee turnover (₹50 Lakh institutional liquidity)
    breakout_buffer_pct: float = 0.005     # Decisive breakout: close clears prior 12-bar high by >= 0.5%
    min_body_pct: float = 0.015            # Explosive green body: (close - open) / open >= 1.5%
    max_body_pct: float | None = 0.030     # Anti-climax upper cap on body_pct (<= 3.0% avoids chasing blown-out bars)
    min_close_pos: float = 0.70            # Close in top 30% of candle (minimal upper wick)
    min_risk_pct: float = 0.010            # Min SL distance 1.0% (filters flat/tight chop)
    max_risk_pct: float = 0.035            # Max SL distance 3.5% (kills wide top-tick reversals)
    min_atr_mult: float = 5.0              # Explosive expansion >= 5x prior ATR out of quiet coil
    require_session_high_break: bool = True  # Must break fresh intraday Day High (zero overhead Day-High supply)
    session_high_buffer_pct: float | None = 0.0    # Close > prior intraday Day High (+0.0%)
    max_session_high_ext_pct: float | None = 0.015 # Cap Day High extension at +1.5% (blocks late overextended chases)
    require_above_vwap: bool = True        # Entry candle must close above session VWAP (or 20-bar VWAP on 1d)
    require_above_ema9_ema15: bool = True  # Entry candle must close above both EMA9 and EMA15
    require_ema_trend: bool = False        # Optional EMA9 >= EMA20 (off so fresh first-cross launches aren't missed)
    require_first_cross_all3: bool = True  # STRICT First-Cross: entry ONLY on 1st candle crossing EMA9, EMA15 & VWAP!
    first_cross_min_below_bars: int = 1    # Minimum prior consecutive bars not above all 3 before first cross
    first_cross_max_bars: int = 1          # 1 = strict 1st cross candle (eliminates late entries)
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
    momentum_timeout_bars: int | None = None  # Exit stalled trades if MFE < momentum_min_r * R after N bars (fast-move filter)
    momentum_min_r: float = 1.0            # Minimum favorable excursion (in R) required within momentum_timeout_bars
    max_hold_bars: int | None = None       # Optional hard max holding bars cap (None = ride trail until EOD)
    max_trades_per_day: int | None = None  # Optional chronological cap per session (e.g. 3 = 1-3 max daily)
    enforce_entry_risk_cap: bool = False   # When True, also enforce (entry_price - stop_price)/entry_price <= max_risk_pct
    eod_time: str | None = None            # Optional HH:MM EOD exit cutoff (None = last bar of session)
    round_trip_cost_bps: float = 20.0


@dataclass(frozen=True)
class AppConfig:
    timezone: str = "Asia/Kolkata"
    telegram_enabled: bool = True
    scanner_timeframes: tuple[str, ...] = ("1m", "5m")
