from dataclasses import dataclass


@dataclass(frozen=True)
class StrategyConfig:
    """SIGACHI-only massive volume breakout and backtest parameters (all configurable)."""

    # Signal detection — tuned to isolate rare, explosive SIGACHI-like breakouts out of dry volume bases
    rvol_threshold: float = 15.0           # Massive 5m volume surge (>= 15x rolling SMA(50) baseline)
    breakout_lookback: int = 12            # Prior 12 bars (1h on 5m) consolidation range
    baseline_bars: int = 50                # 50-bar rolling volume baseline (~4h intraday SMA50)
    volume_baseline_mode: str = "sma"      # 'sma' (prior 50 bars), 'sma_inclusive' (Chartink), or 'median'
    min_baseline_observations: int = 3
    dry_days: int = 5                      # Recent completed days checked for dry volume
    dry_baseline_days: int = 20            # Reference daily volume baseline window (days)
    max_prior_vol_ratio: float | None = 0.65  # Prior 5d avg daily vol <= 65% of 20d avg (dry base before ignition)
    min_close: float = 10.0                # Ignore sub-₹10 penny stocks
    min_volume: float = 25_000.0           # Minimum candle share volume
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
    entry_start_time: str | None = "10:00" # Entry allowed only after 10:00 IST
    entry_end_time: str | None = "14:30"   # Skip late-session exhaustion (14:35-15:30)
    skip_lunch_window: bool = False        # Optionally skip 12:30-13:25 IST lunchtime chop
    max_vwap_ext_pct: float | None = None  # Optional cap on (close - vwap) / vwap (e.g. 0.035)
    atr_period: int = 14

    # Backtest execution & exit rules (5m candle close entry, candle-low SL, TP1 1:2, EMA9 trail, EOD exit)
    entry_mode: str = "close"              # 'close' (candle close), 'confirm_high' (next-bar high break), 'pullback_mid'
    sl_mode: str = "candle_low"            # 'candle_low', 'candle_mid' (half-candle), or 'ema9'
    sl_buffer_pct: float = 0.0002          # 0.02% buffer below SL reference
    tp1_rr: float = 2.0                    # TP1 at 1:2 risk-to-reward
    tp1_partial_pct: float = 0.5           # 50% booked at TP1, 50% trailed (0.0 = trail 100%, 1.0 = exit 100% at TP1)
    trail_ema_period: int = 9              # Trail target until 5m candle closes below EMA
    trail_after_tp1_only: bool = True      # Trail target after TP1 hit; set False to exit on close < EMA anytime
    trail_trigger_r: float | None = None   # Optional R-multiple to arm EMA trailing (overrides trail_after_tp1_only)
    be_trigger_r: float | None = None      # Optional R-multiple to move SL to net breakeven (e.g. 1.0)
    move_sl_to_breakeven_after_tp1: bool = False  # Optionally move SL to entry price once TP1 is hit
    eod_time: str | None = None            # Optional HH:MM EOD exit cutoff (None = last bar of session)
    round_trip_cost_bps: float = 20.0


@dataclass(frozen=True)
class AppConfig:
    timezone: str = "Asia/Kolkata"
    telegram_enabled: bool = True
    scanner_timeframes: tuple[str, ...] = ("1m", "5m")
