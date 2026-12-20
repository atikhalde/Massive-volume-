from dataclasses import dataclass


@dataclass(frozen=True)
class StrategyConfig:
    """SIGACHI-style massive volume breakout and backtest parameters (all configurable)."""

    # Signal detection — tuned to isolate rare, explosive SIGACHI-like institutional breakouts
    rvol_threshold: float = 12.0           # Massive volume surge (>= 12x baseline)
    breakout_lookback: int = 12            # Prior 12 bars (1h on 5m) consolidation range
    baseline_bars: int = 20                # Volume baseline lookback (use 50 for SMA(50))
    volume_baseline_mode: str = "median"   # 'median' (same-slot), 'sma' (prior N bars), or 'sma_inclusive' (Chartink)
    min_baseline_observations: int = 3
    dry_days: int = 5                      # Recent completed days checked for dry volume
    dry_baseline_days: int = 20            # Reference daily volume baseline window (days)
    max_prior_vol_ratio: float | None = None  # e.g. 0.80 => last dry_days avg vol <= 80% of 20d avg (None = off)
    min_close: float = 10.0                # Ignore sub-₹10 penny stocks
    min_volume: float = 25_000.0           # Minimum candle share volume
    min_turnover: float = 2_500_000.0      # Minimum candle rupee turnover (₹25 Lakh)
    breakout_buffer_pct: float = 0.0075    # Close clears prior high by >= 0.75%
    min_body_pct: float = 0.015            # Explosive green body: (close - open) / open >= 1.5%
    min_close_pos: float = 0.70            # Close in top 30% of candle (minimal upper wick)
    min_risk_pct: float = 0.010            # Min SL distance 1.0% (filters flat/tight chop)
    max_risk_pct: float = 0.045            # Max SL distance 4.5% (avoids chasing blown-out spikes)
    min_atr_mult: float = 3.0              # Sudden expansion >= 3x prior ATR out of quiet base
    require_session_high_break: bool = True  # Must break fresh intraday Day High (not mid-day bounce)
    require_above_vwap: bool = True        # Entry candle must close above session VWAP (or 20-bar VWAP on 1d)
    require_above_ema9_ema15: bool = True  # Entry candle must close above both EMA9 and EMA15
    require_ema_trend: bool = True         # Close > EMA9 >= EMA20 upward momentum alignment
    entry_start_time: str | None = "10:00" # Skip chaotic opening hour (09:15-09:55)
    entry_end_time: str | None = "14:30"   # Skip late-session exhaustion (14:35-15:30)
    atr_period: int = 14

    # Backtest execution & exit rules (5m candle close entry, candle-low SL, TP1 1:2, EMA9 trail, EOD exit)
    sl_buffer_pct: float = 0.0002          # 0.02% buffer below entry candle low
    tp1_rr: float = 2.0                    # TP1 at 1:2 risk-to-reward
    tp1_partial_pct: float = 0.5           # 50% booked at TP1, 50% trailed (0.0 = trail 100%, 1.0 = exit 100% at TP1)
    trail_ema_period: int = 9              # Trail target until 5m candle closes below EMA9
    trail_after_tp1_only: bool = True      # Trail target after TP1 hit; set False to exit on close < EMA9 anytime
    move_sl_to_breakeven_after_tp1: bool = False  # Optionally move SL to entry price once TP1 is hit
    eod_time: str | None = None            # Optional HH:MM EOD exit cutoff (None = last bar of session)
    round_trip_cost_bps: float = 20.0


@dataclass(frozen=True)
class AppConfig:
    timezone: str = "Asia/Kolkata"
    telegram_enabled: bool = True
    scanner_timeframes: tuple[str, ...] = ("1m", "5m")
