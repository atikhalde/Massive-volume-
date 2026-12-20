from dataclasses import dataclass


@dataclass(frozen=True)
class StrategyConfig:
    """SIGACHI-style massive volume breakout and backtest parameters (all configurable)."""

    # Signal detection — tuned to isolate genuine SIGACHI-like institutional bursts
    rvol_threshold: float = 10.0           # Massive volume spike (>= 10x median baseline)
    breakout_lookback: int = 12            # Prior 12 bars (1h on 5m) consolidation range
    baseline_bars: int = 20                # Volume baseline lookback
    min_baseline_observations: int = 3
    min_close: float = 10.0                # Ignore sub-₹10 penny stocks
    min_volume: float = 25_000.0           # Minimum candle share volume (filters thin stocks)
    min_turnover: float = 2_500_000.0      # Minimum candle rupee turnover (₹25 Lakh)
    breakout_buffer_pct: float = 0.0025    # Close clears prior range high by >= 0.25%
    min_body_pct: float = 0.005            # Strong bullish green body: (close - open) / open >= 0.5%
    min_close_pos: float = 0.60            # Close in upper 40% of candle range (filters upper-wick dumps)
    min_risk_pct: float = 0.004            # Min SL distance 0.4% (eliminates 0-range flat-bar bugs)
    max_risk_pct: float = 0.05             # Max SL distance 5.0% (avoids chasing overextended spikes)
    require_above_vwap: bool = True        # Close > session VWAP (or 20-bar VWAP on 1d)
    require_ema_trend: bool = True         # Close > EMA9 >= EMA20 upward momentum alignment
    entry_start_time: str | None = "09:30" # Skip chaotic opening auction (09:15-09:25)
    entry_end_time: str | None = "14:45"   # Skip late-session exhaustion (14:45-15:30)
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
