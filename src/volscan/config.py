from dataclasses import dataclass


@dataclass(frozen=True)
class StrategyConfig:
    """Volume breakout and backtest conditions. All thresholds are configurable."""

    # Signal detection
    rvol_threshold: float = 3.0
    breakout_lookback: int = 12
    baseline_bars: int = 20
    min_baseline_observations: int = 3
    min_close: float = 5.0
    breakout_buffer_pct: float = 0.001
    require_above_vwap: bool = True
    atr_period: int = 14

    # Backtest execution & exit rules (5m candle close entry, candle-low SL, TP1 1:2, EMA9 trail, EOD exit)
    sl_buffer_pct: float = 0.0002          # 0.02% buffer below entry candle low
    tp1_rr: float = 2.0                    # TP1 at 1:2 risk-to-reward
    tp1_partial_pct: float = 0.5           # 50% booked at TP1, 50% trailed (0.0 = trail 100%, 1.0 = exit 100% at TP1)
    trail_ema_period: int = 9              # trail target until 5m candle closes below EMA9
    trail_after_tp1_only: bool = True      # trail target after TP1 hit; set False to exit on close < EMA9 anytime
    move_sl_to_breakeven_after_tp1: bool = False  # optionally move SL to entry price once TP1 is hit
    eod_time: str | None = None            # optional HH:MM EOD exit cutoff (None = last bar of session)
    round_trip_cost_bps: float = 20.0


@dataclass(frozen=True)
class AppConfig:
    timezone: str = "Asia/Kolkata"
    telegram_enabled: bool = True
    scanner_timeframes: tuple[str, ...] = ("1m", "5m")
