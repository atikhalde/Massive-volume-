from dataclasses import dataclass


@dataclass(frozen=True)
class StrategyConfig:
    """Volume breakout conditions. Thresholds are deliberately configurable."""

    rvol_threshold: float = 3.0
    breakout_lookback: int = 12
    baseline_bars: int = 20
    min_baseline_observations: int = 3
    min_close: float = 5.0
    breakout_buffer_pct: float = 0.001
    require_above_vwap: bool = True
    atr_period: int = 14
    stop_atr: float = 1.5
    target_atr: float = 3.0
    max_holding_bars: int = 12
    round_trip_cost_bps: float = 20.0


@dataclass(frozen=True)
class AppConfig:
    timezone: str = "Asia/Kolkata"
    telegram_enabled: bool = True
    scanner_timeframes: tuple[str, ...] = ("1m", "5m")
