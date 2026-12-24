from dataclasses import asdict, dataclass
from datetime import datetime


@dataclass(frozen=True)
class Signal:
    symbol: str
    timeframe: str
    timestamp: datetime
    close: float
    volume: float
    relative_volume: float
    breakout_line: float
    vwap: float
    atr: float | None
    track: str = "core_confirm_high"
    open: float | None = None
    high: float | None = None
    low: float | None = None
    entry_price: float | None = None
    limit_entry_price: float | None = None
    stop_price: float | None = None
    raw_stop_price: float | None = None
    sl_capped: bool = False
    tp1_price: float | None = None
    be_price: float | None = None
    risk_pct: float | None = None
    turnover_cr: float | None = None
    body_pct: float | None = None
    body_to_range: float | None = None
    atr_mult: float | None = None
    vwap_ext_pct: float | None = None
    day_gain_pct: float | None = None
    dry_ratio: float | None = None
    bar_vol_pct_of_5d_daily: float | None = None
    prev_day_range_pct: float | None = None
    prior_10d_return_pct: float | None = None
    ema9: float | None = None
    is_forming: bool = False
    tick_size: float | None = None
    security_id: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PullbackAlert:
    """Optional informational 2nd-Chance Pullback Watch / Reclaim alert strictly for Volscan stocks (VP12)."""

    kind: str  # 'pullback_watch' (blocked >=5% giant breakout) or 'pullback_reclaim' (VP12 Fib+EMA quiet-PB reclaim)
    symbol: str
    timeframe: str
    timestamp: datetime
    origin: str  # 'blocked_giant' or 'volscan_v00'
    signal_time: datetime
    signal_track: str
    signal_range_pct: float
    close: float
    swing_high: float
    impulse_base_low: float
    fib_382: float
    fib_500: float
    fib_618: float
    entry_price: float | None = None
    stop_price: float | None = None
    tp1_price: float | None = None
    be_price: float | None = None
    risk_pct: float | None = None
    retrace_pct: float | None = None
    pb_vol_ratio: float | None = None
    ema9: float | None = None
    ema15: float | None = None
    vwap: float | None = None
    is_forming: bool = False

    def as_dict(self) -> dict:
        return asdict(self)

