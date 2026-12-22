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
