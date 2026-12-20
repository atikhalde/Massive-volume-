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

    def as_dict(self) -> dict:
        return asdict(self)
