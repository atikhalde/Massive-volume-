from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

import pandas as pd


@dataclass(frozen=True)
class Candle:
    symbol: str
    timeframe: str
    timestamp: datetime  # candle start, in Asia/Kolkata for NSE
    open: float
    high: float
    low: float
    close: float
    volume: float


class MarketDataProvider(Protocol):
    """Adapter contract for a licensed broker/data provider."""

    def load_history(self, symbols: list[str], timeframe: str, sessions: int) -> pd.DataFrame: ...

    def stream_completed_candles(
        self, symbols: list[str], timeframes: tuple[str, ...]
    ) -> Iterator[Candle]: ...


class CsvReplayProvider:
    """Deterministic replay feed for end-to-end testing from historical OHLCV CSV."""

    def __init__(self, path: str, delay_seconds: float = 0.0) -> None:
        self.path = path
        self.delay_seconds = max(0.0, delay_seconds)

    def load(self) -> pd.DataFrame:
        frame = pd.read_csv(self.path)
        required = {"timestamp", "symbol", "open", "high", "low", "close", "volume"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"CSV missing columns: {', '.join(sorted(missing))}")
        if "timeframe" not in frame:
            frame["timeframe"] = "5m"
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        return frame.sort_values(["timestamp", "symbol", "timeframe"]).reset_index(drop=True)

    def load_history(self, symbols: list[str], timeframe: str, sessions: int) -> pd.DataFrame:
        frame = self.load()
        return frame[(frame.symbol.isin(symbols)) & (frame.timeframe == timeframe)]

    def stream_completed_candles(self, symbols: list[str], timeframes: tuple[str, ...]) -> Iterator[Candle]:
        import time

        frame = self.load()
        frame = frame[frame.symbol.isin(symbols) & frame.timeframe.isin(timeframes)]
        for row in frame.itertuples(index=False):
            if self.delay_seconds:
                time.sleep(self.delay_seconds)
            yield Candle(
                symbol=str(row.symbol), timeframe=str(row.timeframe), timestamp=row.timestamp.to_pydatetime(),
                open=float(row.open), high=float(row.high), low=float(row.low), close=float(row.close),
                volume=float(row.volume),
            )
