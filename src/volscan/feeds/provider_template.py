"""Copy and adapt this module after selecting a broker/data API.

Do not put API credentials in source. Read them from environment variables or the
cloud host's secret manager. Respect the vendor's symbol-subscription and rate limits.
"""

from collections.abc import Iterator

import pandas as pd

from .base import Candle


class ExampleProvider:
    def load_history(self, symbols: list[str], timeframe: str, sessions: int) -> pd.DataFrame:
        # Return columns: timestamp,symbol,timeframe,open,high,low,close,volume
        raise NotImplementedError("Implement with your licensed market-data provider")

    def stream_completed_candles(
        self, symbols: list[str], timeframes: tuple[str, ...]
    ) -> Iterator[Candle]:
        # Yield only after each candle has closed. Normalize timestamp to NSE/IST.
        raise NotImplementedError("Implement websocket/reconnect logic for the selected provider")
