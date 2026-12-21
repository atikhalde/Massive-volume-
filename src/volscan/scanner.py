from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from .config import StrategyConfig, build_early_escalation_config
from .indicators import add_features, prepare_bars, qualify_signals
from .models import Signal

log = logging.getLogger(__name__)


def scan_bars(bars: pd.DataFrame, config: StrategyConfig | None = None) -> list[Signal]:
    """Return signals for qualifying completed candles. No signal uses an unfinished bar."""

    config = config or StrategyConfig()
    features = add_features(prepare_bars(bars), config)
    core_valid = qualify_signals(features, config)
    if getattr(config, "enable_early_escalation_track", False):
        early_valid = qualify_signals(features, build_early_escalation_config(config))
    else:
        early_valid = pd.Series(False, index=features.index, dtype=bool)
    valid = core_valid | early_valid
    rows = features.loc[valid]
    signals: list[Signal] = []
    for idx, row in rows.iterrows():
        track = "early_2bar_close" if bool(early_valid.loc[idx]) else "core_confirm_high"
        signals.append(
            Signal(
                symbol=row["symbol"],
                timeframe=row["timeframe"],
                timestamp=row["timestamp"].to_pydatetime() if hasattr(row["timestamp"], "to_pydatetime") else row["timestamp"],
                close=float(row["close"]),
                volume=float(row["volume"]),
                relative_volume=float(row["rvol"]),
                breakout_line=float(row["breakout_line"]),
                vwap=float(row["vwap"]),
                atr=None if pd.isna(row["atr"]) else float(row["atr"]),
                track=track,
            )
        )
    return signals


def format_alert(signal: Signal) -> str:
    ts = signal.timestamp.strftime("%Y-%m-%d %H:%M:%S")
    tag = "⚡ EARLY 2-BAR CLOSE" if signal.track == "early_2bar_close" else "🚀 CORE SURGE (confirm_high)"
    return (
        f"📈 Volume breakout [{tag}]: {signal.symbol} ({signal.timeframe})\n"
        f"Time: {ts} IST\n"
        f"Close: ₹{signal.close:.2f} | RVOL: {signal.relative_volume:.1f}x\n"
        f"Breakout level: ₹{signal.breakout_line:.2f} | VWAP: ₹{signal.vwap:.2f}\n"
        "Alert only—not an order or a recommendation."
    )


class AlertDeduplicator:
    """Prevents duplicate notices for the same symbol, timeframe and candle."""

    def __init__(self) -> None:
        self._seen: set[tuple[str, str, datetime]] = set()

    def first_time(self, signal: Signal) -> bool:
        key = (signal.symbol, signal.timeframe, signal.timestamp)
        if key in self._seen:
            return False
        self._seen.add(key)
        return True
