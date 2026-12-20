from datetime import datetime, timedelta

import pandas as pd

from volscan.backtest import run_backtest
from volscan.config import StrategyConfig
from volscan.scanner import scan_bars


def sample_bars() -> pd.DataFrame:
    start = datetime(2026, 1, 5, 9, 15)
    rows = []
    price = 10.0
    for i in range(32):
        # Flat, liquid baseline, followed by a high-volume range break.
        if i < 31:
            o = c = price
            h, l, v = price + 0.02, price - 0.02, 1000
        else:
            o, h, l, c, v = 10.0, 11.2, 9.98, 11.0, 12000
        rows.append({
            "timestamp": start + timedelta(minutes=5 * i), "symbol": "TEST", "timeframe": "5m",
            "open": o, "high": h, "low": l, "close": c, "volume": v,
        })
    # Add a following bar so the backtest can enter at its open.
    rows.append({
        "timestamp": start + timedelta(minutes=5 * 32), "symbol": "TEST", "timeframe": "5m",
        "open": 11.0, "high": 11.5, "low": 10.9, "close": 11.3, "volume": 2000,
    })
    return pd.DataFrame(rows)


def test_scanner_detects_volume_breakout():
    config = StrategyConfig(
        rvol_threshold=3, breakout_lookback=5, baseline_bars=10,
        min_baseline_observations=3, atr_period=4, require_above_vwap=True,
    )
    signals = scan_bars(sample_bars(), config)
    assert any(s.symbol == "TEST" and s.relative_volume >= 3 for s in signals)


def test_backtest_enters_after_signal_and_emits_metrics():
    config = StrategyConfig(
        rvol_threshold=3, breakout_lookback=5, baseline_bars=10,
        min_baseline_observations=3, atr_period=4, stop_atr=1, target_atr=2,
        max_holding_bars=4, round_trip_cost_bps=10,
    )
    trades, metrics = run_backtest(sample_bars(), config)
    assert len(trades) >= 1
    assert trades.iloc[0].entry_time > trades.iloc[0].signal_time
    assert metrics["trades"] == len(trades)


def test_no_signal_without_volume_and_range_break():
    data = sample_bars().iloc[:30].copy()
    config = StrategyConfig(
        rvol_threshold=3, breakout_lookback=5, baseline_bars=10,
        min_baseline_observations=3, atr_period=4,
    )
    assert scan_bars(data, config) == []
