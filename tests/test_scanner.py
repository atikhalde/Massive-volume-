from datetime import datetime, timedelta

import pandas as pd

from volscan.backtest import run_backtest
from volscan.config import StrategyConfig
from volscan.scanner import scan_bars


def sample_bars() -> pd.DataFrame:
    start = datetime(2026, 1, 5, 9, 15)
    rows = []
    price = 100.0
    for i in range(32):
        # Flat, liquid baseline, followed by a strict First-Cross institutional breakout (18.3x RVOL, ₹56L turnover).
        if i < 31:
            o = c = price
            h, l, v = price + 0.15, price - 0.15, 3000
        else:
            o, h, l, c, v = 100.0, 101.8, 99.9, 101.6, 55000
        rows.append({
            "timestamp": start + timedelta(minutes=5 * i), "symbol": "TEST", "timeframe": "5m",
            "open": o, "high": h, "low": l, "close": c, "volume": v,
        })
    # Add a following bar so the backtest manages the trade after entry at signal candle close.
    rows.append({
        "timestamp": start + timedelta(minutes=5 * 32), "symbol": "TEST", "timeframe": "5m",
        "open": 101.6, "high": 103.5, "low": 101.4, "close": 103.0, "volume": 12000,
    })
    return pd.DataFrame(rows)


def test_scanner_detects_volume_breakout():
    config = StrategyConfig(
        rvol_threshold=10, breakout_lookback=5, baseline_bars=10,
        min_baseline_observations=3, atr_period=4, require_above_vwap=True,
    )
    signals = scan_bars(sample_bars(), config)
    assert any(s.symbol == "TEST" and s.relative_volume >= 10 for s in signals)


def test_backtest_enters_on_signal_close_with_low_buffer_sl_and_eod_exit():
    config = StrategyConfig(
        rvol_threshold=10, breakout_lookback=5, baseline_bars=10,
        min_baseline_observations=3, atr_period=4,
        entry_mode="close", be_trigger_r=None,
        sl_buffer_pct=0.0002, tp1_rr=2.0, tp1_partial_pct=0.5,
        trail_ema_period=9, round_trip_cost_bps=10,
    )
    trades, metrics = run_backtest(sample_bars(), config)
    assert len(trades) == 1
    tr = trades.iloc[0]
    assert tr.entry_time == tr.signal_time
    assert tr.entry_price == 101.6
    assert abs(tr.stop_price - (99.9 * (1 - 0.0002))) < 1e-9
    assert tr.exit_reason == "eod"
    assert metrics["trades"] == 1


def test_no_signal_without_volume_and_range_break():
    data = sample_bars().iloc[:30].copy()
    config = StrategyConfig(
        rvol_threshold=10, breakout_lookback=5, baseline_bars=10,
        min_baseline_observations=3, atr_period=4,
    )
    assert scan_bars(data, config) == []
