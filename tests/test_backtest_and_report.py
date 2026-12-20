from datetime import datetime, timedelta

import pandas as pd
import pytest

from volscan.backtest import run_backtest
from volscan.config import StrategyConfig
from volscan.optimize import run_optimization
from volscan.report import generate_pdf_report


def _build_session(post_breakout_bars: list[tuple[float, float, float, float, int]]) -> pd.DataFrame:
    """Build 15 flat baseline bars, 1 strict First-Cross institutional breakout candle, then custom bars."""
    start = datetime(2026, 12, 18, 13, 0)
    rows = []
    for i in range(15):
        rows.append({
            "timestamp": start + timedelta(minutes=5 * i),
            "symbol": "TEST",
            "timeframe": "5m",
            "open": 100.0,
            "high": 100.15,
            "low": 99.85,
            "close": 100.0,
            "volume": 3000,
        })
    # Breakout candle: low=100.0, close=101.6 -> risk ~= 1.62 (with 0.02% SL buffer -> SL=99.98, TP1=104.84)
    # Volume=55,000 (18.3x RVOL, turnover ₹55.9L, body +1.5%, close_pos 0.89, DayHi +1.45%, ATR ~6x) — passes all First-Cross defaults!
    rows.append({
        "timestamp": start + timedelta(minutes=5 * 15),
        "symbol": "TEST",
        "timeframe": "5m",
        "open": 100.05,
        "high": 101.8,
        "low": 100.0,
        "close": 101.6,
        "volume": 55000,
    })
    for idx, (o, h, l, c, v) in enumerate(post_breakout_bars, start=16):
        rows.append({
            "timestamp": start + timedelta(minutes=5 * idx),
            "symbol": "TEST",
            "timeframe": "5m",
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": v,
        })
    return pd.DataFrame(rows)


def test_tp1_hit_then_ema9_trail_exit():
    # Entry=101.6, SL=99.98 (100 * 0.9998), risk=1.62, TP1=104.84
    bars = _build_session([
        (101.6, 105.5, 101.5, 105.2, 8000),  # Hits TP1 (104.84), stays above EMA9
        (105.2, 107.0, 104.8, 106.5, 6000),  # Continues up above EMA9
        (106.5, 106.6, 101.0, 101.2, 6000),  # Closes below EMA9 -> EMA9 trail exit!
        (101.2, 102.0, 100.5, 101.5, 3000),  # EOD bar (already exited)
    ])
    cfg = StrategyConfig(
        rvol_threshold=3.0,
        breakout_lookback=10,
        baseline_bars=12,
        entry_mode="close",
        be_trigger_r=None,
        sl_buffer_pct=0.0002,
        tp1_rr=2.0,
        tp1_partial_pct=0.5,
        trail_ema_period=9,
        round_trip_cost_bps=20.0,
    )
    trades, metrics = run_backtest(bars, cfg)
    assert len(trades) == 1
    tr = trades.iloc[0]
    assert bool(tr.tp1_hit) is True
    assert tr.exit_reason == "ema9_trail"
    assert tr.runner_exit_price == pytest.approx(101.2)
    expected_blended = 0.5 * tr.tp1_price + 0.5 * 101.2
    assert tr.exit_price == pytest.approx(expected_blended)
    assert metrics["tp1_hit_rate"] == pytest.approx(1.0)
    assert metrics["ema9_trail_exits"] == 1


def test_stop_loss_with_buffer_and_shakeout_detection():
    # Entry=101.6, SL=99.98. Bar 1 dips to 99.95 (hits SL), then Bar 2 rallies past TP1 (104.84).
    bars = _build_session([
        (101.5, 101.7, 99.95, 100.5, 5000),  # Triggers SL (<= 99.98)
        (100.5, 106.0, 100.5, 105.5, 9000),  # Later hits TP1 -> shakeout detected
    ])
    cfg = StrategyConfig(
        rvol_threshold=3.0,
        breakout_lookback=10,
        baseline_bars=12,
        entry_mode="close",
        be_trigger_r=None,
        sl_buffer_pct=0.0002,
        tp1_rr=2.0,
        tp1_partial_pct=0.5,
        trail_ema_period=9,
    )
    trades, metrics = run_backtest(bars, cfg)
    assert len(trades) == 1
    tr = trades.iloc[0]
    assert tr.exit_reason == "stop"
    assert bool(tr.tp1_hit) is False
    assert bool(tr.stopped_then_tp1) is True
    assert tr.exit_price == pytest.approx(99.98)
    assert metrics["stop_exits"] == 1
    assert metrics["stopped_then_tp1_count"] == 1
    assert metrics["stopped_then_tp1_rate"] == pytest.approx(1.0)


def test_tp1_hit_then_eod_exit_when_ema9_never_broken():
    bars = _build_session([
        (101.6, 105.8, 101.5, 105.5, 8000),  # Breaks signal high 101.8 & hits TP1
        (105.5, 108.0, 105.2, 107.5, 8000),  # Above EMA9
        (107.5, 109.5, 107.0, 109.0, 8000),  # EOD close above EMA9 -> EOD exit
    ])
    cfg = StrategyConfig(
        rvol_threshold=3.0,
        breakout_lookback=10,
        baseline_bars=12,
        sl_buffer_pct=0.0002,
        tp1_rr=2.0,
        tp1_partial_pct=0.0,  # 100% trailed
        trail_ema_period=9,
    )
    trades, metrics = run_backtest(bars, cfg)
    assert len(trades) == 1
    tr = trades.iloc[0]
    assert bool(tr.tp1_hit) is True
    assert tr.exit_reason == "eod"
    assert tr.exit_price == pytest.approx(109.0)
    assert metrics["eod_exits"] == 1
    assert metrics["win_rate"] == pytest.approx(1.0)


def test_optimization_and_pdf_report_generation(tmp_path):
    bars = pd.read_csv("data/sigachi_sample_5m.csv")
    # Bundled 28-bar sample starts at 13:15 (₹28.4L turnover, 3.7x ATR on 14:20 first-cross candle)
    base = StrategyConfig(min_turnover=2_500_000.0, min_atr_mult=3.0, max_session_high_ext_pct=None)
    opt_df, best_cfg, best_trades, best_metrics = run_optimization(
        bars,
        base,
        param_grid={
            "tp1_rr": [1.5, 2.0],
            "tp1_partial_pct": [0.0, 0.5],
            "sl_buffer_pct": [0.0002, 0.0005],
        },
        rank_by="expectancy_r",
    )
    assert len(opt_df) == 8
    assert opt_df.iloc[0]["rank"] == 1
    assert best_metrics["trades"] >= 1
    assert str(best_trades.iloc[0]["signal_time"]).endswith("14:20:00")

    pdf_path = generate_pdf_report(
        trades_df=best_trades,
        metrics=best_metrics,
        config=best_cfg,
        out_path=tmp_path / "report.pdf",
        dataset_label="sigachi_sample_5m.csv",
        timeframe="5m",
        optimization_df=opt_df,
    )
    assert pdf_path.exists()
    raw = pdf_path.read_bytes()
    assert raw.startswith(b"%PDF-")
    assert len(raw) > 5000

    # Also ensure 0-trade PDF report works cleanly without crashing.
    empty_trades, empty_metrics = run_backtest(bars.iloc[:10], base)
    empty_pdf = generate_pdf_report(
        trades_df=empty_trades,
        metrics=empty_metrics,
        config=base,
        out_path=tmp_path / "empty.pdf",
        dataset_label="empty.csv",
    )
    assert empty_pdf.exists()
    assert empty_pdf.read_bytes().startswith(b"%PDF-")


def test_multiday_5yr_backtest_and_by_year_pdf(tmp_path):
    """Verify daily (1d) multi-year backtesting generates trades across years & PDF."""
    rows = []
    start = datetime(2022, 1, 3, 9, 15)
    # Build 5 years (~1250 trading days) with periodic massive-volume breakout waves
    day_idx = 0
    for yr in range(5):
        base_price = 100.0 + yr * 10.0
        for cycle in range(6):
            # 15 quiet bars
            for _ in range(15):
                ts = start + timedelta(days=day_idx)
                day_idx += 1
                rows.append({
                    "timestamp": ts,
                    "symbol": "TEST5Y",
                    "timeframe": "1d",
                    "open": base_price,
                    "high": base_price + 0.5,
                    "low": base_price - 0.5,
                    "close": base_price,
                    "volume": 10000,
                })
            # Breakout candle: close=base+3, low=base, vol=100000 (10x RVOL)
            ts = start + timedelta(days=day_idx)
            day_idx += 1
            rows.append({
                "timestamp": ts,
                "symbol": "TEST5Y",
                "timeframe": "1d",
                "open": base_price + 0.2,
                "high": base_price + 3.2,
                "low": base_price,
                "close": base_price + 3.0,
                "volume": 100000,
            })
            # Follow-through hitting TP1 (1:2 = base + 9.04) then EMA9 pullback
            for step_o, step_h, step_l, step_c in [
                (base_price + 3.0, base_price + 10.0, base_price + 2.8, base_price + 9.5),
                (base_price + 9.5, base_price + 11.0, base_price + 9.0, base_price + 10.5),
                (base_price + 10.5, base_price + 10.6, base_price + 2.0, base_price + 2.2),
            ]:
                ts = start + timedelta(days=day_idx)
                day_idx += 1
                rows.append({
                    "timestamp": ts,
                    "symbol": "TEST5Y",
                    "timeframe": "1d",
                    "open": step_o,
                    "high": step_h,
                    "low": step_l,
                    "close": step_c,
                    "volume": 25000,
                })
    df = pd.DataFrame(rows)
    cfg = StrategyConfig(
        rvol_threshold=3.0,
        breakout_lookback=10,
        baseline_bars=15,
        min_atr_mult=3.0,
        require_ema_trend=False,
        entry_mode="close",
        be_trigger_r=None,
    )
    trades, metrics = run_backtest(df, cfg)
    assert len(trades) >= 26
    assert len(metrics["by_year"]) >= 2
    assert metrics["tp1_hit_rate"] > 0.5
    assert metrics["ema9_trail_exits"] >= 1

    pdf_path = generate_pdf_report(
        trades_df=trades,
        metrics=metrics,
        config=cfg,
        out_path=tmp_path / "report_5y.pdf",
        dataset_label="synthetic_5y_1d.csv",
        timeframe="1d",
    )
    assert pdf_path.exists()
    assert pdf_path.read_bytes().startswith(b"%PDF-")


def test_sigachi_filters_reject_flat_doji_low_turnover_and_upper_wick():
    """Ensure flat bars (0-range SL bug), illiquid micro-caps, and upper-wick dumps are filtered out."""
    start = datetime(2026, 12, 18, 12, 0)
    base_rows = [
        {
            "timestamp": start + timedelta(minutes=5 * i),
            "symbol": "FLAT",
            "timeframe": "5m",
            "open": 100.0,
            "high": 100.2,
            "low": 99.8,
            "close": 100.0,
            "volume": 1000,
        }
        for i in range(15)
    ]
    # 1) Flat 0-range bar (ALBERTDAVD/3IINFOLTD bug): high==low==close==101.0 -> risk=0.02% -> MUST reject
    flat_df = pd.DataFrame(base_rows + [
        {"timestamp": start + timedelta(minutes=75), "symbol": "FLAT", "timeframe": "5m", "open": 101.0, "high": 101.0, "low": 101.0, "close": 101.0, "volume": 50000},
        {"timestamp": start + timedelta(minutes=80), "symbol": "FLAT", "timeframe": "5m", "open": 101.0, "high": 102.0, "low": 100.5, "close": 101.5, "volume": 5000},
    ])
    trades_flat, _ = run_backtest(flat_df, StrategyConfig())
    assert len(trades_flat) == 0

    # 2) Upper-wick fakeout: rallied to 104.0 then dumped to close at 101.0 (close_pos = 0.25 < 0.60) -> MUST reject
    wick_df = pd.DataFrame(base_rows + [
        {"timestamp": start + timedelta(minutes=75), "symbol": "FLAT", "timeframe": "5m", "open": 100.2, "high": 104.0, "low": 100.0, "close": 101.0, "volume": 50000},
        {"timestamp": start + timedelta(minutes=80), "symbol": "FLAT", "timeframe": "5m", "open": 101.0, "high": 102.0, "low": 100.5, "close": 101.5, "volume": 5000},
    ])
    trades_wick, _ = run_backtest(wick_df, StrategyConfig())
    assert len(trades_wick) == 0

    # 3) Real SIGACHI 28-bar sample enters on the EXACT 14:20 First-Cross candle (bar #1 above EMA9/15/VWAP)!
    sigachi = pd.read_csv("data/sigachi_sample_5m.csv")
    s_trades, s_metrics = run_backtest(
        sigachi,
        StrategyConfig(min_turnover=2_500_000.0, min_atr_mult=3.0, max_session_high_ext_pct=None),
    )
    assert len(s_trades) == 1
    assert str(s_trades.iloc[0]["signal_time"]).endswith("14:20:00")
    assert s_metrics["tp1_hit_rate"] == pytest.approx(1.0)


def test_chartink_sma50_and_dry_prior_days_filter():
    """Verify Chartink SMA(50)*5 baseline mode and dry prior-days volume filter work without lookahead."""
    rows = []
    # Build 12 sessions: first 7 sessions high volume (100k/day), next 4 sessions DRY (20k/day),
    # then Day 12 has a massive 5m breakout after 10:00 (prior_vol_dry_ratio ~= 20k / 70.9k ~= 0.28 <= 0.70)
    base_day = datetime(2026, 12, 1, 9, 30)
    for d in range(11):
        day_start = base_day + timedelta(days=d)
        bar_vol = 5000 if d < 7 else 1000
        for b in range(20):
            rows.append({
                "timestamp": day_start + timedelta(minutes=5 * b),
                "symbol": "DRYTEST",
                "timeframe": "5m",
                "open": 100.0,
                "high": 100.2,
                "low": 99.8,
                "close": 100.0,
                "volume": bar_vol,
            })
    # Day 12: 15 quiet bars (09:30 - 10:40), then explosive 5m First-Cross breakout at 10:45 (> 5x SMA50)
    d12 = base_day + timedelta(days=11)
    for b in range(15):
        rows.append({
            "timestamp": d12 + timedelta(minutes=5 * b),
            "symbol": "DRYTEST",
            "timeframe": "5m",
            "open": 100.0,
            "high": 100.15,
            "low": 99.85,
            "close": 100.0,
            "volume": 3000,
        })
    rows.append({
        "timestamp": d12 + timedelta(minutes=75),  # 10:45 IST
        "symbol": "DRYTEST",
        "timeframe": "5m",
        "open": 100.05,
        "high": 101.8,
        "low": 100.0,
        "close": 101.6,
        "volume": 55000,
    })
    rows.append({
        "timestamp": d12 + timedelta(minutes=80),
        "symbol": "DRYTEST",
        "timeframe": "5m",
        "open": 101.6,
        "high": 105.5,
        "low": 101.5,
        "close": 104.5,
        "volume": 12000,
    })
    df = pd.DataFrame(rows)

    cfg_dry = StrategyConfig(
        rvol_threshold=5.0,
        baseline_bars=50,
        volume_baseline_mode="sma_inclusive",
        dry_days=4,
        dry_baseline_days=11,
        max_prior_vol_ratio=0.70,
        entry_start_time="10:00",
        entry_mode="close",
    )
    trades, _ = run_backtest(df, cfg_dry)
    assert len(trades) == 1
    assert trades.iloc[0]["prior_vol_dry_ratio"] < 0.70

    # Requiring an impossibly low dryness ratio (0.10) rejects the trade
    cfg_too_strict = StrategyConfig(
        rvol_threshold=5.0,
        baseline_bars=50,
        volume_baseline_mode="sma_inclusive",
        dry_days=4,
        dry_baseline_days=11,
        max_prior_vol_ratio=0.10,
        entry_start_time="10:00",
        entry_mode="close",
    )
    trades_strict, _ = run_backtest(df, cfg_too_strict)
    assert len(trades_strict) == 0


def test_entry_candle_must_close_above_vwap_ema9_and_ema15():
    """Verify breakout candle is rejected if close <= EMA15 even when breaking prior 12-bar range."""
    # Start high at 120 so EMA15 remains elevated (~105-108), then drop & consolidate at 100 for 12 bars,
    # then print a 5m breakout bar closing at 102.2 (above prior 12-bar high 100.2, above EMA9 ~101.8,
    # but STILL BELOW EMA15 ~103.5!).
    start = datetime(2026, 12, 18, 10, 0)
    rows = []
    for i in range(15):
        rows.append({
            "timestamp": start + timedelta(minutes=5 * i),
            "symbol": "EMA15TEST",
            "timeframe": "5m",
            "open": 120.0,
            "high": 120.2,
            "low": 119.8,
            "close": 120.0,
            "volume": 500,
        })
    for i in range(15, 28):
        rows.append({
            "timestamp": start + timedelta(minutes=5 * i),
            "symbol": "EMA15TEST",
            "timeframe": "5m",
            "open": 100.0,
            "high": 100.2,
            "low": 99.8,
            "close": 100.0,
            "volume": 1000,
        })
    # Breakout bar at bar 28: closes at 101.6 (above 12-bar high 100.2, above EMA9, but below EMA15!)
    rows.append({
        "timestamp": start + timedelta(minutes=5 * 28),
        "symbol": "EMA15TEST",
        "timeframe": "5m",
        "open": 100.05,
        "high": 101.8,
        "low": 100.0,
        "close": 101.6,
        "volume": 55000,
    })
    rows.append({
        "timestamp": start + timedelta(minutes=5 * 29),
        "symbol": "EMA15TEST",
        "timeframe": "5m",
        "open": 101.6,
        "high": 104.0,
        "low": 101.4,
        "close": 103.5,
        "volume": 12000,
    })
    df = pd.DataFrame(rows)

    cfg_require_ema15 = StrategyConfig(
        require_session_high_break=False,
        require_above_vwap=False,
        require_ema_trend=False,
        require_first_cross_all3=False,
        require_above_ema9_ema15=True,
        min_atr_mult=0.0,
        max_rvol=None,
        entry_mode="close",
    )
    trades_blocked, _ = run_backtest(df, cfg_require_ema15)
    assert len(trades_blocked) == 0

    cfg_allow_below_ema15 = StrategyConfig(
        require_session_high_break=False,
        require_above_vwap=False,
        require_ema_trend=False,
        require_first_cross_all3=False,
        require_above_ema9_ema15=False,
        min_atr_mult=0.0,
        max_coil_spread_pct=None,
        max_rvol=None,
        entry_mode="close",
    )
    trades_allowed, _ = run_backtest(df, cfg_allow_below_ema15)
    assert len(trades_allowed) == 1


def test_confirm_high_rejects_one_bar_fakeout_and_be_locks_profit():
    """Verify confirm_high skips 1-bar fakeouts that never break signal high, and be_trigger_r=1.0 saves +1R winners."""
    # 1) Fakeout: next bar never trades above signal candle high (101.8) -> confirm_high MUST skip!
    fakeout_bars = _build_session([
        (101.6, 101.7, 99.5, 99.8, 5000),  # High=101.7 < signal high 101.8 -> NO ENTRY!
        (99.8, 100.5, 99.0, 99.2, 3000),
    ])
    cfg_opt = StrategyConfig(
        rvol_threshold=3.0,
        breakout_lookback=10,
        baseline_bars=12,
        entry_mode="confirm_high",
        be_trigger_r=1.0,
    )
    trades_fake, _ = run_backtest(fakeout_bars, cfg_opt)
    assert len(trades_fake) == 0

    # 2) Confirmed breakout + BE lock: bar +1 breaks 101.8 (entry=101.8, SL=99.98, risk=1.82, +1R=103.62),
    #    bar +2 hits 104.2 (>= +1R, arms BE at ~102.00), bar +3 reverses to 99.5 -> exits at be_stop (NOT -1R stop)!
    confirmed_bars = _build_session([
        (101.7, 103.0, 101.6, 102.8, 8000),  # Breaks signal high 101.8 -> confirmed fill at 101.8!
        (102.8, 104.5, 102.6, 103.8, 6000),  # Hits +1R (>= 103.62) -> arms BE lock!
        (103.8, 103.9, 99.5, 99.8, 6000),    # Reverses -> stopped at net breakeven (~102.00), NOT 99.98!
        (99.8, 100.2, 99.5, 100.0, 3000),
    ])
    trades_ok, _ = run_backtest(confirmed_bars, cfg_opt)
    assert len(trades_ok) == 1
    tr = trades_ok.iloc[0]
    assert tr.entry_price == pytest.approx(101.8)
    assert tr.exit_reason == "be_stop"
    assert tr.net_return >= -1e-6


def test_skip_lunch_window_and_max_vwap_ext_filters():
    """Verify lunchtime (12:30-13:30) signals and overextended VWAP signals are filtered by defaults."""
    # Build a session where the breakout bar prints at 12:45 IST (inside 12:30-13:30 lunch window)
    start = datetime(2026, 12, 18, 11, 30)  # 15 quiet bars -> bar 15 is 12:45 IST
    rows = [
        {
            "timestamp": start + timedelta(minutes=5 * i),
            "symbol": "LUNCH",
            "timeframe": "5m",
            "open": 100.0,
            "high": 100.15,
            "low": 99.85,
            "close": 100.0,
            "volume": 3000,
        }
        for i in range(15)
    ]
    rows.extend([
        {"timestamp": start + timedelta(minutes=75), "symbol": "LUNCH", "timeframe": "5m", "open": 100.05, "high": 101.8, "low": 100.0, "close": 101.6, "volume": 55000},
        {"timestamp": start + timedelta(minutes=80), "symbol": "LUNCH", "timeframe": "5m", "open": 101.6, "high": 104.5, "low": 101.5, "close": 104.0, "volume": 12000},
        {"timestamp": start + timedelta(minutes=85), "symbol": "LUNCH", "timeframe": "5m", "open": 104.0, "high": 105.5, "low": 103.8, "close": 105.0, "volume": 12000},
    ])
    df = pd.DataFrame(rows)
    # Blocked when skip_lunch_window=True (default)
    t_blocked, _ = run_backtest(df, StrategyConfig(rvol_threshold=3.0, breakout_lookback=10, baseline_bars=12))
    assert len(t_blocked) == 0
    # Allowed when skip_lunch_window=False
    t_allowed, _ = run_backtest(
        df,
        StrategyConfig(rvol_threshold=3.0, breakout_lookback=10, baseline_bars=12, skip_lunch_window=False),
    )
    assert len(t_allowed) == 1


def test_coil_spread_blocks_late_extended_chase_and_high_price_stock_passes_turnover():
    """Verify max_coil_spread_pct blocks late fanned-out chases and min_volume=0 allows ₹460+ stocks with ₹50L+ turnover."""
    start = datetime(2026, 12, 17, 10, 0)
    # 1) High-priced stock (₹460, like CENTENKA): 12,000 shares = ₹55.6L turnover (< 25k shares!) -> MUST pass default min_volume=0!
    rows = [
        {
            "timestamp": start + timedelta(minutes=5 * i),
            "symbol": "HIGHPX",
            "timeframe": "5m",
            "open": 456.0,
            "high": 456.5,
            "low": 455.5,
            "close": 456.0,
            "volume": 600,
        }
        for i in range(15)
    ]
    rows.extend([
        {"timestamp": start + timedelta(minutes=75), "symbol": "HIGHPX", "timeframe": "5m", "open": 456.2, "high": 463.8, "low": 456.0, "close": 463.2, "volume": 12000},
        {"timestamp": start + timedelta(minutes=80), "symbol": "HIGHPX", "timeframe": "5m", "open": 463.5, "high": 475.0, "low": 463.0, "close": 473.0, "volume": 5000},
        {"timestamp": start + timedelta(minutes=85), "symbol": "HIGHPX", "timeframe": "5m", "open": 473.0, "high": 480.0, "low": 472.0, "close": 478.0, "volume": 4000},
    ])
    df_hi = pd.DataFrame(rows)
    trades_hi, _ = run_backtest(df_hi, StrategyConfig())
    assert len(trades_hi) == 1

    # 2) Late extended rally where EMA9/EMA15/VWAP have already fanned out > 1.5% before the spike -> blocked by default max_coil_spread_pct=0.008!
    late_rows = []
    px = 100.0
    for i in range(15):
        px = 100.0 + i * 0.6  # Persistent trend spreads EMA9, EMA15, and VWAP well beyond 0.8%
        late_rows.append({
            "timestamp": start + timedelta(minutes=5 * i),
            "symbol": "LATECHASE",
            "timeframe": "5m",
            "open": px - 0.1,
            "high": px + 0.15,
            "low": px - 0.15,
            "close": px,
            "volume": 3000,
        })
    late_rows.extend([
        {"timestamp": start + timedelta(minutes=75), "symbol": "LATECHASE", "timeframe": "5m", "open": px, "high": px + 2.6, "low": px - 0.1, "close": px + 2.4, "volume": 55000},
        {"timestamp": start + timedelta(minutes=80), "symbol": "LATECHASE", "timeframe": "5m", "open": px + 2.4, "high": px + 4.5, "low": px + 2.2, "close": px + 4.0, "volume": 12000},
        {"timestamp": start + timedelta(minutes=85), "symbol": "LATECHASE", "timeframe": "5m", "open": px + 4.0, "high": px + 5.5, "low": px + 3.8, "close": px + 5.0, "volume": 12000},
    ])
    df_late = pd.DataFrame(late_rows)
    t_coil_blocked, _ = run_backtest(
        df_late,
        StrategyConfig(require_first_cross_all3=False, min_atr_mult=3.0, max_coil_spread_pct=0.008),
    )
    assert len(t_coil_blocked) == 0
    t_coil_off, _ = run_backtest(
        df_late,
        StrategyConfig(require_first_cross_all3=False, min_atr_mult=3.0, max_coil_spread_pct=None, max_vwap_ext_pct=None, max_session_high_ext_pct=None),
    )
    assert len(t_coil_off) == 1


def test_strict_first_cross_enters_on_bar1_blocks_late_bar2_and_climax_rvol():
    """Verify default StrategyConfig strictly enters on 1st EMA9/EMA15/VWAP cross and blocks late bar #2 & >30x climax spikes."""
    start = datetime(2026, 12, 18, 10, 0)
    base_rows = [
        {
            "timestamp": start + timedelta(minutes=5 * i),
            "symbol": "FC1",
            "timeframe": "5m",
            "open": 100.0,
            "high": 100.15,
            "low": 99.85,
            "close": 100.0,
            "volume": 3000,
        }
        for i in range(15)
    ]

    # 1) Late Bar #2: Bar 15 already quietly closed above EMA9/EMA15/VWAP, then Bar 16 surges -> MUST be blocked by strict First-Cross!
    late_bar2 = pd.DataFrame(base_rows + [
        {"timestamp": start + timedelta(minutes=75), "symbol": "FC1", "timeframe": "5m", "open": 100.0, "high": 100.4, "low": 100.0, "close": 100.35, "volume": 4000},
        {"timestamp": start + timedelta(minutes=80), "symbol": "FC1", "timeframe": "5m", "open": 100.35, "high": 102.0, "low": 100.3, "close": 101.9, "volume": 55000},
        {"timestamp": start + timedelta(minutes=85), "symbol": "FC1", "timeframe": "5m", "open": 101.9, "high": 104.5, "low": 101.8, "close": 104.0, "volume": 12000},
        {"timestamp": start + timedelta(minutes=90), "symbol": "FC1", "timeframe": "5m", "open": 104.0, "high": 105.0, "low": 103.8, "close": 104.8, "volume": 10000},
    ])
    t_late_bar2, _ = run_backtest(late_bar2, StrategyConfig())
    assert len(t_late_bar2) == 0

    # 2) Climax >30x RVOL spike on Bar 15 (40x RVOL = 120,000 vs 3,000 SMA50) -> MUST be blocked by default max_rvol=30.0!
    climax_df = pd.DataFrame(base_rows + [
        {"timestamp": start + timedelta(minutes=75), "symbol": "FC1", "timeframe": "5m", "open": 100.05, "high": 101.8, "low": 100.0, "close": 101.6, "volume": 120000},
        {"timestamp": start + timedelta(minutes=80), "symbol": "FC1", "timeframe": "5m", "open": 101.6, "high": 104.0, "low": 101.5, "close": 103.5, "volume": 12000},
        {"timestamp": start + timedelta(minutes=85), "symbol": "FC1", "timeframe": "5m", "open": 103.5, "high": 105.0, "low": 103.2, "close": 104.6, "volume": 10000},
    ])
    t_climax, _ = run_backtest(climax_df, StrategyConfig())
    assert len(t_climax) == 0

    # 3) Clean Bar #1 First-Cross (18.3x RVOL, ₹55.9L turnover, +1.55% body, DayHi +1.45%) -> MUST fire!
    clean_fc1 = pd.DataFrame(base_rows + [
        {"timestamp": start + timedelta(minutes=75), "symbol": "FC1", "timeframe": "5m", "open": 100.05, "high": 101.8, "low": 100.0, "close": 101.6, "volume": 55000},
        {"timestamp": start + timedelta(minutes=80), "symbol": "FC1", "timeframe": "5m", "open": 101.6, "high": 104.0, "low": 101.5, "close": 103.5, "volume": 12000},
        {"timestamp": start + timedelta(minutes=85), "symbol": "FC1", "timeframe": "5m", "open": 103.5, "high": 105.0, "low": 103.2, "close": 104.6, "volume": 10000},
    ])
    t_clean, _ = run_backtest(clean_fc1, StrategyConfig())
    assert len(t_clean) == 1
    assert str(t_clean.iloc[0]["signal_time"]).endswith("11:15:00")






