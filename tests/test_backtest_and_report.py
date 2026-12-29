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
    # Breakout candle: low=100.0, close=102.0, high=102.2 -> risk ~= 2.02 (with 0.02% SL buffer -> SL=99.98, TP1=106.04)
    # Volume=110,000 (36.7x RVOL, turnover ₹1.12Cr, body +1.95%, close_pos 0.91, DayHi +1.85%, ATR ~7x) — passes all SIGACHI defaults!
    rows.append({
        "timestamp": start + timedelta(minutes=5 * 15),
        "symbol": "TEST",
        "timeframe": "5m",
        "open": 100.05,
        "high": 102.2,
        "low": 100.0,
        "close": 102.0,
        "volume": 110000,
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
    # Entry=102.0, SL=99.98 (100 * 0.9998), risk=2.02, TP1=106.04
    bars = _build_session([
        (102.0, 106.5, 101.9, 106.2, 8000),  # Hits TP1 (106.04), stays above EMA9
        (106.2, 108.0, 105.8, 107.5, 6000),  # Continues up above EMA9
        (107.5, 107.6, 101.0, 101.2, 6000),  # Closes below EMA9 -> EMA9 trail exit!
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
    # Entry=102.0, SL=99.98. Bar 1 dips to 99.95 (hits SL), then Bar 2 rallies past TP1 (106.04).
    bars = _build_session([
        (101.9, 102.1, 99.95, 100.5, 5000),  # Triggers SL (<= 99.98)
        (100.5, 107.0, 100.5, 106.5, 9000),  # Later hits TP1 -> shakeout detected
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
        (102.0, 107.0, 101.9, 106.8, 8000),  # Breaks signal high 102.2 & hits TP1
        (106.8, 109.0, 106.5, 108.5, 8000),  # Above EMA9
        (108.5, 110.5, 108.0, 110.0, 8000),  # EOD close above EMA9 -> EOD exit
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
    assert tr.exit_price == pytest.approx(110.0)
    assert metrics["eod_exits"] == 1
    assert metrics["win_rate"] == pytest.approx(1.0)


def test_optimization_and_pdf_report_generation(tmp_path):
    bars = pd.read_csv("data/sigachi_sample_5m.csv")
    # Bundled 28-bar truncated SIGACHI sample starts at 12:30 (no morning bars -> wider synthetic ATR & VWAP drift)
    base = StrategyConfig(min_atr_mult=2.0, max_coil_spread_pct=0.012)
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
    assert str(best_trades.iloc[0]["signal_time"]).endswith("14:25:00")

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
        min_prev_day_range_pct=None,
        enable_early_escalation_track=False,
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

    # 3) Real SIGACHI 28-bar truncated sample fires on the explosive 14:25 massive-volume blast (62x RVOL, ₹2.12Cr turnover)!
    sigachi = pd.read_csv("data/sigachi_sample_5m.csv")
    s_trades, s_metrics = run_backtest(
        sigachi,
        StrategyConfig(min_atr_mult=2.0, max_coil_spread_pct=0.012),
    )
    assert len(s_trades) == 1
    assert str(s_trades.iloc[0]["signal_time"]).endswith("14:25:00")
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
        "high": 102.2,
        "low": 100.0,
        "close": 102.0,
        "volume": 110000,
    })
    rows.append({
        "timestamp": d12 + timedelta(minutes=80),
        "symbol": "DRYTEST",
        "timeframe": "5m",
        "open": 102.0,
        "high": 106.5,
        "low": 101.9,
        "close": 105.5,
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
        min_prev_day_range_pct=None,
        enable_early_escalation_track=False,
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
        min_prev_day_range_pct=None,
        enable_early_escalation_track=False,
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
    # Breakout bar at bar 28: closes at 102.0 (above 12-bar high 100.2, above EMA9, but below EMA15!)
    rows.append({
        "timestamp": start + timedelta(minutes=5 * 28),
        "symbol": "EMA15TEST",
        "timeframe": "5m",
        "open": 100.05,
        "high": 102.2,
        "low": 100.0,
        "close": 102.0,
        "volume": 110000,
    })
    rows.append({
        "timestamp": start + timedelta(minutes=5 * 29),
        "symbol": "EMA15TEST",
        "timeframe": "5m",
        "open": 102.0,
        "high": 104.5,
        "low": 101.8,
        "close": 104.0,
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
    # 1) Fakeout: next bar never trades above signal candle high (102.2) -> confirm_high MUST skip!
    fakeout_bars = _build_session([
        (102.0, 102.1, 99.5, 99.8, 5000),  # High=102.1 < signal high 102.2 -> NO ENTRY!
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

    # 2) Confirmed breakout + BE lock: bar +1 breaks 102.2 (entry=102.2, SL=99.98, risk=2.22, +1R=104.42),
    #    bar +2 hits 105.0 (>= +1R, arms BE at ~102.40), bar +3 reverses to 99.5 -> exits at be_stop (NOT -1R stop)!
    confirmed_bars = _build_session([
        (102.1, 103.4, 102.0, 103.2, 8000),  # Breaks signal high 102.2 -> confirmed fill at 102.2!
        (103.2, 105.0, 103.0, 104.2, 6000),  # Hits +1R (>= 104.42) -> arms BE lock!
        (104.2, 104.3, 99.5, 99.8, 6000),    # Reverses -> stopped at net breakeven (~102.40), NOT 99.98!
        (99.8, 100.2, 99.5, 100.0, 3000),
    ])
    trades_ok, _ = run_backtest(confirmed_bars, cfg_opt)
    assert len(trades_ok) == 1
    tr = trades_ok.iloc[0]
    assert tr.entry_price == pytest.approx(102.2)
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
        {"timestamp": start + timedelta(minutes=75), "symbol": "LUNCH", "timeframe": "5m", "open": 100.05, "high": 102.2, "low": 100.0, "close": 102.0, "volume": 110000},
        {"timestamp": start + timedelta(minutes=80), "symbol": "LUNCH", "timeframe": "5m", "open": 102.0, "high": 105.0, "low": 101.9, "close": 104.5, "volume": 12000},
        {"timestamp": start + timedelta(minutes=85), "symbol": "LUNCH", "timeframe": "5m", "open": 104.5, "high": 106.0, "low": 104.2, "close": 105.5, "volume": 12000},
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
    """Verify max_coil_spread_pct blocks late fanned-out chases and min_volume=0 allows ₹460+ stocks with ₹1Cr+ turnover."""
    start = datetime(2026, 12, 17, 10, 0)
    # 1) High-priced stock (₹460, like CENTENKA): 23,000 shares = ₹1.07Cr turnover (< 25k shares!) -> MUST pass default min_volume=0!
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
        {"timestamp": start + timedelta(minutes=75), "symbol": "HIGHPX", "timeframe": "5m", "open": 456.2, "high": 465.5, "low": 456.0, "close": 464.5, "volume": 23000},
        {"timestamp": start + timedelta(minutes=80), "symbol": "HIGHPX", "timeframe": "5m", "open": 464.8, "high": 476.0, "low": 464.0, "close": 474.0, "volume": 5000},
        {"timestamp": start + timedelta(minutes=85), "symbol": "HIGHPX", "timeframe": "5m", "open": 474.0, "high": 482.0, "low": 473.0, "close": 480.0, "volume": 4000},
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
        {"timestamp": start + timedelta(minutes=75), "symbol": "LATECHASE", "timeframe": "5m", "open": px, "high": px + 2.6, "low": px - 0.1, "close": px + 2.4, "volume": 110000},
        {"timestamp": start + timedelta(minutes=80), "symbol": "LATECHASE", "timeframe": "5m", "open": px + 2.4, "high": px + 4.5, "low": px + 2.2, "close": px + 4.0, "volume": 12000},
        {"timestamp": start + timedelta(minutes=85), "symbol": "LATECHASE", "timeframe": "5m", "open": px + 4.0, "high": px + 5.5, "low": px + 3.8, "close": px + 5.0, "volume": 12000},
    ])
    df_late = pd.DataFrame(late_rows)
    t_coil_blocked, _ = run_backtest(
        df_late,
        StrategyConfig(min_atr_mult=3.0, max_coil_spread_pct=0.008),
    )
    assert len(t_coil_blocked) == 0
    t_coil_off, _ = run_backtest(
        df_late,
        StrategyConfig(min_atr_mult=3.0, max_coil_spread_pct=None, max_vwap_ext_pct=None),
    )
    assert len(t_coil_off) == 1


def test_sigachi_fast_move_timeout_daily_cap_and_uncapped_rvol():
    """Verify SIGACHI defaults: uncapped 98x RVOL fires, 12-bar timeout cuts dead trades, max 3/day cap works, and >3.2% risk is blocked."""
    start = datetime(2026, 12, 18, 10, 0)

    def _make_symbol_bars(sym: str, sig_vol: int, post_bars: list[tuple[float, float, float, float, int]], sig_bar_offset: int = 0, sig_high: float = 102.2, sig_close: float = 102.0):
        rows = [
            {
                "timestamp": start + timedelta(minutes=5 * (i + sig_bar_offset)),
                "symbol": sym,
                "timeframe": "5m",
                "open": 100.0,
                "high": 100.15,
                "low": 99.85,
                "close": 100.0,
                "volume": 3000,
            }
            for i in range(15)
        ]
        rows.append({
            "timestamp": start + timedelta(minutes=5 * (15 + sig_bar_offset)),
            "symbol": sym,
            "timeframe": "5m",
            "open": 100.05,
            "high": sig_high,
            "low": 100.0,
            "close": sig_close,
            "volume": sig_vol,
        })
        for k, (o, h, l, c, v) in enumerate(post_bars, start=16 + sig_bar_offset):
            rows.append({
                "timestamp": start + timedelta(minutes=5 * k),
                "symbol": sym,
                "timeframe": "5m",
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
            })
        return pd.DataFrame(rows)

    # 1) Massive SIGACHI-like 98x RVOL blast (300,000 vs 3,000 SMA50) -> MUST NOT be capped!
    rocket_bars = _make_symbol_bars("SIGTEST", 300000, [
        (102.1, 103.5, 102.0, 103.3, 15000),  # Confirms >102.2 -> entry 102.2
        (103.3, 108.0, 103.2, 107.5, 20000),  # Hits TP1 quickly in 1 bar!
        (107.5, 109.5, 107.0, 109.0, 12000),
    ])
    t_rocket, _ = run_backtest(rocket_bars, StrategyConfig())
    assert len(t_rocket) == 1
    assert t_rocket.iloc[0]["rvol"] > 90.0
    assert bool(t_rocket.iloc[0]["tp1_hit"]) is True

    # 2) Stalled breakout that never reaches +1.0R (104.42) within 12 bars -> exits at bar 12 via time_stop!
    stalled_post = [(102.1, 102.8, 101.8, 102.3, 8000)] + [(102.3, 102.9, 101.9, 102.2, 4000)] * 20
    stalled_bars = _make_symbol_bars("STALL", 150000, stalled_post)
    t_stall, m_stall = run_backtest(stalled_bars, StrategyConfig())
    assert len(t_stall) == 1
    assert t_stall.iloc[0]["exit_reason"] == "time_stop"
    assert int(t_stall.iloc[0]["holding_bars"]) == 12
    assert m_stall["time_stop_exits"] == 1

    # 3) Wide confirm_high candle whose actual entry-to-SL risk exceeds 3.2% (high=103.6, low=100.0 -> 3.49%) -> MUST be blocked!
    wide_bars = _make_symbol_bars("WIDE", 150000, [
        (103.2, 104.5, 103.0, 104.0, 15000),
        (104.0, 106.0, 103.8, 105.5, 12000),
    ], sig_high=103.6, sig_close=103.1)
    t_wide, _ = run_backtest(wide_bars, StrategyConfig())
    assert len(t_wide) == 0

    # 4) Daily cap: 5 valid signals on the same day -> max_trades_per_day=3 keeps only the first 3 chronologically!
    multi_df = pd.concat([
        _make_symbol_bars(f"SYM{k}", 150000, [
            (102.1, 103.5, 102.0, 103.3, 15000),
            (103.3, 108.0, 103.2, 107.5, 20000),
            (107.5, 109.5, 107.0, 109.0, 12000),
        ], sig_bar_offset=k)
        for k in range(5)
    ], ignore_index=True)
    t_capped, _ = run_backtest(multi_df, StrategyConfig())
    assert len(t_capped) == 3
    assert list(t_capped["symbol"]) == ["SYM0", "SYM1", "SYM2"]

    # 5) CLI backtest defaults must match StrategyConfig() 100% identically
    from volscan.cli import build_parser, config_from_args

    cli_cfg = config_from_args(build_parser().parse_args(["backtest", "--csv", "data/sigachi_sample_5m.csv"]))
    assert cli_cfg == StrategyConfig()


def test_prev_day_range_and_dual_track_two_bar_escalation():
    """Verify prior-day range elasticity rejects sluggish <2% stocks and Track A fires 1 bar earlier at T0+1 CLOSE."""
    base_day = datetime(2026, 12, 1, 9, 15)

    def _build_multiday(symbol: str, prev_day_high: float, prev_day_low: float, two_bar_only: bool) -> pd.DataFrame:
        rows = []
        # 10 prior sessions: first 5 higher vol (200k/day), next 5 dry (60k/day -> dry_ratio = 0.46 <= 0.65)
        for d in range(10):
            day_start = base_day + timedelta(days=d)
            bvol = 10000 if d < 5 else 3000
            for b in range(20):
                hi = prev_day_high if (d == 9 and b == 10) else 100.2
                lo = prev_day_low if (d == 9 and b == 11) else 99.8
                rows.append({
                    "timestamp": day_start + timedelta(minutes=5 * b),
                    "symbol": symbol,
                    "timeframe": "5m",
                    "open": 100.0,
                    "high": hi,
                    "low": lo,
                    "close": 100.0,
                    "volume": bvol,
                })
        # Day 11: 16 quiet coil bars (09:15-10:30), then 2-bar Coil -> Ignition -> Volume Escalation!
        d11 = base_day + timedelta(days=10)
        for b in range(16):
            rows.append({
                "timestamp": d11 + timedelta(minutes=5 * b),
                "symbol": symbol,
                "timeframe": "5m",
                "open": 100.0,
                "high": 100.15,
                "low": 99.85,
                "close": 100.0,
                "volume": 1500,
            })
        # Bar T-1 (10:35): Coiled ignition (vol=18k -> RVOL~7x, turnover=₹18L < ₹1Cr so Core won't fire!)
        rows.append({
            "timestamp": d11 + timedelta(minutes=80),
            "symbol": symbol,
            "timeframe": "5m",
            "open": 100.0,
            "high": 101.2,
            "low": 99.95,
            "close": 101.0,
            "volume": 18000,
        })
        # Bar T (10:40): Volume-Escalation (vol=55k -> 3.0x prev bar, ~24x RVOL, 91% of 5d daily vol!, turnover=₹56.9L!)
        # Note: turnover ₹56.9L < ₹1Cr so Core H25 cannot fire, ONLY Track A (Early 2-Bar Close) fires at 10:40 CLOSE!
        bar_t_vol = 55000 if two_bar_only else 120000
        rows.append({
            "timestamp": d11 + timedelta(minutes=85),
            "symbol": symbol,
            "timeframe": "5m",
            "open": 101.0,
            "high": 103.6,
            "low": 100.9,
            "close": 103.4,
            "volume": bar_t_vol,
        })
        # Follow-through bars
        rows.append({
            "timestamp": d11 + timedelta(minutes=90),
            "symbol": symbol,
            "timeframe": "5m",
            "open": 103.4,
            "high": 109.5,
            "low": 103.2,
            "close": 109.0,
            "volume": 30000,
        })
        rows.append({
            "timestamp": d11 + timedelta(minutes=95),
            "symbol": symbol,
            "timeframe": "5m",
            "open": 109.0,
            "high": 110.0,
            "low": 108.5,
            "close": 109.5,
            "volume": 20000,
        })
        return pd.DataFrame(rows)

    # 1) Sluggish prior day (range 1.0% < 2.0%) MUST be rejected by both tracks
    sluggish_df = _build_multiday("SLUG", prev_day_high=100.5, prev_day_low=99.5, two_bar_only=False)
    t_slug, _ = run_backtest(sluggish_df, StrategyConfig())
    assert len(t_slug) == 0

    # 2) Elastic prior day (range 3.0% >= 2.0%) + ₹57L 2-bar escalation:
    #    - Core-only (enable_early_escalation_track=False) misses it (< ₹1Cr turnover)
    #    - Dual-track (default StrategyConfig()) catches it AT 10:40 CLOSE via early_2bar_close!
    elastic_df = _build_multiday("ROCKET", prev_day_high=101.5, prev_day_low=98.5, two_bar_only=True)
    t_core_only, _ = run_backtest(elastic_df, StrategyConfig(enable_early_escalation_track=False))
    assert len(t_core_only) == 0

    t_dual, _ = run_backtest(elastic_df, StrategyConfig())
    assert len(t_dual) == 1
    assert t_dual.iloc[0]["signal_track"] == "early_2bar_close"
    # Entry happens immediately at Bar T close (signal_time == entry_time == 10:40, 1 bar earlier than confirm_high!)
    assert t_dual.iloc[0]["entry_time"] == t_dual.iloc[0]["signal_time"]
    assert float(t_dual.iloc[0]["net_return"]) > 0.05


def test_anti_failure_guards_body_to_range_atr_floor_and_core_10d_trend():
    """Verify the 3 Round-7 anti-failure guards: body/range >= 0.50, prior ATR >= 0.20%, and Core-only 10d trend >= 0%."""
    from volscan.config import build_early_escalation_config
    from volscan.indicators import add_features, qualify_signals

    base = StrategyConfig()
    early = build_early_escalation_config(base)
    assert base.min_body_to_range == pytest.approx(0.50)
    assert early.min_body_to_range == pytest.approx(0.50)
    assert base.min_prior_atr_pct == pytest.approx(0.0020)
    assert early.min_prior_atr_pct == pytest.approx(0.0020)
    assert base.min_prior_10d_return_pct == pytest.approx(0.0)
    assert early.min_prior_10d_return_pct is None  # Track A catalyst reversals stay uncapped!

    # Build 15 sessions so prior_10d_return_pct is populated on Day 15
    def _make_dataset(sym: str, day1_px: float, day14_px: float, bar_atr: float, sig_open: float, sig_high: float, sig_low: float, sig_close: float):
        rows = []
        base_day = datetime(2026, 11, 1, 9, 15)
        for d in range(14):
            day_start = base_day + timedelta(days=d)
            px = day1_px + (day14_px - day1_px) * (d / 13.0)
            bar_vol = 6000 if d < 9 else 1200  # dry last 5d
            for b in range(15):
                hi = px + (px * 0.015 if b == 0 else bar_atr * 0.5)
                lo = px - (px * 0.015 if b == 0 else bar_atr * 0.5)
                rows.append({
                    "timestamp": day_start + timedelta(minutes=5 * b),
                    "symbol": sym, "timeframe": "5m",
                    "open": px, "high": hi, "low": lo, "close": px, "volume": bar_vol,
                })
        d15 = base_day + timedelta(days=14)
        px = day14_px
        for b in range(15):
            rows.append({
                "timestamp": d15 + timedelta(minutes=5 * b),
                "symbol": sym, "timeframe": "5m",
                "open": px, "high": px + bar_atr * 0.5, "low": px - bar_atr * 0.5, "close": px, "volume": 1000,
            })
        # Signal candle at 10:30 (bar 15)
        rows.append({
            "timestamp": d15 + timedelta(minutes=75),
            "symbol": sym, "timeframe": "5m",
            "open": sig_open, "high": sig_high, "low": sig_low, "close": sig_close, "volume": 150000,
        })
        return pd.DataFrame(rows)

    # 1) Clean uptrend Core breakout passes all 3 guards
    clean_df = _make_dataset("CLEAN", 95.0, 100.0, bar_atr=0.35, sig_open=100.1, sig_high=102.6, sig_low=100.0, sig_close=102.5)
    f_clean = add_features(clean_df, base)
    assert bool(qualify_signals(f_clean, base).iloc[-1]) is True

    # 2) Two-sided climax spinning top (body/range = 0.38 < 0.50, close_pos = 0.72 >= 0.70) MUST be rejected!
    climax_df = _make_dataset("CLIMAX", 95.0, 100.0, bar_atr=0.35, sig_open=101.0, sig_high=103.5, sig_low=99.8, sig_close=102.5)
    f_climax = add_features(climax_df, base)
    assert float(f_climax["body_to_range"].iloc[-1]) < 0.50
    assert bool(qualify_signals(f_climax, base).iloc[-1]) is False

    # 3) Dead-stock tiny prior ATR (0.10% < 0.20%) MUST be rejected!
    dead_df = _make_dataset("DEAD", 95.0, 100.0, bar_atr=0.10, sig_open=100.1, sig_high=102.6, sig_low=100.0, sig_close=102.5)
    f_dead = add_features(dead_df, base)
    assert float(f_dead["prior_atr_pct"].iloc[-1]) < 0.0020
    assert bool(qualify_signals(f_dead, base).iloc[-1]) is False

    # 4) 10-day downtrend (-8%) MUST be rejected by Core Track B, while disabling Core trend guard allows it
    down_df = _make_dataset("DOWN", 108.0, 100.0, bar_atr=0.35, sig_open=100.1, sig_high=102.6, sig_low=100.0, sig_close=102.5)
    f_down = add_features(down_df, base)
    assert float(f_down["prior_10d_return_pct"].iloc[-1]) < 0.0
    assert bool(qualify_signals(f_down, base).iloc[-1]) is False
    assert bool(qualify_signals(f_down, StrategyConfig(min_prior_10d_return_pct=None)).iloc[-1]) is True









def test_daily_bars_give_live_parity_prev_day_range_in_backtest():
    """True 1d bars must override 5m-aggregated daily context in backtests (live parity).

    Regression for LUXIND 2026-12-29: live fired (prev-day range from Yahoo 1d bars
    = 2.15%) while the backtest rejected the same candle because its 5m-aggregated
    prev-day range was 1.89% < 2.0%. With daily bars supplied, the backtest must
    use the daily-series value; without them (or for symbols missing from the daily
    file) it must keep the aggregated value. The signal session's own daily bar
    must never leak into that session's context (no lookahead).
    """
    from volscan.indicators import add_features

    base_day = datetime(2026, 12, 1, 9, 15)
    symbol = "LUXPAR"
    rows = []
    # 10 prior sessions: first 5 at 200k/day, next 5 dry at 60k/day.
    # Last prior session's *5m-aggregated* range is only 1.0% (sluggish).
    for d in range(10):
        day_start = base_day + timedelta(days=d)
        bvol = 10000 if d < 5 else 3000
        for b in range(20):
            hi = 100.5 if (d == 9 and b == 10) else 100.2
            lo = 99.5 if (d == 9 and b == 11) else 99.8
            rows.append({
                "timestamp": day_start + timedelta(minutes=5 * b),
                "symbol": symbol, "timeframe": "5m",
                "open": 100.0, "high": hi, "low": lo, "close": 100.0, "volume": bvol,
            })
    # Signal session: quiet coil, then 2-bar escalation (Early track only, as in
    # test_prev_day_range_and_dual_track_two_bar_escalation).
    d11 = base_day + timedelta(days=10)
    for b in range(16):
        rows.append({
            "timestamp": d11 + timedelta(minutes=5 * b),
            "symbol": symbol, "timeframe": "5m",
            "open": 100.0, "high": 100.15, "low": 99.85, "close": 100.0, "volume": 1500,
        })
    rows.append({
        "timestamp": d11 + timedelta(minutes=80),
        "symbol": symbol, "timeframe": "5m",
        "open": 100.0, "high": 101.2, "low": 99.95, "close": 101.0, "volume": 18000,
    })
    rows.append({
        "timestamp": d11 + timedelta(minutes=85),
        "symbol": symbol, "timeframe": "5m",
        "open": 101.0, "high": 103.6, "low": 100.9, "close": 103.4, "volume": 55000,
    })
    rows.append({
        "timestamp": d11 + timedelta(minutes=90),
        "symbol": symbol, "timeframe": "5m",
        "open": 103.4, "high": 109.5, "low": 103.2, "close": 109.0, "volume": 30000,
    })
    rows.append({
        "timestamp": d11 + timedelta(minutes=95),
        "symbol": symbol, "timeframe": "5m",
        "open": 109.0, "high": 110.0, "low": 108.5, "close": 109.5, "volume": 20000,
    })
    intraday = pd.DataFrame(rows)

    def _daily(sym: str) -> pd.DataFrame:
        drows = []
        for d in range(11):
            vol = 200000 if d < 5 else (60000 if d < 10 else 80000)
            if d == 9:
                # True daily bar of last prior session: range 3.0% (auction print
                # present in 1d H/L but absent from the 5m aggregates above).
                o, h, l, c = 100.0, 101.5, 98.5, 100.0
            elif d == 10:
                # Signal session's own daily bar is tight (0.3% range on H/L as
                # printed up to its close row values) — must not affect its own day.
                o, h, l, c = 100.0, 100.2, 99.9, 109.5
            else:
                o, h, l, c = 100.0, 100.2, 99.8, 100.0
            drows.append({
                "timestamp": base_day + timedelta(days=d),
                "symbol": sym, "timeframe": "1d",
                "open": o, "high": h, "low": l, "close": c, "volume": vol,
            })
        return pd.DataFrame(drows)

    daily = _daily(symbol)
    cfg = StrategyConfig()
    signal_session = (base_day + timedelta(days=10)).date()

    # Feature-level: aggregated prev-day range 1.0% vs daily-derived 3.0%.
    f_agg = add_features(intraday, cfg)
    assert float(f_agg.loc[f_agg["session"] == signal_session, "prev_day_range_pct"].iloc[0]) == pytest.approx(0.01)
    f_dly = add_features(intraday, cfg, daily_bars=daily)
    assert float(f_dly.loc[f_dly["session"] == signal_session, "prev_day_range_pct"].iloc[0]) == pytest.approx(0.03)

    # Backtest-level: rejected without daily bars, trades (Early 2-bar close) with them.
    t_agg, _ = run_backtest(intraday, cfg)
    assert len(t_agg) == 0
    t_dly, _ = run_backtest(intraday, cfg, daily_bars=daily)
    assert len(t_dly) == 1
    assert t_dly.iloc[0]["signal_track"] == "early_2bar_close"

    # Fallback: daily file without this symbol keeps aggregated behavior.
    t_other, _ = run_backtest(intraday, cfg, daily_bars=_daily("OTHER"))
    assert len(t_other) == 0


def test_backtest_workflow_dispatch_inputs_within_github_limit():
    """GitHub rejects workflow_dispatch with >25 inputs (the file is exactly at the cap).

    Regression guard: adding a 26th input silently invalidates the whole
    NSE Backtest Engine workflow (no jobs are created). The live-parity daily
    context therefore must not add inputs — it auto-downloads 1d bars and pairs
    custom CSVs with a sibling '<name>_1d.csv' file instead.
    """
    import re
    from pathlib import Path

    text = Path(".github/workflows/backtest.yml").read_text(encoding="utf-8")
    section = text.split("workflow_dispatch:", 1)[1].split("permissions:", 1)[0]
    input_names = re.findall(r"^      ([a-z_]+):$", section, flags=re.M)
    assert 0 < len(input_names) <= 25
    # Live-parity daily-context wiring must stay present in the workflow.
    assert "--daily-csv" in text
    assert "ohlcv_1d.csv" in text
