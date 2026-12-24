from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from volscan.backtest import run_backtest
from volscan.config import StrategyConfig
from volscan.nse_universe import (
    fetch_nse_intraday_universe,
    parse_dhan_scrip_master_csv,
    parse_nse_equity_csv,
    parse_nse_sec_list_csv,
)
from volscan.risk import (
    AlgoSafetyConfig,
    check_algo_entry_allowed,
    compute_position_size,
    compute_trade_plan,
    round_to_tick,
)
from volscan.scanner import format_alert, scan_bars


def _make_big_candle_session(
    *,
    entry_close: float = 103.0,
    sig_low: float = 99.8,
    sig_high: float = 103.2,
    post_bars: list[tuple[float, float, float, float, int]] | None = None,
    start_dt: datetime = datetime(2026, 12, 18, 10, 0),
) -> pd.DataFrame:
    rows = []
    for i in range(15):
        rows.append(
            {
                "timestamp": start_dt + timedelta(minutes=5 * i),
                "symbol": "BIGC",
                "timeframe": "5m",
                "open": 100.0,
                "high": 100.15,
                "low": 99.85,
                "close": 100.0,
                "volume": 3000,
            }
        )
    # Oversized breakout candle (e.g. close=103.0, low=99.8 -> raw risk ~3.13% > 2.5% Hybrid cap!)
    rows.append(
        {
            "timestamp": start_dt + timedelta(minutes=5 * 15),
            "symbol": "BIGC",
            "timeframe": "5m",
            "open": 100.05,
            "high": sig_high,
            "low": sig_low,
            "close": entry_close,
            "volume": 150000,
        }
    )
    post = post_bars or [
        (entry_close, entry_close + 6.0, entry_close - 0.5, entry_close + 5.5, 15000),
        (entry_close + 5.5, entry_close + 7.0, entry_close + 5.0, entry_close + 6.5, 12000),
    ]
    for k, (o, h, l, c, v) in enumerate(post, start=16):
        rows.append(
            {
                "timestamp": start_dt + timedelta(minutes=5 * k),
                "symbol": "BIGC",
                "timeframe": "5m",
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
            }
        )
    return pd.DataFrame(rows)


def test_hybrid_2_5_pct_sl_cap_unit_and_bharatcoal_example():
    # Normal candle (<= 2.5%): exact structural candle_low preserved, sl_capped=False
    normal = compute_trade_plan(
        entry_price=28.43,
        sig_high=28.50,
        sig_low=27.85,
        sl_buffer_pct=0.0002,
        max_sl_pct=0.025,
        tp1_rr=2.0,
        be_trigger_r=1.0,
    )
    assert normal is not None
    assert normal.sl_capped is False
    assert normal.stop_price == pytest.approx(27.85 * 0.9998)
    assert normal.raw_stop_price == pytest.approx(normal.stop_price)
    assert normal.risk_pct < 0.025

    # Oversized BHARATCOAL candle (Entry 28.70, Low 27.64 -> 3.71% raw risk) -> capped cleanly at 2.5%
    bharat = compute_trade_plan(
        entry_price=28.70,
        sig_high=28.75,
        sig_low=27.64,
        sl_buffer_pct=0.0002,
        max_sl_pct=0.025,
        tp1_rr=2.0,
        be_trigger_r=1.0,
        tick_size=0.05,
    )
    assert bharat is not None
    assert bharat.sl_capped is True
    assert bharat.raw_stop_price == pytest.approx(27.60)  # floor(27.634472, 0.05)
    assert bharat.stop_price == pytest.approx(27.95)      # floor(28.70 * 0.975 = 27.9825, 0.05)
    assert bharat.limit_entry_price == pytest.approx(28.85)  # ceil(28.70 * 1.0035, 0.05)
    assert bharat.tp1_price == pytest.approx(30.20)
    assert bharat.be_price == pytest.approx(29.45)


def test_hybrid_sl_cap_parity_between_backtest_scanner_and_telegram_alert():
    bars = _make_big_candle_session(entry_close=103.0, sig_low=99.8, sig_high=103.2)
    cfg = StrategyConfig(
        entry_mode="close",
        max_risk_pct=0.035,
        max_sl_pct=0.025,
        enable_early_escalation_track=False,
    )
    trades, metrics = run_backtest(bars, cfg)
    sigs = scan_bars(bars, cfg)

    assert len(trades) == 1
    assert len(sigs) == 1
    tr = trades.iloc[0]
    sig = sigs[0]

    assert bool(tr["sl_capped"]) is True
    assert sig.sl_capped is True
    assert tr["stop_price"] == pytest.approx(103.0 * (1.0 - 0.025))
    assert sig.stop_price == pytest.approx(tr["stop_price"])
    assert sig.raw_stop_price == pytest.approx(tr["raw_stop_price"])
    assert sig.tp1_price == pytest.approx(tr["tp1_price"])
    assert metrics["sl_capped_trades"] == 1

    alert_txt = format_alert(sig)
    assert "2.50% cap | Low ₹" in alert_txt
    assert "Limit Cap: ₹" in alert_txt
    assert "15:10 EOD" in alert_txt


def test_backtest_models_realistic_gap_down_stop_fill():
    # Entry=102.0, SL=99.98. Next bar GAPS DOWN open=98.50 (below SL 99.98) -> fill MUST be 98.50, not 99.98!
    bars = _make_big_candle_session(
        entry_close=102.0,
        sig_low=100.0,
        sig_high=102.2,
        post_bars=[
            (98.50, 99.20, 98.10, 98.80, 15000),
            (98.80, 99.50, 98.60, 99.10, 10000),
        ],
    )
    cfg = StrategyConfig(entry_mode="close", enable_early_escalation_track=False)
    trades, _ = run_backtest(bars, cfg)
    assert len(trades) == 1
    assert trades.iloc[0]["exit_reason"] == "stop"
    assert trades.iloc[0]["exit_price"] == pytest.approx(98.50)


def test_mandatory_15_10_ist_eod_square_off_before_dhan_rms():
    # Signal at 14:15, stays open past 15:10 -> MUST exit at 15:10 candle close (not 15:25!)
    start_dt = datetime(2026, 12, 18, 13, 0)  # bar 15 = 14:15
    # 14 post bars: 14:20 .. 15:25 (bar index 11 is 15:10)
    post_bars = []
    for k in range(14):
        px = 104.5 + k * 0.2
        post_bars.append((px, px + 0.3, px - 0.1, px + 0.1, 8000))
    # First bar breaks above TP1 (106.04) so momentum timeout never triggers; stays above EMA9 until EOD
    post_bars[0] = (102.5, 107.0, 102.2, 106.5, 15000)
    for k in range(1, 14):
        px = 106.5 + k * 0.3
        post_bars[k] = (px, px + 0.4, px - 0.1, px + 0.2, 9000)

    bars = _make_big_candle_session(
        entry_close=102.0,
        sig_low=100.0,
        sig_high=102.2,
        post_bars=post_bars,
        start_dt=start_dt,
    )
    cfg = StrategyConfig(entry_mode="close", enable_early_escalation_track=False)
    assert cfg.eod_time == "15:10"
    trades, _ = run_backtest(bars, cfg)
    assert len(trades) == 1
    assert trades.iloc[0]["exit_reason"] == "eod"
    assert pd.Timestamp(trades.iloc[0]["exit_time"]).strftime("%H:%M") == "15:10"


def test_parse_nse_and_dhan_eliminates_non_intraday_t2t_asm_gsm_and_tight_bands():
    eq_csv = "\n".join(
        [
            "SYMBOL,NAME OF COMPANY,SERIES,MARKET LOT",
            "RELIANCE,Reliance Industries Limited,EQ,1",
            "SIGACHI,Sigachi Industries Limited,EQ,1",
            "T2TSTOCK,Trade To Trade Ltd,BE,1",
            "SMESTOCK,SME Micro Corp,EQ,2000",
            "NIFTYBEES,Nippon India ETF Nifty 50 BeES,EQ,1",
            "XYZ-RE,XYZ Rights Entitlement,EQ,1",
            "SGBFEB32,Sovereign Gold Bond 2032,EQ,1",
            "BAND5,Five Percent Band Ltd,EQ,1",
            "ASMSTOCK,ASM Surveillance Ltd,EQ,1",
            "NOMIS,No Intraday Margin Ltd,EQ,1",
        ]
    )
    eq_syms = parse_nse_equity_csv(eq_csv, strict_equity_only=True)
    assert "RELIANCE" in eq_syms
    assert "SIGACHI" in eq_syms
    assert "T2TSTOCK" not in eq_syms
    assert "SMESTOCK" not in eq_syms
    assert "NIFTYBEES" not in eq_syms
    assert "XYZ-RE" not in eq_syms
    assert "SGBFEB32" not in eq_syms

    sec_csv = "\n".join(
        [
            "Symbol,Series,Security Name,Band",
            "RELIANCE,EQ,Reliance Industries,No Band",
            "SIGACHI,EQ,Sigachi Industries,20",
            "BAND10,EQ,Ten Percent Band,10",
            "BAND5,EQ,Five Percent Band,5",
            "BAND2,EQ,Two Percent Band,2",
            "LIVEBE,BE,Shifted To BE Today,5",
            "ASMSTOCK,EQ,ASM Surveillance Ltd,20",
            "NOMIS,EQ,No Intraday Margin Ltd,20",
        ]
    )
    allowed, bands, rejected = parse_nse_sec_list_csv(sec_csv, min_price_band_pct=10.0)
    assert {"RELIANCE", "SIGACHI", "BAND10"}.issubset(allowed)
    assert bands["RELIANCE"] is None
    assert bands["SIGACHI"] == 20.0
    assert "BAND5" not in allowed and "tight_circuit_band:5%" == rejected["BAND5"]
    assert "BAND2" not in allowed
    assert "LIVEBE" not in allowed and "non_eq_series:BE" == rejected["LIVEBE"]

    # Build a synthetic Dhan detailed CSV with >= 50 intraday-enabled rows so CO/BO enforcement activates
    dhan_header = (
        "EXCH_ID,SEGMENT,SECURITY_ID,INSTRUMENT,SERIES,SEM_TRADING_SYMBOL,LOT_SIZE,TICK_SIZE,"
        "ASM_GSM_FLAG,ASM_GSM_CATEGORY,BUY_SELL_INDICATOR,BRACKET_FLAG,COVER_FLAG,BUY_CO_MIN_MARGIN_PER"
    )
    dhan_rows = [
        dhan_header,
        "NSE,E,2885,EQUITY,EQ,RELIANCE,1,0.05,N,NA,A,Y,Y,20",
        "NSE,E,6720,EQUITY,EQ,SIGACHI,1,0.01,N,NA,A,Y,Y,25",
        "NSE,E,9001,EQUITY,EQ,ASMSTOCK,1,0.05,Y,ASM4,A,Y,Y,20",
        "NSE,E,9002,EQUITY,EQ,NOMIS,1,0.05,N,NA,A,N,N,0",
        "NSE,E,9003,EQUITY,BE,BESTK,1,0.05,N,NA,A,Y,Y,20",
        "NSE,E,9004,EQUITY,EQ,RESTRICT,1,0.05,N,NA,N,Y,Y,20",
    ]
    for idx in range(55):
        dhan_rows.append(f"NSE,E,{10000 + idx},EQUITY,EQ,LIQ{idx},1,0.05,N,NA,A,Y,Y,20")

    dhan_meta, dhan_rej = parse_dhan_scrip_master_csv("\n".join(dhan_rows))
    assert "RELIANCE" in dhan_meta and dhan_meta["RELIANCE"].security_id == "2885"
    assert "SIGACHI" in dhan_meta and dhan_meta["SIGACHI"].tick_size == pytest.approx(0.01)
    assert "ASMSTOCK" not in dhan_meta and "surveillance" in dhan_rej["ASMSTOCK"]
    assert "NOMIS" not in dhan_meta and dhan_rej["NOMIS"] == "dhan_intraday_disabled"
    assert "BESTK" not in dhan_meta
    assert "RESTRICT" not in dhan_meta


def test_fetch_nse_intraday_universe_intersects_sources_and_respects_blocklist(tmp_path: Path):
    eq_rows = ["SYMBOL,NAME OF COMPANY,SERIES,MARKET LOT"] + [
        f"SYM{i},Company {i} Ltd,EQ,1" for i in range(120)
    ]
    sec_rows = ["Symbol,Series,Band"] + [
        f"SYM{i},{'BE' if i == 1 else 'EQ'},{'5' if i == 2 else '20'}" for i in range(120)
    ]
    dhan_rows = [
        "EXCH_ID,SEGMENT,SECURITY_ID,INSTRUMENT,SERIES,SEM_TRADING_SYMBOL,LOT_SIZE,TICK_SIZE,"
        "ASM_GSM_FLAG,ASM_GSM_CATEGORY,BUY_SELL_INDICATOR,BRACKET_FLAG,COVER_FLAG,BUY_CO_MIN_MARGIN_PER"
    ] + [
        f"NSE,E,{5000 + i},EQUITY,EQ,SYM{i},1,0.05,{'Y' if i == 3 else 'N'},NA,A,"
        f"{'N' if i == 4 else 'Y'},{'N' if i == 4 else 'Y'},{'0' if i == 4 else '20'}"
        for i in range(120)
    ]

    blocked_file = tmp_path / "blocked.txt"
    blocked_file.write_text("# custom blocklist\nSYM5\n", encoding="utf-8")

    def fake_download(urls, timeout=25, attempts=3):
        u = urls[0]
        if "EQUITY_L" in u:
            return "\n".join(eq_rows)
        if "sec_list" in u:
            return "\n".join(sec_rows)
        return "\n".join(dhan_rows)

    with patch("volscan.nse_universe._download_text", side_effect=fake_download):
        syms, meta, desc = fetch_nse_intraday_universe(
            blocked_file=blocked_file,
            cache_dir=tmp_path / "cache",
            min_price_band_pct=10.0,
        )

    assert len(syms) == 115  # 120 minus SYM1(BE), SYM2(5% band), SYM3(ASM), SYM4(no MIS), SYM5(blocked)
    for excluded in ("SYM1", "SYM2", "SYM3", "SYM4", "SYM5"):
        assert excluded not in syms
    assert "SYM0" in syms and meta["SYM0"].security_id == "5000" and meta["SYM0"].price_band_pct == 20.0
    assert "intraday-safe EQ" in desc


def test_algo_risk_primitives_tick_rounding_sizing_and_guardrails():
    # Exact Decimal tick rounding (no float drift)
    assert round_to_tick(27.9825, 0.05, "floor") == 27.95
    assert round_to_tick(27.9825, 0.05, "ceil") == 28.0
    assert round_to_tick(28.431, 0.01, "nearest") == 28.43

    # Fixed-risk position sizing: ₹1,00,000 capital, 1% risk (₹1,000), entry ₹100, SL ₹97.50 (risk ₹2.50/sh) -> 400 shares,
    # capped by max_position_pct=0.25 (₹25,000 notional -> 250 shares)
    pos = compute_position_size(
        capital=100_000.0,
        risk_per_trade_pct=0.01,
        entry_price=100.0,
        stop_price=97.5,
        max_position_pct=0.25,
    )
    assert pos.quantity == 250
    assert pos.notional == pytest.approx(25_000.0)
    assert pos.risk_rupees == pytest.approx(625.0)

    # Guardrails block every dangerous live algo state
    safety = AlgoSafetyConfig()
    assert check_algo_entry_allowed(
        is_forming=True, open_positions=0, realized_daily_pnl_pct=0.0, current_hm_ist="11:15", safety=safety
    )[0] is False
    assert check_algo_entry_allowed(
        is_forming=False, open_positions=3, realized_daily_pnl_pct=0.0, current_hm_ist="11:15", safety=safety
    )[0] is False
    assert check_algo_entry_allowed(
        is_forming=False, open_positions=0, realized_daily_pnl_pct=-0.031, current_hm_ist="11:15", safety=safety
    )[0] is False
    assert check_algo_entry_allowed(
        is_forming=False, open_positions=0, realized_daily_pnl_pct=0.0, current_hm_ist="15:10", safety=safety
    )[0] is False
    # 17.5% gain on a 20% band (>= 85% of circuit band) -> blocked!
    assert check_algo_entry_allowed(
        is_forming=False,
        open_positions=0,
        realized_daily_pnl_pct=0.0,
        current_hm_ist="11:15",
        day_gain_pct=0.175,
        price_band_pct=20.0,
        safety=safety,
    )[0] is False
    # Clean confirmed entry inside window & away from circuit -> allowed!
    assert check_algo_entry_allowed(
        is_forming=False,
        open_positions=1,
        realized_daily_pnl_pct=0.01,
        current_hm_ist="11:15",
        day_gain_pct=0.05,
        price_band_pct=20.0,
        safety=safety,
    ) == (True, "ok")


def test_min_close_20_and_near_circuit_14_pct_guard_in_scanner():
    # Sub-₹20 penny stock must be rejected under default StrategyConfig (min_close=20.0)
    penny = _make_big_candle_session(entry_close=15.30, sig_low=14.95, sig_high=15.35)
    penny.loc[penny.index[:15], ["open", "high", "low", "close"]] = [15.0, 15.03, 14.97, 15.0]
    penny.loc[penny.index[15], "open"] = 15.01
    penny.loc[penny.index[15], "volume"] = 800000
    assert scan_bars(penny, StrategyConfig(entry_mode="close", enable_early_escalation_track=False)) == []

    # Stock already up +16% vs prior day's close (> 14% near-circuit cap) must be rejected!
    normal = _make_big_candle_session(entry_close=102.0, sig_low=100.0, sig_high=102.2)
    # Give it 2 sessions via daily_context with prev_day_close = 87.5 -> +16.57% gain!
    sigs = scan_bars(
        normal,
        StrategyConfig(entry_mode="close", enable_early_escalation_track=False),
        daily_context={"history_days": 20, "prev_day_close": 87.5, "prior_vol_dry_ratio": 0.4, "prev_day_range_pct": 0.03, "avg_daily_turnover_cr": 5.0},
    )
    assert sigs == []

    # Same stock up only +5% vs prior day's close (prev_day_close = 97.0) -> fires cleanly!
    sigs_ok = scan_bars(
        normal,
        StrategyConfig(entry_mode="close", enable_early_escalation_track=False),
        daily_context={"history_days": 20, "prev_day_close": 97.0, "prior_vol_dry_ratio": 0.4, "prev_day_range_pct": 0.03, "avg_daily_turnover_cr": 5.0},
    )
    assert len(sigs_ok) == 1
    assert sigs_ok[0].day_gain_pct == pytest.approx((102.0 - 97.0) / 97.0)


def _make_oswalpumps_coil_session() -> tuple[pd.DataFrame, dict]:
    """Reproduce OSWALPUMPS-like dead-flat tight coil at ₹202.50 followed by Bar #1 accumulation at 11:45."""
    start = datetime(2026, 12, 23, 9, 15)
    rows = []
    # 30 dead-flat coiled bars (09:15 to 11:40) around ₹202.50 with quiet 5,000 share volume
    for i in range(30):
        rows.append(
            {
                "timestamp": start + timedelta(minutes=5 * i),
                "symbol": "OSWALPUMPS",
                "timeframe": "5m",
                "open": 202.50,
                "high": 203.00,
                "low": 202.20,
                "close": 202.60,
                "volume": 5000,
            }
        )
    # Bar #1 (11:45 IST) at +95s elapsed: price breaks out cleanly to ₹206.00 (only +1.5% above VWAP),
    # actual partial volume = 16,000 shares (₹32.96L real turnover >= ₹25L; raw RVOL = 3.2x,
    # pace-projected RVOL = 3.2 * (300/95) = 10.1x >= 6.0x!).
    rows.append(
        {
            "timestamp": datetime(2026, 12, 23, 11, 45),
            "symbol": "OSWALPUMPS",
            "timeframe": "5m",
            "open": 203.10,
            "high": 206.20,
            "low": 202.90,
            "close": 206.00,
            "volume": 16000,
        }
    )
    daily_ctx = {
        "history_days": 22,
        "prev_day_close": 203.50,
        "recent_daily_vol": 180000.0,
        "baseline_daily_vol": 690000.0,
        "prior_vol_dry_ratio": 0.26,
        "prior_vol_dry_ratio_3d": 0.24,
        "avg_daily_turnover_cr": 4.2,
        "prev_day_range_pct": 0.032,
        "prior_10d_return_pct": 0.02,
        "daily_ema10_above_20": True,
        "pos_in_20d_range": 0.65,
    }
    return pd.DataFrame(rows), daily_ctx


def test_bar1_ignition_catches_first_running_accumulation_candle_early_and_blocks_late_bar2_chase(tmp_path: Path):
    from unittest.mock import MagicMock

    from volscan.live_yahoo import YahooLiveScanner
    from volscan.notifier import TelegramNotifier

    df_bar1, daily_ctx = _make_oswalpumps_coil_session()
    bar1_start = datetime(2026, 12, 23, 11, 45)
    bar1_boundary = datetime(2026, 12, 23, 11, 50)

    # Without bar1_ignition / pace projection, Bar #1 at +95s (raw RVOL 3.2x) would NOT fire on Core/Early
    assert scan_bars(df_bar1, StrategyConfig(), daily_context=daily_ctx, last_bar_only=True) == []

    # WITH Option 1 (Bar-1 Ignition + running-bar pace projection at +95s = 11:46:35 IST):
    # Fires IMMEDIATELY on Bar #1 at ₹206.00 instead of waiting for Bar #2 at ₹213.00!
    current_time = [bar1_start + timedelta(seconds=95)]
    bar2_row = pd.DataFrame(
        [
            {
                "timestamp": datetime(2026, 12, 23, 11, 50),
                "symbol": "OSWALPUMPS",
                "timeframe": "5m",
                "open": 209.50,
                "high": 214.00,
                "low": 209.00,
                "close": 213.00,
                "volume": 95000,
            }
        ]
    )
    active_frame = [df_bar1]

    mock_notifier = MagicMock(spec=TelegramNotifier)
    scanner = YahooLiveScanner(
        config=StrategyConfig(max_trades_per_day=3),
        symbols=["OSWALPUMPS"],
        notifier=mock_notifier,
        feed="yfinance",
        live_intrabar=True,
        bar1_ignition=True,
        min_forming_elapsed_s=45.0,
        confirm_watch=False,
        state_path=tmp_path / "bar1_seen.json",
        alert_log_path=tmp_path / "bar1_alerts.jsonl",
        batch_fetcher=lambda syms, **kw: {"OSWALPUMPS": active_frame[0].copy()},
        clock=lambda: current_time[0],
    )
    scanner.eligible_symbols = ["OSWALPUMPS"]
    scanner.daily_contexts = {"OSWALPUMPS": daily_ctx}
    scanner.buffers = {"OSWALPUMPS": df_bar1.iloc[:-1].copy()}

    fired_bar1, _ = scanner.scan_once(
        expected_bar_ts=bar1_start, boundary_ist=bar1_boundary, include_forming=True
    )
    assert len(fired_bar1) == 1
    sig = fired_bar1[0]
    assert sig.symbol == "OSWALPUMPS"
    assert sig.track == "bar1_ignition"
    assert sig.is_forming is True
    assert sig.entry_price == pytest.approx(206.00)
    assert sig.risk_pct is not None and sig.risk_pct < 0.02
    assert mock_notifier.send_async.call_count == 1

    alert_txt = mock_notifier.send_async.call_args_list[0].args[0]
    assert "BAR-1 IGNITION BREAKOUT" in alert_txt
    assert "RVOL(pace):" in alert_txt
    assert "Alert Sent: 2026-12-23 11:46:35 IST" in alert_txt

    # Later when Bar #2 (11:50 at ₹213.00) arrives, MUST NOT fire a duplicate late-chase alert!
    df_bar1_closed = df_bar1.copy()
    df_bar1_closed.loc[df_bar1_closed.index[-1], "volume"] = 55000
    active_frame[0] = pd.concat([df_bar1_closed, bar2_row], ignore_index=True)
    current_time[0] = datetime(2026, 12, 23, 11, 53, 5)
    fired_bar2, _ = scanner.scan_once(
        expected_bar_ts=datetime(2026, 12, 23, 11, 50),
        boundary_ist=datetime(2026, 12, 23, 11, 55),
        include_forming=True,
    )
    assert fired_bar2 == []
    assert mock_notifier.send_async.call_count == 1


def test_bar1_ignition_blocks_thin_turnover_spoof_and_overextended_vwap_chase():
    df_bar1, daily_ctx = _make_oswalpumps_coil_session()

    # 1) Thin spoof: only 2,000 shares (₹4.1L actual turnover < ₹25L) -> MUST NOT fire even at +45s!
    thin = df_bar1.copy()
    thin.loc[thin.index[-1], "volume"] = 2000
    assert (
        scan_bars(
            thin,
            StrategyConfig(),
            daily_context=daily_ctx,
            last_bar_only=True,
            is_forming=True,
            running_elapsed_s=45.0,
            bar1_ignition=True,
        )
        == []
    )

    # 2) Already-extended chase (+3.5% above VWAP > 2.5% anti-chase cap) -> MUST NOT fire on Bar-1 Ignition!
    chased = df_bar1.copy()
    chased.loc[chased.index[-1], "close"] = 210.50
    chased.loc[chased.index[-1], "high"] = 210.80
    assert (
        scan_bars(
            chased,
            StrategyConfig(),
            daily_context=daily_ctx,
            last_bar_only=True,
            is_forming=True,
            running_elapsed_s=95.0,
            bar1_ignition=True,
        )
        == []
    )


def test_bar1_ignition_default_off_in_backtest_and_works_when_opted_in():
    assert StrategyConfig().enable_bar1_ignition is False
    df_bar1, _ = _make_oswalpumps_coil_session()
    # Make full completed Bar #1 (45,000 vol = 9x RVOL) + follow-through bar
    df_bar1.loc[df_bar1.index[-1], "volume"] = 45000
    follow = pd.DataFrame(
        [
            {
                "timestamp": datetime(2026, 12, 23, 11, 50),
                "symbol": "OSWALPUMPS",
                "timeframe": "5m",
                "open": 206.0,
                "high": 214.0,
                "low": 205.8,
                "close": 213.5,
                "volume": 60000,
            }
        ]
    )
    df = pd.concat([df_bar1, follow], ignore_index=True)

    trades_default, _ = run_backtest(df, StrategyConfig())
    assert len(trades_default) == 0

    trades_bar1, _ = run_backtest(df, StrategyConfig(enable_bar1_ignition=True))
    assert len(trades_bar1) == 1
    assert trades_bar1.iloc[0]["signal_track"] == "bar1_ignition"
    assert trades_bar1.iloc[0]["entry_price"] == pytest.approx(206.0)


def test_production_defaults_keep_v00_dual_track_and_block_bar1_and_projected_track_ab_fakeouts(tmp_path: Path):
    """Verify V00 verified Dual-Track defaults: bar1_ignition OFF, dry<=0.65x strictly ON, and Track A/B never pace-projected."""
    from unittest.mock import MagicMock

    from volscan.cli import build_parser
    from volscan.live_yahoo import YahooLiveScanner
    from volscan.notifier import TelegramNotifier

    # 1) StrategyConfig defaults: bar1 OFF & Monster Reversal Override OFF (dry <= 0.65x strictly enforced)
    cfg = StrategyConfig()
    assert cfg.enable_bar1_ignition is False
    assert cfg.max_prior_vol_ratio == pytest.approx(0.65)
    assert cfg.dry_override_min_rvol is None
    assert cfg.dry_override_min_turnover is None

    # 2) YahooLiveScanner & CLI defaults: bar1_ignition OFF by default, opt-in via --bar1-ignition
    scanner = YahooLiveScanner(
        config=cfg,
        symbols=["RELIANCE"],
        notifier=MagicMock(spec=TelegramNotifier),
        state_path=tmp_path / "seen.json",
        alert_log_path=tmp_path / "alerts.jsonl",
    )
    assert scanner.bar1_ignition is False
    assert scanner.live_intrabar is True

    parser = build_parser()
    ly_default = parser.parse_args(["live-yahoo"])
    assert ly_default.bar1_ignition is False
    ly_optin = parser.parse_args(["live-yahoo", "--bar1-ignition"])
    assert ly_optin.bar1_ignition is True

    # 3) Workflow live_scanner.yml defaults bar1_ignition to false & only passes --bar1-ignition on opt-in
    wf_txt = Path(".github/workflows/live_scanner.yml").read_text(encoding="utf-8")
    b1_block = wf_txt.split("bar1_ignition:")[1][:300]
    assert "default: false" in b1_block
    assert 'BAR1_IGNITION="${{ github.event.inputs.bar1_ignition || \'false\' }}"' in wf_txt
    assert 'if [ "$BAR1_IGNITION" = "true" ]; then' in wf_txt

    # 4) Track A & Track B NEVER pace-project partial running volume (zero projected fakeouts)
    df_bar1, daily_ctx = _make_oswalpumps_coil_session()
    # Even at +45s (5x projection scale), a 3.2x RVOL bar must NOT be projected into a 16x Core/Early signal
    sigs_default = scan_bars(
        df_bar1,
        StrategyConfig(),
        daily_context=daily_ctx,
        last_bar_only=True,
        is_forming=True,
        running_elapsed_s=45.0,
        bar1_ignition=False,
    )
    assert sigs_default == []


def test_max_candle_range_cap_blocks_fineorg_climax_blowoff_and_preserves_healthy_winners():
    """Verify max_candle_range_pct=5.0% blocks >=6% climax spikes (FINEORG loophole) while keeping <=4.8% winners."""
    from volscan.cli import build_parser, config_from_args
    from volscan.config import build_early_escalation_config

    # 1) Default StrategyConfig, Track A config, and CLI defaults all enforce 5.0% candle range cap
    cfg = StrategyConfig()
    assert cfg.max_candle_range_pct == pytest.approx(0.05)
    assert build_early_escalation_config(cfg).max_candle_range_pct == pytest.approx(0.05)
    parser = build_parser()
    cli_cfg = config_from_args(parser.parse_args(["backtest", "--csv", "dummy.csv"]))
    assert cli_cfg == cfg

    # 2) Build coiled 5m session matching FINEORG (2026-12-24):
    #    - Case A: Giant climax bar (Range 6.30%, upper wick drops raw risk to 4.20% under Track A's 4.5% cap)
    #    - Case B: Healthy breakout bar (Range 4.59%, NRAIL/BHARATCOAL profile <= 5.0%)
    def _build_two_bar_session(bar2_high: float, bar2_close: float) -> tuple[pd.DataFrame, dict]:
        start = datetime(2026, 12, 24, 9, 15)
        rows = []
        for i in range(30):
            rows.append(
                {
                    "timestamp": start + timedelta(minutes=5 * i),
                    "symbol": "FINEORG",
                    "timeframe": "5m",
                    "open": 6780.0,
                    "high": 6790.0,
                    "low": 6770.0,
                    "close": 6780.0,
                    "volume": 400,
                }
            )
        # Bar #1 (11:45 IST): ignition out of tight coil (RVOL = 6.25x >= 5.0x)
        rows.append(
            {
                "timestamp": start + timedelta(minutes=5 * 30),
                "symbol": "FINEORG",
                "timeframe": "5m",
                "open": 6780.0,
                "high": 6815.0,
                "low": 6778.0,
                "close": 6810.0,
                "volume": 2500,
            }
        )
        # Bar #2 (11:50 IST): escalation candle
        rows.append(
            {
                "timestamp": start + timedelta(minutes=5 * 31),
                "symbol": "FINEORG",
                "timeframe": "5m",
                "open": 6810.0,
                "high": bar2_high,
                "low": 6788.5,
                "close": bar2_close,
                "volume": 26000,
            }
        )
        daily_ctx = {
            "history_days": 22,
            "prev_day_close": 6750.0,
            "recent_daily_vol": 28000.0,
            "baseline_daily_vol": 51000.0,
            "prior_vol_dry_ratio": 0.55,
            "prior_vol_dry_ratio_3d": 0.55,
            "avg_daily_turnover_cr": 18.0,
            "prev_day_range_pct": 0.049,
            "prior_10d_return_pct": 0.02,
            "daily_ema10_above_20": True,
            "pos_in_20d_range": 0.60,
        }
        return pd.DataFrame(rows), daily_ctx

    # Case A: FINEORG 6.30% range climax candle (high=7216.0, low=6788.5, close=7086.0 -> raw risk 4.20% < 4.5%)
    df_climax, daily_ctx = _build_two_bar_session(bar2_high=7216.0, bar2_close=7086.0)
    # Without max_candle_range_pct cap, the upper-wick loophole lets Track A fire on the 6.30% climax bar
    uncapped_sigs = scan_bars(
        df_climax,
        StrategyConfig(max_candle_range_pct=None),
        daily_context=daily_ctx,
        last_bar_only=True,
    )
    assert len(uncapped_sigs) == 1
    assert uncapped_sigs[0].track == "early_2bar_close"

    # With default max_candle_range_pct=0.05, the 6.30% climax bar is cleanly BLOCKED
    blocked_sigs = scan_bars(df_climax, StrategyConfig(), daily_context=daily_ctx, last_bar_only=True)
    assert blocked_sigs == []

    # Case B: Healthy 4.59% range breakout bar (high=7100.0, low=6788.5, close=7075.0) still PASSES cleanly
    df_healthy, daily_ctx = _build_two_bar_session(bar2_high=7100.0, bar2_close=7075.0)
    healthy_sigs = scan_bars(df_healthy, StrategyConfig(), daily_context=daily_ctx, last_bar_only=True)
    assert len(healthy_sigs) == 1
    assert healthy_sigs[0].track == "early_2bar_close"

    # Backtest parity: climax bar yields 0 trades while healthy 4.59% bar takes the trade
    follow = pd.DataFrame(
        [
            {
                "timestamp": datetime(2026, 12, 24, 11, 55),
                "symbol": "FINEORG",
                "timeframe": "5m",
                "open": 7080.0,
                "high": 7300.0,
                "low": 7070.0,
                "close": 7280.0,
                "volume": 9000,
            }
        ]
    )
    t_climax, _ = run_backtest(pd.concat([df_climax, follow], ignore_index=True), StrategyConfig())
    assert len(t_climax) == 0
    t_healthy, _ = run_backtest(pd.concat([df_healthy, follow], ignore_index=True), StrategyConfig())
    assert len(t_healthy) == 1
    assert t_healthy.iloc[0]["signal_track"] == "early_2bar_close"


def _build_fineorg_pullback_fixture(*, pb_volume: int = 5500, dry_ratio: float = 0.55):
    """Build a FINEORG-style blocked 6.30% giant Volscan session + Fib+EMA pullback + reclaim bar."""
    start = datetime(2026, 12, 24, 9, 15)
    rows = []
    for i in range(30):  # 09:15 .. 11:40
        rows.append(
            {
                "timestamp": start + timedelta(minutes=5 * i),
                "symbol": "FINEORG",
                "timeframe": "5m",
                "open": 6750.0,
                "high": 6780.0,
                "low": 6740.0,
                "close": 6765.0,
                "volume": 350,
            }
        )
    # 11:45 Bar #1 ignition
    rows.append(
        {
            "timestamp": start + timedelta(minutes=5 * 30),
            "symbol": "FINEORG",
            "timeframe": "5m",
            "open": 6780.0,
            "high": 6815.0,
            "low": 6778.0,
            "close": 6810.0,
            "volume": 2500,
        }
    )
    # 11:50 Bar #2 blocked 6.30% climax giant (imp_base_low=6778.0, imp_vol=26000)
    rows.append(
        {
            "timestamp": start + timedelta(minutes=5 * 31),
            "symbol": "FINEORG",
            "timeframe": "5m",
            "open": 6810.0,
            "high": 7216.0,
            "low": 6788.5,
            "close": 7086.0,
            "volume": 26000,
        }
    )
    giant_df = pd.DataFrame(rows)

    # 11:55 Follow-through swing peak (7339.0) -> imp_leg = 7339 - 6778 = 561
    # 12:00..12:15 Quiet pullback into Fib 30-65% (44.5% retrace = 7089, low 7069.5 = 48.0% retrace) + EMA9/VWAP
    pb_rows = [
        {
            "timestamp": start + timedelta(minutes=5 * 32),  # 11:55 peak
            "symbol": "FINEORG",
            "timeframe": "5m",
            "open": 7088.0,
            "high": 7339.0,
            "low": 7085.0,
            "close": 7260.0,
            "volume": 12000,
        },
        {
            "timestamp": start + timedelta(minutes=5 * 33),  # 12:00 shallow drift
            "symbol": "FINEORG",
            "timeframe": "5m",
            "open": 7255.0,
            "high": 7265.0,
            "low": 7180.0,
            "close": 7190.0,
            "volume": pb_volume,
        },
        {
            "timestamp": start + timedelta(minutes=5 * 34),  # 12:05 deeper drift
            "symbol": "FINEORG",
            "timeframe": "5m",
            "open": 7188.0,
            "high": 7195.0,
            "low": 7115.0,
            "close": 7125.0,
            "volume": pb_volume,
        },
        {
            "timestamp": start + timedelta(minutes=5 * 35),  # 12:10 dip into Fib 48% + EMA9/VWAP (dip_bar_high=7109.5)
            "symbol": "FINEORG",
            "timeframe": "5m",
            "open": 7105.0,
            "high": 7109.5,
            "low": 7069.5,
            "close": 7095.0,
            "volume": pb_volume,
        },
    ]
    reclaim_row = {
        "timestamp": start + timedelta(minutes=5 * 36),  # 12:15 reclaim breaks above 7109.5!
        "symbol": "FINEORG",
        "timeframe": "5m",
        "open": 7096.0,
        "high": 7145.0,
        "low": 7085.0,
        "close": 7138.0,
        "volume": 8500,
    }
    after_row = {
        "timestamp": start + timedelta(minutes=5 * 37),  # 12:20 continuation bar after reclaim
        "symbol": "FINEORG",
        "timeframe": "5m",
        "open": 7140.0,
        "high": 7220.0,
        "low": 7135.0,
        "close": 7210.0,
        "volume": 9000,
    }

    daily_ctx = {
        "history_days": 22,
        "prev_day_close": 6750.0,
        "recent_daily_vol": 28000.0,
        "baseline_daily_vol": 51000.0,
        "prior_vol_dry_ratio": dry_ratio,
        "prior_vol_dry_ratio_3d": dry_ratio,
        "avg_daily_turnover_cr": 18.0,
        "prev_day_range_pct": 0.049,
        "prior_10d_return_pct": 0.02,
        "daily_ema10_above_20": True,
        "pos_in_20d_range": 0.60,
    }
    reclaim_df = pd.concat([giant_df, pd.DataFrame(pb_rows + [reclaim_row])], ignore_index=True)
    after_df = pd.concat([reclaim_df, pd.DataFrame([after_row])], ignore_index=True)
    return giant_df, reclaim_df, after_df, daily_ctx


def test_vp12_pullback_watch_and_reclaim_on_blocked_giant_fineorg():
    from volscan.scanner import format_pullback_alert, scan_bars, scan_pullback_alerts

    giant_df, reclaim_df, after_df, daily_ctx = _build_fineorg_pullback_fixture(pb_volume=5500, dry_ratio=0.55)
    cfg = StrategyConfig()

    # At 11:50 giant bar: V00 Direct is blocked by 5.0% cap, while VP12 emits Stage-1 Pullback Watch
    assert scan_bars(giant_df, cfg, daily_context=daily_ctx, last_bar_only=True) == []
    watch_alerts = scan_pullback_alerts(giant_df, cfg, daily_context=daily_ctx, last_bar_only=True)
    assert len(watch_alerts) == 1
    w = watch_alerts[0]
    assert w.kind == "pullback_watch"
    assert w.origin == "blocked_giant"
    assert w.signal_range_pct > 0.05
    assert w.fib_382 > w.fib_500 > w.fib_618 > w.impulse_base_low
    w_msg = format_pullback_alert(w)
    assert "2ND-CHANCE PULLBACK WATCH [INFO]" in w_msg
    assert "Blocked Giant" in w_msg
    assert "does NOT consume V00 daily trade cap" in w_msg

    # At 12:15 reclaim bar: VP12 emits Stage-2 Pullback Reclaim right at dip_bar_high ₹7,109.50!
    reclaim_alerts = scan_pullback_alerts(reclaim_df, cfg, daily_context=daily_ctx, last_bar_only=True)
    assert len(reclaim_alerts) == 1
    r = reclaim_alerts[0]
    assert r.kind == "pullback_reclaim"
    assert r.origin == "blocked_giant"
    assert r.entry_price == pytest.approx(7109.50, abs=0.10)
    assert r.stop_price is not None and 7055.0 <= r.stop_price <= 7065.0
    assert r.risk_pct is not None and 0.005 <= r.risk_pct <= 0.010
    assert r.tp1_price == pytest.approx(r.entry_price + 2.0 * (r.entry_price - r.stop_price), abs=0.10)
    assert r.pb_vol_ratio is not None and r.pb_vol_ratio <= 0.50
    assert r.retrace_pct is not None and 0.30 <= r.retrace_pct <= 0.65
    r_msg = format_pullback_alert(r)
    assert "2ND-CHANCE PULLBACK RECLAIM [INFO]" in r_msg
    assert "VP12" in r_msg
    assert "7109.50" in r_msg

    # On 12:20 bar AFTER reclaim: last_bar_only=True must NOT re-fire the already-triggered reclaim
    assert scan_pullback_alerts(after_df, cfg, daily_context=daily_ctx, last_bar_only=True) == []


def test_vp12_pullback_rejects_heavy_volume_pullback_and_non_volscan_stocks():
    from volscan.scanner import scan_pullback_alerts

    cfg = StrategyConfig()

    # Case 1: Heavy distribution pullback volume (>50% of 26,000 impulse vol, e.g. 20,000 = 0.77x) -> REJECTED
    _, heavy_reclaim_df, _, daily_ctx = _build_fineorg_pullback_fixture(pb_volume=20000, dry_ratio=0.55)
    assert scan_pullback_alerts(heavy_reclaim_df, cfg, daily_context=daily_ctx, last_bar_only=True) == []

    # Case 2: Non-Volscan stock (prior_vol_dry_ratio = 1.40 fails dry <= 0.65x) -> REJECTED completely
    non_vs_giant, non_vs_reclaim, _, non_vs_ctx = _build_fineorg_pullback_fixture(pb_volume=5500, dry_ratio=1.40)
    assert scan_pullback_alerts(non_vs_giant, cfg, daily_context=non_vs_ctx, last_bar_only=True) == []
    assert scan_pullback_alerts(non_vs_reclaim, cfg, daily_context=non_vs_ctx, last_bar_only=True) == []


def test_pullback_alerts_dedupe_isolation_and_live_scanner_wiring(tmp_path: Path):
    from volscan.cli import build_parser
    from volscan.live_yahoo import YahooLiveScanner
    from volscan.scanner import AlertDeduplicator, scan_pullback_alerts

    # CLI flag defaults ON automatically in existing scanner, and --no-pullback-reclaim-alerts disables it cleanly
    parser = build_parser()
    args_default = parser.parse_args(["live-yahoo", "--once"])
    assert args_default.pullback_reclaim_alerts is True
    assert args_default.no_pullback_reclaim_alerts is False
    args_off = parser.parse_args(["live-yahoo", "--once", "--no-pullback-reclaim-alerts"])
    assert args_off.no_pullback_reclaim_alerts is True

    # Workflow defaults pullback_reclaim_alerts ON for scheduled & manual runs
    wf_text = Path(".github/workflows/live_scanner.yml").read_text(encoding="utf-8")
    assert "pullback_reclaim_alerts == '' && 'true'" in wf_text

    # Deduplicator persistence & V00 daily-cap isolation
    giant_df, reclaim_df, _, daily_ctx = _build_fineorg_pullback_fixture(pb_volume=5500, dry_ratio=0.55)
    cfg = StrategyConfig()
    watch = scan_pullback_alerts(giant_df, cfg, daily_context=daily_ctx, last_bar_only=True)[0]
    reclaim = scan_pullback_alerts(reclaim_df, cfg, daily_context=daily_ctx, last_bar_only=True)[0]

    state_file = tmp_path / "seen.json"
    d1 = AlertDeduplicator(state_path=state_file)
    assert d1.first_pullback_alert(watch) is True
    assert d1.first_pullback_alert(watch) is False  # deduped same day
    assert d1.first_pullback_alert(reclaim) is True  # distinct kind allowed same day
    assert d1.first_pullback_alert(reclaim) is False
    assert d1.daily_count("2026-12-24") == 0  # NEVER consumes V00 daily cap!

    # Reload persisted state across shift restarts
    d2 = AlertDeduplicator(state_path=state_file)
    assert d2.first_pullback_alert(watch) is False
    assert d2.first_pullback_alert(reclaim) is False

    # End-to-end YahooLiveScanner opt-in dispatch with mock notifier
    sent_messages: list[str] = []

    class _FakeNotifier:
        def send_async(self, text: str) -> None:
            sent_messages.append(text)

        def close(self) -> None:
            pass

    clock_ts = [datetime(2026, 12, 24, 11, 55, 2)]
    feed_df = [giant_df]

    scanner = YahooLiveScanner(
        config=cfg,
        symbols=["FINEORG"],
        notifier=_FakeNotifier(),
        dry_run=False,
        feed="yfinance",
        pullback_reclaim_alerts=True,
        live_intrabar=False,
        state_path=tmp_path / "live_state.json",
        alert_log_path=tmp_path / "live_alerts.jsonl",
        batch_fetcher=lambda syms, **kw: {"FINEORG": feed_df[0]},
        clock=lambda: clock_ts[0],
    )
    scanner.eligible_symbols = ["FINEORG"]
    scanner.daily_contexts = {"FINEORG": daily_ctx}

    # Step 1: Giant bar closes -> 0 V00 signals, 1 informational pullback_watch ping
    fired_v00, _ = scanner.scan_once(expected_bar_ts=datetime(2026, 12, 24, 11, 50))
    assert fired_v00 == []
    assert scanner.session_alerts_fired == 0
    assert scanner.dedupe.daily_count("2026-12-24") == 0
    assert scanner.session_pullback_alerts_fired == 1
    assert "FINEORG" in scanner.pullback_watch_symbols
    assert "FINEORG" in scanner.hot_symbols
    assert len(sent_messages) == 1 and "PULLBACK WATCH [INFO]" in sent_messages[0]

    # Step 2: Reclaim bar closes -> 0 V00 signals, 1 informational pullback_reclaim ping
    feed_df[0] = reclaim_df
    clock_ts[0] = datetime(2026, 12, 24, 12, 20, 2)
    fired_v00_2, _ = scanner.scan_once(expected_bar_ts=datetime(2026, 12, 24, 12, 15))
    assert fired_v00_2 == []
    assert scanner.session_alerts_fired == 0
    assert scanner.dedupe.daily_count("2026-12-24") == 0
    assert scanner.session_pullback_alerts_fired == 2
    assert len(sent_messages) == 2 and "PULLBACK RECLAIM [INFO]" in sent_messages[1]

    # Verify JSONL audit log wrote both pullback_alert entries
    log_lines = (tmp_path / "live_alerts.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 2
    assert '"type": "pullback_alert"' in log_lines[0] and '"kind": "pullback_watch"' in log_lines[0]
    assert '"type": "pullback_alert"' in log_lines[1] and '"kind": "pullback_reclaim"' in log_lines[1]


def test_vp12_shared_features_parity_and_shift2_session_seeding(tmp_path: Path):
    from volscan.live_yahoo import YahooLiveScanner
    from volscan.scanner import compute_live_features, has_volscan_breakout_today, scan_bars, scan_pullback_alerts

    giant_df, reclaim_df, _, daily_ctx = _build_fineorg_pullback_fixture(pb_volume=5500, dry_ratio=0.55)
    quiet_df = giant_df.copy()
    quiet_df["symbol"] = "QUIETCO"
    quiet_df["volume"] = 100  # well below ₹50L turnover floor

    cfg = StrategyConfig()
    feats = compute_live_features(reclaim_df, cfg, daily_context=daily_ctx)
    assert scan_bars(reclaim_df, cfg, daily_context=daily_ctx, precomputed_features=feats, last_bar_only=True) == []
    pb_direct = scan_pullback_alerts(reclaim_df, cfg, daily_context=daily_ctx, last_bar_only=True)
    pb_shared = scan_pullback_alerts(reclaim_df, cfg, daily_context=daily_ctx, precomputed_features=feats, last_bar_only=True)
    assert pb_direct == pb_shared and len(pb_shared) == 1

    assert has_volscan_breakout_today(giant_df, cfg, daily_context=daily_ctx) is True
    assert has_volscan_breakout_today(quiet_df, cfg, daily_context=daily_ctx) is False

    # Build a synthetic 25d daily history matching Track A daily criteria (dry=0.55, avg_daily_turnover ~₹13.5Cr <= ₹25Cr)
    d_dates = pd.bdate_range(end="2026-12-23", periods=25)
    daily_rows = []
    for idx, dt in enumerate(d_dates):
        vol = 11000 if idx >= 20 else 20000
        daily_rows.append(
            {
                "timestamp": dt.to_pydatetime(),
                "symbol": "FINEORG",
                "timeframe": "1d",
                "open": 6700.0,
                "high": 6900.0,
                "low": 6570.0,
                "close": 6750.0,
                "volume": vol,
            }
        )
    fine_daily = pd.DataFrame(daily_rows)
    quiet_daily = fine_daily.copy()
    quiet_daily["symbol"] = "QUIETCO"

    def _fake_batch(syms, interval="5m", period="1d"):
        if interval == "1d":
            return {"FINEORG": fine_daily, "QUIETCO": quiet_daily}
        return {"FINEORG": giant_df, "QUIETCO": quiet_df}

    # Shift-2 boots at 13:05 IST after FINEORG printed its 11:50 blocked giant in Shift 1
    shift2 = YahooLiveScanner(
        config=cfg,
        symbols=["FINEORG", "QUIETCO"],
        dry_run=True,
        feed="yfinance",
        pullback_reclaim_alerts=True,
        state_path=tmp_path / "shift2_state.json",
        alert_log_path=None,
        batch_fetcher=_fake_batch,
        clock=lambda: datetime(2026, 12, 24, 13, 5, 0),
    )
    shift2.load_universe()
    shift2.prepare_session(date(2026, 12, 24))

    assert "FINEORG" in shift2.pullback_watch_symbols
    assert "FINEORG" in shift2.hot_symbols
    assert "QUIETCO" not in shift2.pullback_watch_symbols





