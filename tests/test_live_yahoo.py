from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from volscan.config import StrategyConfig
from volscan.live_yahoo import (
    YahooLiveScanner,
    compute_daily_context_from_daily_bars,
    filter_completed_bars,
    is_daily_eligible,
    next_5m_boundary,
    parse_yahoo_chart_payload,
)
from volscan.notifier import TelegramNotifier
from volscan.scanner import AlertDeduplicator, format_alert, format_confirm_high_trigger, scan_bars


def _build_synthetic_22d_dataset(symbol: str = "DEMO") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build 22 sessions of 5m bars + matching 1d bars ending with a textbook Core breakout on day 22."""

    start_day = date(2026, 11, 2)
    trading_days: list[date] = []
    cur = start_day
    while len(trading_days) < 22:
        if cur.weekday() < 5:
            trading_days.append(cur)
        cur += timedelta(days=1)

    rows_5m = []
    rows_1d = []
    base_px = 100.0

    for d_idx, day in enumerate(trading_days):
        # Days 0..15: healthy baseline volume (10k/bar -> 750k/day)
        # Days 16..20 (last 5 prior days): dry-up volume (3k/bar -> 225k/day -> dry ratio ~0.35 <= 0.65!)
        # Gentle upward drift so prior_10d_return_pct > 0%
        px = base_px + d_idx * 0.4
        is_dry_prior = 16 <= d_idx <= 20
        is_today = d_idx == 21
        bar_vol = 3000 if (is_dry_prior or is_today) else 10000

        day_open = px
        day_high = px * 1.035  # 3.5% daily range >= 2.0% prev_day_range_pct!
        day_low = px * 0.995
        day_close = px + 0.3

        # Generate 24 bars (09:15 to 11:10 IST)
        t0 = datetime.combine(day, datetime.min.time()) + timedelta(hours=9, minutes=15)
        total_v = 0
        for b in range(24):
            ts = t0 + timedelta(minutes=5 * b)
            o = px
            h = px + 0.35
            l = px - 0.15
            c = px + 0.05
            v = bar_vol

            if b == 1 and not is_today:
                # Give every prior day >= 3% intraday range
                h = day_high
                l = day_low
            if b == 23 and not is_today:
                c = day_close

            # On day 22 (today) at bar 23 (11:10 IST): massive-volume textbook Core breakout!
            if is_today and b == 23:
                o = px
                l = px - 0.10
                c = px + 2.55  # +2.3% body, B/R ~95% >= 50%, ATR ~5.4x >= 5.0x, risk ~2.4% <= 3.2%
                h = px + 2.60
                v = 135000  # 45x RVOL, ₹1.49Cr turnover, ~187% of 5d daily vol!

            rows_5m.append(
                {
                    "timestamp": ts,
                    "symbol": symbol,
                    "timeframe": "5m",
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "volume": v,
                }
            )
            total_v += v

        rows_1d.append(
            {
                "timestamp": datetime.combine(day, datetime.min.time()) + timedelta(hours=9, minutes=15),
                "symbol": symbol,
                "timeframe": "1d",
                "open": day_open,
                "high": day_high,
                "low": day_low,
                "close": day_close,
                "volume": total_v,
            }
        )

    return pd.DataFrame(rows_5m), pd.DataFrame(rows_1d)


def test_parse_yahoo_chart_payload_converts_utc_to_naive_ist():
    # 2026-12-21 06:50:00 UTC == 2026-12-21 12:20:00 IST
    ts_utc = int(datetime(2026, 12, 21, 6, 50, 0).timestamp())
    payload = {
        "chart": {
            "result": [
                {
                    "meta": {"regularMarketPrice": 84.15},
                    "timestamp": [ts_utc, ts_utc + 300],
                    "indicators": {
                        "quote": [
                            {
                                "open": [79.19, 83.89],
                                "high": [83.94, 84.50],
                                "low": [79.19, 83.50],
                                "close": [83.89, 84.15],
                                "volume": [284511, 52000],
                            }
                        ]
                    },
                }
            ]
        }
    }
    df, live_px = parse_yahoo_chart_payload(payload, "WCIL", "5m")
    assert live_px == 84.15
    assert len(df) == 2
    assert df["symbol"].iloc[0] == "WCIL"
    # Verify naive IST conversion matches exact 5m spacing
    assert (df["timestamp"].iloc[1] - df["timestamp"].iloc[0]) == pd.Timedelta(minutes=5)
    assert df["timestamp"].iloc[0].tzinfo is None


def test_filter_completed_bars_drops_forming_candle():
    df = pd.DataFrame(
        [
            {"timestamp": datetime(2026, 12, 21, 14, 20), "symbol": "T", "timeframe": "5m", "open": 10, "high": 11, "low": 9, "close": 10.5, "volume": 100},
            {"timestamp": datetime(2026, 12, 21, 14, 25), "symbol": "T", "timeframe": "5m", "open": 10.5, "high": 11.2, "low": 10.4, "close": 11.0, "volume": 200},
            {"timestamp": datetime(2026, 12, 21, 14, 30), "symbol": "T", "timeframe": "5m", "open": 11.0, "high": 11.1, "low": 10.9, "close": 11.0, "volume": 50},
        ]
    )
    # At 14:30:01 IST: 14:25 bar closed 1s ago (KEEP), 14:30 bar is forming (DROP)
    out = filter_completed_bars(df, datetime(2026, 12, 21, 14, 30, 1), interval_minutes=5)
    assert len(out) == 2
    assert out["timestamp"].iloc[-1] == pd.Timestamp("2026-12-21 14:25:00")


def test_next_5m_boundary():
    assert next_5m_boundary(datetime(2026, 12, 21, 14, 25, 1)) == datetime(2026, 12, 21, 14, 30, 0)
    assert next_5m_boundary(datetime(2026, 12, 21, 14, 29, 59)) == datetime(2026, 12, 21, 14, 30, 0)
    assert next_5m_boundary(datetime(2026, 12, 21, 14, 30, 0)) == datetime(2026, 12, 21, 14, 35, 0)


def test_lossless_daily_prefilter_logic():
    cfg = StrategyConfig()

    # 1. Core-eligible stock (dry5=0.45, pdr=3%, 10dRet=+2%) -> MUST PASS
    ctx_core = {
        "last_close": 120.0,
        "prev_day_range_pct": 0.03,
        "prior_vol_dry_ratio": 0.45,
        "prior_vol_dry_ratio_3d": 0.55,
        "avg_daily_turnover_cr": 25.0,  # >15Cr Early cap, but Core has no ADT cap!
        "prior_10d_return_pct": 0.02,
    }
    assert is_daily_eligible(ctx_core, cfg) is True

    # 2. Early-only eligible stock (dry5=0.72 > 0.65, dry3=0.50 <= 0.65, 10dRet=-5%, adt=5Cr) -> MUST PASS
    ctx_early_only = {
        "last_close": 55.0,
        "prev_day_range_pct": 0.025,
        "prior_vol_dry_ratio": 0.72,
        "prior_vol_dry_ratio_3d": 0.50,
        "avg_daily_turnover_cr": 5.0,
        "prior_10d_return_pct": -0.05,
    }
    assert is_daily_eligible(ctx_early_only, cfg) is True

    # 3. High-volume non-dry stock (dry5=1.1, dry3=0.95) -> REJECTED
    ctx_wet = {
        "last_close": 120.0,
        "prev_day_range_pct": 0.04,
        "prior_vol_dry_ratio": 1.10,
        "prior_vol_dry_ratio_3d": 0.95,
        "avg_daily_turnover_cr": 8.0,
        "prior_10d_return_pct": 0.05,
    }
    assert is_daily_eligible(ctx_wet, cfg) is False

    # 4. Dead range stock (prev_day_range_pct=1.2% < 2.0%) -> REJECTED
    ctx_dead = {
        "last_close": 120.0,
        "prev_day_range_pct": 0.012,
        "prior_vol_dry_ratio": 0.35,
        "prior_vol_dry_ratio_3d": 0.30,
        "avg_daily_turnover_cr": 3.0,
        "prior_10d_return_pct": 0.05,
    }
    assert is_daily_eligible(ctx_dead, cfg) is False


def test_live_5d_buffer_with_daily_context_matches_full_22d_backtest_parity():
    df_5m, df_1d = _build_synthetic_22d_dataset("PARITY")
    cfg = StrategyConfig()

    # Full 22-day historical scan (backtest mode)
    full_sigs = scan_bars(df_5m, cfg, last_bar_only=True)
    assert len(full_sigs) == 1
    s_full = full_sigs[0]

    # Live mode: ONLY last 2 days of 5m bars + Stage-1 daily context from 1d bars
    today = df_5m["timestamp"].iloc[-1].date()
    daily_ctx = compute_daily_context_from_daily_bars(df_1d, today, cfg)
    assert daily_ctx is not None
    assert is_daily_eligible(daily_ctx, cfg) is True

    last_2d_5m = df_5m[df_5m["timestamp"].dt.date >= (today - timedelta(days=3))].reset_index(drop=True)
    live_sigs = scan_bars(last_2d_5m, cfg, daily_context=daily_ctx, last_bar_only=True)
    assert len(live_sigs) == 1
    s_live = live_sigs[0]

    assert s_live.symbol == s_full.symbol
    assert s_live.timestamp == s_full.timestamp
    assert s_live.track == s_full.track
    assert abs(s_live.entry_price - s_full.entry_price) < 1e-9
    assert abs(s_live.stop_price - s_full.stop_price) < 1e-9
    assert abs(s_live.tp1_price - s_full.tp1_price) < 1e-9
    assert abs(s_live.risk_pct - s_full.risk_pct) < 1e-9
    assert abs(s_live.dry_ratio - s_full.dry_ratio) < 1e-6


def test_core_confirm_high_entry_risk_cap_enforced_in_scanner():
    df_5m, _ = _build_synthetic_22d_dataset("RISKY")
    cfg = StrategyConfig()
    # Inflate the signal candle's HIGH so close-risk is <= 3.2% but confirm_high risk > 3.2%
    last_idx = df_5m.index[-1]
    base_low = float(df_5m.loc[last_idx, "low"])
    df_5m.loc[last_idx, "close"] = base_low * 1.030  # ~2.9% risk at close
    df_5m.loc[last_idx, "high"] = base_low * 1.045   # ~4.3% risk at confirm_high (> 3.2% cap!)
    # Still body/range >= 0.50
    df_5m.loc[last_idx, "open"] = base_low + 0.05

    sigs = scan_bars(df_5m, cfg, last_bar_only=True)
    assert sigs == []


def test_live_scanner_streaming_dispatch_retry_dedupe_and_daily_cap(tmp_path: Path):
    df_5m, df_1d = _build_synthetic_22d_dataset("FAST")
    df_5m_b, df_1d_b = _build_synthetic_22d_dataset("SLOW")

    target_bar_ts = df_5m["timestamp"].iloc[-1].to_pydatetime()
    boundary_ist = target_bar_ts + timedelta(minutes=5)
    state_file = tmp_path / "seen.json"

    poll_counts = {"FAST": 0, "SLOW": 0}

    def fake_fetcher(sym: str, *, interval: str = "5m", range_str: str = "1d", timeout: float = 5.0):
        if interval == "1d":
            return (df_1d if sym == "FAST" else df_1d_b), 110.0
        if range_str == "5d":
            # Warmup excludes the final breakout bar (not closed yet)
            src = df_5m if sym == "FAST" else df_5m_b
            return src.iloc[:-1].copy(), 110.0
        # Live 1d/5m poll: FAST arrives immediately on pass #1; SLOW lags until pass #2!
        poll_counts[sym] += 1
        src = df_5m if sym == "FAST" else df_5m_b
        if sym == "SLOW" and poll_counts[sym] == 1:
            return src.iloc[:-1].copy(), 110.0
        return src.copy(), 112.0

    mock_notifier = MagicMock(spec=TelegramNotifier)
    cfg = StrategyConfig(max_trades_per_day=3)

    scanner = YahooLiveScanner(
        config=cfg,
        symbols=["FAST", "SLOW"],
        notifier=mock_notifier,
        dry_run=False,
        workers=4,
        prefilter=True,
        confirm_watch=False,
        strict_daily_cap=True,
        state_path=state_file,
        fetcher=fake_fetcher,
        clock=lambda: boundary_ist + timedelta(seconds=1),
    )

    scanner.prepare_session(session_day=target_bar_ts.date())
    assert set(scanner.eligible_symbols) == {"FAST", "SLOW"}

    # Pass 1 (+1s): FAST fires immediately; SLOW is pending
    fired_1, pending_1 = scanner.scan_once(expected_bar_ts=target_bar_ts, boundary_ist=boundary_ist)
    assert [s.symbol for s in fired_1] == ["FAST"]
    assert pending_1 == ["SLOW"]
    assert mock_notifier.send_async.call_count == 1

    # Verify rich alert payload content
    sent_text = mock_notifier.send_async.call_args_list[0].args[0]
    assert "FAST" in sent_text
    assert f"Alert Sent: {(boundary_ist + timedelta(seconds=1)).strftime('%Y-%m-%d %H:%M:%S IST')}" in sent_text
    assert "Stop Loss:" in sent_text
    assert "TP1 (1:2):" in sent_text
    assert "TradingView" in sent_text or "tradingview.com/chart/?symbol=NSE:FAST" in sent_text

    # Pass 2: retry ONLY pending=[SLOW] -> SLOW fires!
    fired_2, pending_2 = scanner.scan_once(pending_1, expected_bar_ts=target_bar_ts, boundary_ist=boundary_ist)
    assert [s.symbol for s in fired_2] == ["SLOW"]
    assert pending_2 == []
    assert mock_notifier.send_async.call_count == 2

    # Persistent deduplication: restarting scanner with same state file does NOT re-send!
    scanner2 = YahooLiveScanner(
        config=cfg,
        symbols=["FAST", "SLOW"],
        notifier=mock_notifier,
        dry_run=False,
        workers=2,
        confirm_watch=False,
        state_path=state_file,
        fetcher=fake_fetcher,
        clock=lambda: boundary_ist + timedelta(seconds=2),
    )
    scanner2.prepare_session(session_day=target_bar_ts.date())
    fired_3, _ = scanner2.scan_once(expected_bar_ts=target_bar_ts, boundary_ist=boundary_ist)
    assert fired_3 == []
    assert mock_notifier.send_async.call_count == 2


def test_telegram_notifier_retries_transient_timeout():
    notifier = TelegramNotifier(token="123:ABC", chat_id="999", timeout=2.0, max_retries=3)

    ok_resp = MagicMock()
    ok_resp.read.return_value = json.dumps({"ok": True}).encode("utf-8")
    ok_resp.__enter__.return_value = ok_resp
    ok_resp.__exit__.return_value = False

    with patch("urllib.request.urlopen", side_effect=[TimeoutError("slow"), ok_resp]) as mock_open:
        notifier.send("hello test")
        assert mock_open.call_count == 2
    notifier.close()


def test_format_confirm_high_trigger():
    df_5m, _ = _build_synthetic_22d_dataset("TRIG")
    sig = scan_bars(df_5m, StrategyConfig(), last_bar_only=True)[0]
    msg = format_confirm_high_trigger(
        sig,
        live_price=(sig.entry_price or sig.close) + 0.5,
        sent_at=datetime(2026, 12, 22, 11, 21, 14),
    )
    assert "CORE CONFIRM-HIGH TRIGGERED: TRIG" in msg
    assert "Alert Sent: 2026-12-22 11:21:14 IST" in msg
    assert "TP1 (1:2):" in msg


def test_live_scanner_enforces_strict_daily_cap(tmp_path: Path):
    df_a, df_1d_a = _build_synthetic_22d_dataset("CAP1")
    df_b, df_1d_b = _build_synthetic_22d_dataset("CAP2")
    target_bar_ts = df_a["timestamp"].iloc[-1].to_pydatetime()
    boundary_ist = target_bar_ts + timedelta(minutes=5)

    def fake_fetcher(sym: str, *, interval: str = "5m", range_str: str = "1d", timeout: float = 5.0):
        if interval == "1d":
            return (df_1d_a if sym == "CAP1" else df_1d_b), 110.0
        src = df_a if sym == "CAP1" else df_b
        return (src.iloc[:-1].copy() if range_str == "5d" else src.copy()), 112.0

    mock_notifier = MagicMock(spec=TelegramNotifier)
    scanner = YahooLiveScanner(
        config=StrategyConfig(max_trades_per_day=1),
        symbols=["CAP1", "CAP2"],
        notifier=mock_notifier,
        dry_run=False,
        workers=2,
        confirm_watch=False,
        strict_daily_cap=True,
        state_path=tmp_path / "cap.json",
        fetcher=fake_fetcher,
        clock=lambda: boundary_ist + timedelta(seconds=1),
    )
    scanner.prepare_session(session_day=target_bar_ts.date())
    fired, _ = scanner.scan_once(expected_bar_ts=target_bar_ts, boundary_ist=boundary_ist)
    assert len(fired) == 1
    assert mock_notifier.send_async.call_count == 1


def test_live_track_a_early_2bar_close_parity():
    df_5m, df_1d = _build_synthetic_22d_dataset("EARLYA")
    # Convert bar 22 into Bar #1 ignition (rvol=6x) and bar 23 into Bar #2 escalation (rvol=25x, vol_accel=4.1x)
    # Also set negative 10d return so Core rejects it and ONLY Track A fires!
    df_1d_neg = df_1d.copy()
    df_1d_neg.loc[df_1d_neg.index[:-1], "close"] = [130.0 - i * 0.5 for i in range(len(df_1d_neg) - 1)]
    px = float(df_5m["open"].iloc[-1])

    idx_prev = df_5m.index[-2]
    df_5m.loc[idx_prev, "open"] = px
    df_5m.loc[idx_prev, "high"] = px + 0.80
    df_5m.loc[idx_prev, "low"] = px - 0.10
    df_5m.loc[idx_prev, "close"] = px + 0.70
    df_5m.loc[idx_prev, "volume"] = 20000  # ~6.6x RVOL >= 5.0x

    idx_last = df_5m.index[-1]
    df_5m.loc[idx_last, "open"] = px + 0.70
    df_5m.loc[idx_last, "low"] = px + 0.60
    df_5m.loc[idx_last, "close"] = px + 3.60  # +2.7% body, B/R ~95%, ATR > 3.5x, risk ~2.7% <= 4.5%
    df_5m.loc[idx_last, "high"] = px + 3.65
    df_5m.loc[idx_last, "volume"] = 100000  # ~25x RVOL >= 10x, vol_accel = 5x >= 1.5x, turnover > 1.1Cr

    today = df_5m["timestamp"].iloc[-1].date()
    cfg = StrategyConfig()
    ctx = compute_daily_context_from_daily_bars(df_1d_neg, today, cfg)
    assert ctx is not None and ctx["prior_10d_return_pct"] < 0
    assert is_daily_eligible(ctx, cfg) is True

    last_2d = df_5m[df_5m["timestamp"].dt.date >= (today - timedelta(days=3))].reset_index(drop=True)
    sigs = scan_bars(last_2d, cfg, daily_context=ctx, last_bar_only=True)
    assert len(sigs) == 1
    sig = sigs[0]
    assert sig.track == "early_2bar_close"
    assert sig.entry_price == sig.close
    alert_text = format_alert(sig, daily_rank=1, max_trades_per_day=3, latency_s=1.2)
    assert "EARLY 2-BAR CLOSE (ENTER NOW)" in alert_text
    assert "Entry (Close):" in alert_text
    assert "Alert delay after candle close: 1.2s" in alert_text


def test_yfinance_feed_microbatch_streaming_and_jsonl_alert_log(tmp_path: Path):
    df_a, df_1d_a = _build_synthetic_22d_dataset("YFA")
    df_b, df_1d_b = _build_synthetic_22d_dataset("YFB")
    target_bar_ts = df_a["timestamp"].iloc[-1].to_pydatetime()
    boundary_ist = target_bar_ts + timedelta(minutes=5)

    def fake_batch_fetcher(symbols: list[str], *, interval: str = "5m", period: str = "1d"):
        out = {}
        for s in symbols:
            if interval == "1d":
                out[s] = df_1d_a if s == "YFA" else df_1d_b
            elif period == "5d":
                src = df_a if s == "YFA" else df_b
                out[s] = src.iloc[:-1].copy()
            else:
                out[s] = (df_a if s == "YFA" else df_b).copy()
        return out

    mock_notifier = MagicMock(spec=TelegramNotifier)
    alert_log = tmp_path / "alerts.jsonl"
    scanner = YahooLiveScanner(
        config=StrategyConfig(max_trades_per_day=3),
        symbols=["YFA", "YFB"],
        notifier=mock_notifier,
        dry_run=False,
        feed="yfinance",
        batch_size=1,  # forces streaming across 2 micro-batches
        confirm_watch=False,
        state_path=tmp_path / "seen_yf.json",
        alert_log_path=alert_log,
        batch_fetcher=fake_batch_fetcher,
        clock=lambda: boundary_ist + timedelta(seconds=1),
    )
    scanner.prepare_session(session_day=target_bar_ts.date())
    assert scanner.eligible_symbols == ["YFA", "YFB"]

    fired, pending = scanner.scan_once(expected_bar_ts=target_bar_ts, boundary_ist=boundary_ist)
    assert [s.symbol for s in fired] == ["YFA", "YFB"]
    assert pending == []
    assert mock_notifier.send_async.call_count == 2

    lines = [json.loads(line) for line in alert_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert {r["symbol"] for r in lines} == {"YFA", "YFB"}
    assert all(r["daily_rank"] in (1, 2) for r in lines)


def test_run_forever_respects_stop_after_ist_cleanly(tmp_path: Path):
    # Weekday at 12:36 IST with stop_after_ist='12:35' -> exits immediately without hanging
    mock_notifier = MagicMock(spec=TelegramNotifier)
    scanner = YahooLiveScanner(
        symbols=["TEST"],
        notifier=mock_notifier,
        feed="yfinance",
        confirm_watch=False,
        state_path=tmp_path / "s.json",
        alert_log_path=tmp_path / "a.jsonl",
        clock=lambda: datetime(2026, 12, 21, 12, 36, 0),  # Monday
    )
    scanner.run_forever(send_startup_ping=True, stop_after_ist="12:35")
    assert scanner.session_cycles_run == 0
    assert mock_notifier.send_async.call_count == 0


def test_live_scanner_workflow_yaml_structure():
    wf_path = Path(".github/workflows/live_scanner.yml")
    assert wf_path.exists(), "Missing .github/workflows/live_scanner.yml"
    text = wf_path.read_text(encoding="utf-8")
    assert "TELEGRAM_BOT_TOKEN" in text
    assert "TELEGRAM_CHAT_ID" in text
    assert "live-yahoo" in text
    assert "yfinance" in text
    assert "20 3 * * 1-5" in text
    assert "35 7 * * 1-5" in text
    assert "actions/cache/restore@v4" in text
    assert "actions/cache/save@v4" in text
    assert "actions/upload-artifact@v4" in text


def test_deduplicator_never_repeats_same_candle_same_symbol_same_day_or_confirm(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor

    from volscan.models import Signal

    state = tmp_path / "dedupe.json"
    dedupe = AlertDeduplicator(state_path=state, one_per_symbol_per_day=True)

    sig_1420 = Signal(
        symbol="SIGACHI",
        timeframe="5m",
        timestamp=datetime(2026, 12, 18, 14, 20),
        close=28.43,
        volume=100000,
        relative_volume=50.0,
        breakout_line=28.0,
        vwap=27.8,
        atr=0.2,
        track="early_2bar_close",
    )
    sig_1425_same_day = Signal(
        symbol="SIGACHI",
        timeframe="5m",
        timestamp=datetime(2026, 12, 18, 14, 25),
        close=29.10,
        volume=120000,
        relative_volume=60.0,
        breakout_line=28.5,
        vwap=28.1,
        atr=0.25,
        track="core_confirm_high",
    )
    sig_next_day = Signal(
        symbol="SIGACHI",
        timeframe="5m",
        timestamp=datetime(2026, 12, 21, 10, 30),
        close=31.0,
        volume=95000,
        relative_volume=40.0,
        breakout_line=30.5,
        vwap=30.2,
        atr=0.3,
        track="core_confirm_high",
    )

    # 1. Thread-safety race check: 16 concurrent threads checking the same signal -> EXACTLY 1 True
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(lambda _: dedupe.first_time(sig_1420), range(16)))
    assert sum(results) == 1

    # 2. Same symbol on a later candle the SAME day -> blocked!
    assert dedupe.first_time(sig_1425_same_day) is False

    # 3. Confirm-high trigger -> fires once only, even after restart!
    assert dedupe.first_confirm_trigger(sig_1420) is True
    assert dedupe.first_confirm_trigger(sig_1420) is False

    # 4. Restarted deduplicator loads persisted JSON -> still blocks both same-day signals & confirm!
    dedupe2 = AlertDeduplicator(state_path=state, one_per_symbol_per_day=True)
    assert dedupe2.first_time(sig_1420) is False
    assert dedupe2.first_time(sig_1425_same_day) is False
    assert dedupe2.first_confirm_trigger(sig_1420) is False

    # 5. Next trading day -> allowed fresh!
    assert dedupe2.first_time(sig_next_day) is True
    assert dedupe2.first_time(sig_next_day) is False


def test_run_forever_exits_immediately_when_market_closed(tmp_path: Path):
    from volscan.live_yahoo import is_nse_session_or_premarket

    # Exact timestamp from user issue: 2026-12-22 03:09:22 IST (Tuesday overnight)
    closed_times = [
        datetime(2026, 12, 22, 3, 9, 22),   # overnight before 08:45
        datetime(2026, 12, 22, 15, 40, 0),  # after market close 15:35
        datetime(2026, 12, 26, 11, 0, 0),   # Saturday
        datetime(2026, 12, 27, 11, 0, 0),   # Sunday
    ]
    for dt in closed_times:
        assert is_nse_session_or_premarket(dt) is False
        mock_notifier = MagicMock(spec=TelegramNotifier)
        fetch_called = MagicMock()
        scanner = YahooLiveScanner(
            symbols=["SIGACHI"],
            notifier=mock_notifier,
            feed="yfinance",
            confirm_watch=False,
            state_path=tmp_path / "closed_s.json",
            alert_log_path=tmp_path / "closed_a.jsonl",
            batch_fetcher=fetch_called,
            clock=lambda d=dt: d,
        )
        scanner.run_forever(send_startup_ping=True, exit_when_closed=True)
        # Must NOT fetch any data, must NOT send startup ping, must NOT loop!
        assert fetch_called.call_count == 0
        assert mock_notifier.send_async.call_count == 0
        assert scanner.session_cycles_run == 0

    # Valid pre-market warmup (08:50 IST) and regular market hours (11:30 IST)
    assert is_nse_session_or_premarket(datetime(2026, 12, 22, 8, 50, 0)) is True
    assert is_nse_session_or_premarket(datetime(2026, 12, 22, 11, 30, 0)) is True

    # Verify workflow gate cancels directly when market is closed
    wf_text = Path(".github/workflows/live_scanner.yml").read_text(encoding="utf-8")
    assert "gh run cancel" in wf_text
    assert "steps.gate.outputs.should_run == 'true'" in wf_text


def test_active_entry_window_and_nse_holiday_detection(tmp_path: Path):
    from volscan.live_yahoo import is_bar_in_active_entry_window

    cfg = StrategyConfig()
    # Active window: 10:00-12:25 and 13:30-14:30 IST (default skip_lunch_window=True)
    assert is_bar_in_active_entry_window(datetime(2026, 12, 22, 9, 55), cfg) is False
    assert is_bar_in_active_entry_window(datetime(2026, 12, 22, 10, 0), cfg) is True
    assert is_bar_in_active_entry_window(datetime(2026, 12, 22, 12, 25), cfg) is True
    assert is_bar_in_active_entry_window(datetime(2026, 12, 22, 12, 30), cfg) is False
    assert is_bar_in_active_entry_window(datetime(2026, 12, 22, 13, 25), cfg) is False
    assert is_bar_in_active_entry_window(datetime(2026, 12, 22, 13, 30), cfg) is True
    assert is_bar_in_active_entry_window(datetime(2026, 12, 22, 14, 30), cfg) is True
    assert is_bar_in_active_entry_window(datetime(2026, 12, 22, 14, 35), cfg) is False

    cfg_lunch = StrategyConfig(skip_lunch_window=False)
    assert is_bar_in_active_entry_window(datetime(2026, 12, 22, 12, 45), cfg_lunch) is True

    # NSE holiday check: bellwethers only have yesterday's bar -> holiday=True
    yesterday_bar = pd.DataFrame(
        [{"timestamp": datetime(2026, 12, 21, 15, 25), "symbol": "RELIANCE", "timeframe": "5m", "open": 100, "high": 101, "low": 99, "close": 100.5, "volume": 1000}]
    )
    today_bar = pd.DataFrame(
        [{"timestamp": datetime(2026, 12, 22, 9, 30), "symbol": "RELIANCE", "timeframe": "5m", "open": 100, "high": 101, "low": 99, "close": 100.5, "volume": 1000}]
    )

    s_hol = YahooLiveScanner(
        symbols=["RELIANCE"],
        feed="yfinance",
        state_path=tmp_path / "h1.json",
        batch_fetcher=lambda syms, **kw: {s: yesterday_bar for s in syms},
    )
    assert s_hol.check_nse_holiday(date(2026, 12, 22)) is True

    s_open = YahooLiveScanner(
        symbols=["RELIANCE"],
        feed="yfinance",
        state_path=tmp_path / "h2.json",
        batch_fetcher=lambda syms, **kw: {s: today_bar for s in syms},
    )
    assert s_open.check_nse_holiday(date(2026, 12, 22)) is False

    # Network hiccup (empty response) must NOT falsely report a holiday
    s_net = YahooLiveScanner(
        symbols=["RELIANCE"],
        feed="yfinance",
        state_path=tmp_path / "h3.json",
        batch_fetcher=lambda syms, **kw: {},
    )
    assert s_net.check_nse_holiday(date(2026, 12, 22)) is False


def test_running_candle_intrabar_alert_fires_early_and_never_duplicates_at_close(tmp_path: Path):
    from volscan.live_yahoo import filter_bars_for_scan

    df_5m, df_1d = _build_synthetic_22d_dataset("LIVEB")
    bar_start = df_5m["timestamp"].iloc[-1].to_pydatetime()  # 11:10:00
    boundary = bar_start + timedelta(minutes=5)               # 11:15:00

    # 1. At +30s (<60s min_forming_elapsed_s): forming bar is excluded
    too_early = filter_bars_for_scan(
        df_5m, bar_start + timedelta(seconds=30), include_forming=True, min_forming_elapsed_s=60.0
    )
    assert too_early["timestamp"].iloc[-1].to_pydatetime() < bar_start

    # 2. At +125s (2m05s into the running 5m bar, 175s BEFORE close!): forming bar fires live alert!
    current_time = [bar_start + timedelta(seconds=125)]

    def fake_batch(syms: list[str], *, interval: str = "5m", period: str = "1d"):
        if interval == "1d":
            return {s: df_1d for s in syms}
        if period == "5d":
            return {s: df_5m.iloc[:-1].copy() for s in syms}
        return {s: df_5m.copy() for s in syms}

    mock_notifier = MagicMock(spec=TelegramNotifier)
    scanner = YahooLiveScanner(
        config=StrategyConfig(max_trades_per_day=3),
        symbols=["LIVEB"],
        notifier=mock_notifier,
        feed="yfinance",
        live_intrabar=True,
        min_forming_elapsed_s=60.0,
        confirm_watch=False,
        state_path=tmp_path / "ib_seen.json",
        alert_log_path=tmp_path / "ib_alerts.jsonl",
        batch_fetcher=fake_batch,
        clock=lambda: current_time[0],
    )
    scanner.prepare_session(session_day=bar_start.date())

    fired_live, _ = scanner.scan_once(expected_bar_ts=bar_start, boundary_ist=boundary, include_forming=True)
    assert [s.symbol for s in fired_live] == ["LIVEB"]
    assert mock_notifier.send_async.call_count == 1
    assert "LIVEB" in scanner.hot_symbols
    # Immutable completed RAM buffer must NOT permanently store the unfinished running bar
    assert scanner.buffers["LIVEB"]["timestamp"].iloc[-1].to_pydatetime() < bar_start

    msg = mock_notifier.send_async.call_args_list[0].args[0]
    assert "RUNNING CANDLE BREAKOUT" in msg
    assert "RUNNING 2m05s / 5m00s" in msg
    assert f"Alert Sent: {(bar_start + timedelta(seconds=125)).strftime('%Y-%m-%d %H:%M:%S IST')}" in msg
    assert "Early live alert: 175s BEFORE candle close" in msg

    # 3. At candle close (+0.3s after 11:15:00): MUST NOT send a duplicate alert!
    current_time[0] = boundary + timedelta(milliseconds=300)
    fired_close, _ = scanner.scan_once(expected_bar_ts=bar_start, boundary_ist=boundary, include_forming=False)
    assert fired_close == []
    assert mock_notifier.send_async.call_count == 1


def test_hot_symbols_prioritized_in_chunk_one(tmp_path: Path):
    scanner = YahooLiveScanner(
        symbols=["AAA", "BBB", "HOT1", "CCC", "HOT2", "DDD"],
        feed="yfinance",
        batch_size=3,
        state_path=tmp_path / "hot.json",
    )
    scanner.hot_symbols = {"HOT1", "HOT2"}
    chunks = scanner._prioritized_chunks(["AAA", "BBB", "HOT1", "CCC", "HOT2", "DDD"])
    assert chunks[0] == ["HOT1", "HOT2"]
    assert chunks[1] == ["AAA", "BBB", "CCC"]
    assert chunks[2] == ["DDD"]


def _mini_5m_frame() -> pd.DataFrame:
    ts = pd.date_range("2026-12-31 09:15", periods=3, freq="5min")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": [100.0] * 3,
            "high": [100.5] * 3,
            "low": [99.5] * 3,
            "close": [100.0] * 3,
            "volume": [1000] * 3,
        }
    )


def test_scan_once_isolates_per_symbol_failure_yfinance(tmp_path: Path):
    """One symbol raising in the 5m yfinance poll must not skip later symbols;
    the failed symbol is queued for the boundary-cycle retry passes."""
    frame = _mini_5m_frame()
    scanner = YahooLiveScanner(
        config=StrategyConfig(),
        symbols=["BAD5M", "GOOD5M"],
        feed="yfinance",
        notifier=None,
        dry_run=True,
        batch_fetcher=lambda syms, interval="5m", period="1d": {s: frame for s in syms},
        clock=lambda: datetime(2026, 12, 31, 10, 45, 30),
        state_path=tmp_path / "iso5_seen.json",
        alert_log_path=tmp_path / "iso5_alerts.jsonl",
    )
    processed: list[str] = []

    def flaky(sym, *args, **kwargs):
        if sym == "BAD5M":
            raise RuntimeError("boom")
        processed.append(sym)

    scanner._process_symbol_bars = flaky  # instance attribute (unbound)
    fired, pending = scanner.scan_once(
        symbols=["BAD5M", "GOOD5M"],
        expected_bar_ts=datetime(2026, 12, 31, 10, 40),
        boundary_ist=datetime(2026, 12, 31, 10, 45),
    )
    assert processed == ["GOOD5M"]
    assert pending == ["BAD5M"]
    assert fired == []


def test_scan_once_isolates_batch_chunk_failure(tmp_path: Path):
    """A batch_fetcher raising for one chunk must not abort later chunks."""
    frame = _mini_5m_frame()

    def batch(syms, interval="5m", period="1d"):
        if "BAD5M" in syms:
            raise RuntimeError("feed boom")
        return {s: frame for s in syms}

    scanner = YahooLiveScanner(
        config=StrategyConfig(),
        symbols=["BAD5M", "GOOD5M"],
        feed="yfinance",
        batch_size=1,
        notifier=None,
        dry_run=True,
        batch_fetcher=batch,
        clock=lambda: datetime(2026, 12, 31, 10, 45, 30),
        state_path=tmp_path / "chunk_seen.json",
        alert_log_path=tmp_path / "chunk_alerts.jsonl",
    )
    processed: list[str] = []
    scanner._process_symbol_bars = lambda sym, *a, **k: processed.append(sym)
    _fired, pending = scanner.scan_once(
        symbols=["BAD5M", "GOOD5M"],
        expected_bar_ts=datetime(2026, 12, 31, 10, 40),
        boundary_ist=datetime(2026, 12, 31, 10, 45),
    )
    assert processed == ["GOOD5M"]
    assert pending == ["BAD5M"]


def test_scan_once_isolates_per_symbol_failure_yahoo_v8(tmp_path: Path):
    """Same per-symbol isolation on the yahoo_v8 thread-pool branch."""
    frame = _mini_5m_frame()
    scanner = YahooLiveScanner(
        config=StrategyConfig(),
        symbols=["BAD5M", "GOOD5M"],
        feed="yahoo_v8",
        notifier=None,
        dry_run=True,
        fetcher=lambda s, interval="5m", range_str="1d", timeout=5.0: (frame, None),
        clock=lambda: datetime(2026, 12, 31, 10, 45, 30),
        state_path=tmp_path / "v8_seen.json",
        alert_log_path=tmp_path / "v8_alerts.jsonl",
    )
    processed: list[str] = []

    def flaky(sym, *args, **kwargs):
        if sym == "BAD5M":
            raise RuntimeError("boom")
        processed.append(sym)

    scanner._process_symbol_bars = flaky  # instance attribute (unbound)
    _fired, pending = scanner.scan_once(
        symbols=["BAD5M", "GOOD5M"],
        expected_bar_ts=datetime(2026, 12, 31, 10, 40),
        boundary_ist=datetime(2026, 12, 31, 10, 45),
    )
    assert processed == ["GOOD5M"]
    assert pending == ["BAD5M"]


def test_holiday_probe_survives_fetch_failure(tmp_path: Path):
    """A raising probe fetch must read as 'market open' (False), never crash."""
    scanner = YahooLiveScanner(
        config=StrategyConfig(),
        symbols=["RELIANCE"],
        notifier=None,
        dry_run=True,
        state_path=tmp_path / "hol_seen.json",
        alert_log_path=tmp_path / "hol_alerts.jsonl",
    )

    def raiser(*args, **kwargs):
        raise RuntimeError("network down")

    scanner._fetch_many = raiser  # instance attribute (unbound)
    assert scanner.check_nse_holiday(date(2026, 12, 31)) is False






