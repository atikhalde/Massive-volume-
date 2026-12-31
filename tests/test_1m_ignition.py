"""Tests for the ADDITIONAL opt-in 1m ignition alerts.

- Aggressive: alert/entry at the ignition-candle CLOSE on 1m bars.
- Confirmed:  alert/entry only when the NEXT 1m bar breaks the ignition high.
- Original 5m tracks, daily cap and dedupe remain completely untouched:
  the new tracks are OFF by default, hard-gated to timeframe == "1m", and
  dispatch through an isolated dedupe key that never consumes the V00 cap.
"""

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from volscan.backtest import run_backtest
from volscan.config import StrategyConfig, build_1m_ignition_config
from volscan.scanner import scan_bars

IGN_TS = datetime(2026, 12, 31, 10, 45)
FOLLOW_TS = datetime(2026, 12, 31, 10, 46)


def _make_1m_coil_session() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Dead-flat 1m coil at ₹100 (09:15-10:44), ignition candle at 10:45, follow bar 10:46."""
    start = datetime(2026, 12, 31, 9, 15)
    rows = [
        {
            "timestamp": start + timedelta(minutes=i),
            "symbol": "IGN1M",
            "timeframe": "1m",
            "open": 100.10,
            "high": 100.25,
            "low": 99.95,
            "close": 100.00,
            "volume": 4000,
        }
        for i in range(90)
    ]
    ign = {
        "timestamp": IGN_TS,
        "symbol": "IGN1M",
        "timeframe": "1m",
        "open": 100.10,
        "high": 101.45,
        "low": 100.00,
        "close": 101.30,
        "volume": 180000,
    }
    fol = {
        "timestamp": FOLLOW_TS,
        "symbol": "IGN1M",
        "timeframe": "1m",
        "open": 101.35,
        "high": 101.60,
        "low": 101.20,
        "close": 101.50,
        "volume": 90000,
    }
    daily_ctx = {
        "history_days": 22,
        "prev_day_close": 100.0,
        "recent_daily_vol": 400000.0,
        "baseline_daily_vol": 800000.0,
        "prior_vol_dry_ratio": 0.30,
        "prior_vol_dry_ratio_3d": 0.28,
        "avg_daily_turnover_cr": 4.0,
        "prev_day_range_pct": 0.03,
        "prior_10d_return_pct": 0.02,
        "daily_ema10_above_20": True,
        "pos_in_20d_range": 0.65,
    }
    return pd.DataFrame(rows + [ign]), pd.DataFrame(rows + [ign, fol]), pd.DataFrame(rows), daily_ctx


def _extended_follow(df_full: pd.DataFrame) -> pd.DataFrame:
    """Append 30 quiet follow-through bars so backtest exits have room to run."""
    extra = [
        {
            "timestamp": FOLLOW_TS + timedelta(minutes=1 + i),
            "symbol": "IGN1M",
            "timeframe": "1m",
            "open": 101.50,
            "high": 101.55,
            "low": 101.45,
            "close": 101.50,
            "volume": 4000,
        }
        for i in range(30)
    ]
    return pd.concat([df_full, pd.DataFrame(extra)], ignore_index=True)


def test_1m_ignition_defaults_off():
    cfg = StrategyConfig()
    assert cfg.enable_1m_ignition_aggressive is False
    assert cfg.enable_1m_ignition_confirmed is False
    # Derived builder resets the opt-in flags (no recursion) but keeps entry mode.
    assert build_1m_ignition_config(cfg, "close").entry_mode == "close"
    assert build_1m_ignition_config(cfg, "confirm_high").entry_mode == "confirm_high"
    with pytest.raises(ValueError):
        build_1m_ignition_config(cfg, "pullback_mid")


def test_1m_ignition_off_by_default_and_5m_guard():
    df_ign, _df_full, _coil, ctx = _make_1m_coil_session()

    # Flags OFF: no ignition tracks (and nothing else qualifies on this fixture).
    sigs = scan_bars(df_ign, StrategyConfig(), daily_context=ctx)
    assert [s for s in sigs if s.track.startswith("ignition_1m")] == []

    # Flags ON but timeframe == "5m": hard guard — original behaviour untouched.
    df_5m = df_ign.copy()
    df_5m["timeframe"] = "5m"
    sigs_5m = scan_bars(
        df_5m,
        StrategyConfig(enable_1m_ignition_aggressive=True, enable_1m_ignition_confirmed=True),
        daily_context=ctx,
        ignition_1m_aggressive=True,
        ignition_1m_confirmed=True,
    )
    assert [s for s in sigs_5m if s.track.startswith("ignition_1m")] == []


def test_1m_aggressive_fires_at_ignition_close():
    df_ign, _df_full, _coil, ctx = _make_1m_coil_session()
    sigs = scan_bars(
        df_ign,
        StrategyConfig(),
        daily_context=ctx,
        last_bar_only=True,
        ignition_1m_aggressive=True,
    )
    agg = [s for s in sigs if s.track == "ignition_1m_close"]
    assert len(agg) == 1
    sig = agg[0]
    assert sig.timestamp == IGN_TS
    assert sig.entry_price == pytest.approx(101.30)  # ignition-candle CLOSE
    assert sig.stop_price < sig.entry_price < sig.tp1_price
    assert sig.timeframe == "1m"


def test_1m_confirmed_setup_uses_ignition_high_as_buy_stop():
    df_ign, _df_full, _coil, ctx = _make_1m_coil_session()
    sigs = scan_bars(
        df_ign,
        StrategyConfig(),
        daily_context=ctx,
        ignition_1m_confirmed=True,
    )
    conf = [s for s in sigs if s.track == "ignition_1m_confirm_high"]
    assert len(conf) == 1
    assert conf[0].timestamp == IGN_TS
    assert conf[0].entry_price == pytest.approx(101.45)  # ignition HIGH = buy-stop


def test_1m_both_modes_emit_independently_on_same_bar():
    """Sequential suppression is NOT wanted for alerts: when both 1m modes qualify
    on the ignition bar, BOTH signals must be emitted (aggressive = enter now,
    confirmed = buy-stop setup) so neither alert is ever missed."""
    _df_ign, df_full, _coil, ctx = _make_1m_coil_session()
    sigs = scan_bars(
        df_full,
        StrategyConfig(),
        daily_context=ctx,
        ignition_1m_aggressive=True,
        ignition_1m_confirmed=True,
    )
    tracks = [s.track for s in sigs if s.timestamp == IGN_TS]
    assert tracks == ["ignition_1m_close", "ignition_1m_confirm_high"]


def test_1m_ignition_never_suppressed_by_original_track_same_bar():
    """If an original track (Core here) also qualifies on the ignition bar, the
    ignition alerts must STILL emit alongside it — never suppressed."""
    df_ign, _df_full, _coil, ctx = _make_1m_coil_session()
    df2 = df_ign.copy()
    mask = df2["timestamp"] == pd.Timestamp(IGN_TS)
    # Stronger ignition bar that also satisfies the original Core thresholds.
    df2.loc[mask, ["open", "high", "low", "close"]] = [100.10, 102.00, 99.95, 101.85]
    sigs = scan_bars(
        df2,
        StrategyConfig(),
        daily_context=ctx,
        ignition_1m_aggressive=True,
        ignition_1m_confirmed=True,
    )
    tracks = [s.track for s in sigs if s.timestamp == IGN_TS]
    assert "core_confirm_high" in tracks
    assert "ignition_1m_close" in tracks
    assert "ignition_1m_confirm_high" in tracks


def _make_live_scanner(tmp_path: Path, df: pd.DataFrame, ctx: dict, **cfg_kw):
    from volscan.live_yahoo import YahooLiveScanner

    state = {"df": df}

    def fake_fetcher(sym, interval="1m", range_str="1d", timeout=5.0):
        assert interval == "1m"
        return state["df"], None

    cfg = StrategyConfig(**cfg_kw)
    scanner = YahooLiveScanner(
        config=cfg,
        notifier=None,
        dry_run=True,
        fetcher=fake_fetcher,
        state_path=tmp_path / "ign1m_seen.json",
        alert_log_path=tmp_path / "ign1m_alerts.jsonl",
    )
    scanner.daily_contexts = {"IGN1M": ctx}
    return scanner, state


def test_live_aggressive_then_confirmed_dispatch_cap_isolated(tmp_path: Path, capsys):
    df_ign, df_full, _coil, ctx = _make_1m_coil_session()
    scanner, state = _make_live_scanner(
        tmp_path,
        df_ign,
        ctx,
        enable_1m_ignition_aggressive=True,
        enable_1m_ignition_confirmed=True,
    )

    # 10:46:30 IST poll: latest completed 1m bar == ignition (10:45) -> aggressive only.
    fired: list = []
    scanner._process_1m_symbol_bars("IGN1M", state["df"], datetime(2026, 12, 31, 10, 46, 30), fired)
    assert [s.track for s in fired] == ["ignition_1m_close"]
    assert fired[0].entry_price == pytest.approx(101.30)

    # 10:47:30 IST poll: follow bar (10:46) broke ignition high -> confirmed alert.
    state["df"] = df_full
    fired2: list = []
    scanner._process_1m_symbol_bars("IGN1M", state["df"], datetime(2026, 12, 31, 10, 47, 30), fired2)
    assert [s.track for s in fired2] == ["ignition_1m_confirm_high"]
    trig = fired2[0]
    assert trig.timestamp == FOLLOW_TS
    assert trig.entry_price == pytest.approx(101.45)  # max(next open 101.35, ignition high 101.45)

    # Cap isolation: original V00 daily count untouched by both 1m alerts.
    assert scanner.dedupe.daily_count("2026-12-31") == 0
    assert scanner.session_alerts_fired == 0
    assert scanner.session_ignition_1m_alerts_fired == 2

    out = capsys.readouterr().out
    assert "1M IGNITION" in out
    assert "CONFIRMED" in out

    # Re-poll: isolated dedupe blocks repeats (1 per symbol+track+day).
    fired3: list = []
    scanner._process_1m_symbol_bars("IGN1M", state["df"], datetime(2026, 12, 31, 10, 48, 30), fired3)
    assert fired3 == []
    assert scanner.session_ignition_1m_alerts_fired == 2


def test_live_confirmed_no_break_no_alert(tmp_path: Path):
    _df_ign, df_full, _coil, ctx = _make_1m_coil_session()
    # Follow bar fails to break the ignition high (101.45).
    df_full = df_full.copy()
    df_full.loc[df_full["timestamp"] == FOLLOW_TS, ["high", "close"]] = [101.40, 101.38]
    scanner, _state = _make_live_scanner(
        tmp_path, df_full, ctx, enable_1m_ignition_confirmed=True
    )
    fired: list = []
    scanner._process_1m_symbol_bars("IGN1M", df_full, datetime(2026, 12, 31, 10, 47, 30), fired)
    assert fired == []


def test_backtest_1m_aggressive_and_confirmed_parity():
    _df_ign, df_full, _coil, _ctx = _make_1m_coil_session()
    df_ext = _extended_follow(df_full)

    trades_agg, _ = run_backtest(df_ext, StrategyConfig(enable_1m_ignition_aggressive=True))
    assert len(trades_agg) == 1
    assert trades_agg.iloc[0]["signal_track"] == "ignition_1m_close"
    assert trades_agg.iloc[0]["entry_price"] == pytest.approx(101.30)

    trades_conf, _ = run_backtest(df_ext, StrategyConfig(enable_1m_ignition_confirmed=True))
    assert len(trades_conf) == 1
    assert trades_conf.iloc[0]["signal_track"] == "ignition_1m_confirm_high"
    # Confirmed entry fills on the NEXT 1m bar at max(open, ignition high).
    assert trades_conf.iloc[0]["entry_price"] == pytest.approx(101.45)


def test_backtest_1m_ignition_off_by_default():
    _df_ign, df_full, _coil, _ctx = _make_1m_coil_session()
    trades, _ = run_backtest(_extended_follow(df_full), StrategyConfig())
    assert [t for t in trades.get("signal_track", pd.Series(dtype=str)).tolist() if "ignition_1m" in str(t)] == []


def test_cli_1m_ignition_flags_map_to_config():
    from volscan.cli import build_parser, config_from_args

    parser = build_parser()
    args = parser.parse_args(
        [
            "live-yahoo",
            "--1m-ignition-aggressive",
            "--1m-ignition-confirmed",
        ]
    )
    cfg = config_from_args(args)
    assert cfg.enable_1m_ignition_aggressive is True
    assert cfg.enable_1m_ignition_confirmed is True

    args_off = parser.parse_args(["live-yahoo"])
    cfg_off = config_from_args(args_off)
    assert cfg_off.enable_1m_ignition_aggressive is False
    assert cfg_off.enable_1m_ignition_confirmed is False
    assert cfg_off.enable_1m_ignition_cum is False

    args_cum = parser.parse_args(["live-yahoo", "--1m-ignition-cum"])
    assert config_from_args(args_cum).enable_1m_ignition_cum is True


def test_live_yahoo_1m_ignition_on_by_default_with_opt_outs():
    """Next-session behaviour: live-yahoo runs Track A + Track B + both 1m modes
    automatically; each 1m mode can be disabled independently."""
    from volscan.cli import build_parser, live_1m_ignition_enabled

    parser = build_parser()

    # Default live-yahoo session: ALL THREE 1m alerts ON automatically.
    assert live_1m_ignition_enabled(parser.parse_args(["live-yahoo"])) == (True, True, True)
    # Explicit opt-in flags also ON (idempotent).
    assert live_1m_ignition_enabled(
        parser.parse_args(["live-yahoo", "--1m-ignition-aggressive", "--1m-ignition-confirmed", "--1m-ignition-cum"])
    ) == (True, True, True)
    # Per-mode opt-outs.
    assert live_1m_ignition_enabled(
        parser.parse_args(["live-yahoo", "--no-1m-ignition-aggressive"])
    ) == (False, True, True)
    assert live_1m_ignition_enabled(
        parser.parse_args(["live-yahoo", "--no-1m-ignition-confirmed"])
    ) == (True, False, True)
    assert live_1m_ignition_enabled(
        parser.parse_args(["live-yahoo", "--no-1m-ignition-cum"])
    ) == (True, True, False)
    assert live_1m_ignition_enabled(
        parser.parse_args(["live-yahoo", "--no-1m-ignition-aggressive", "--no-1m-ignition-confirmed", "--no-1m-ignition-cum"])
    ) == (False, False, False)


def test_live_scanner_honours_config_1m_flags_and_defaults_off(tmp_path: Path):
    from volscan.live_yahoo import YahooLiveScanner

    base = dict(
        symbols=["IGN1M"],
        notifier=None,
        dry_run=True,
        state_path=tmp_path / "seen.json",
        alert_log_path=tmp_path / "alerts.jsonl",
    )
    # Library/backtest defaults remain OFF (report parity)...
    assert YahooLiveScanner(config=StrategyConfig(), **base).ignition_1m_aggressive is False
    assert YahooLiveScanner(config=StrategyConfig(), **base).ignition_1m_confirmed is False
    assert YahooLiveScanner(config=StrategyConfig(), **base).ignition_1m_cum is False
    # ...while config opt-in enables them on the scanner (as cmd_live_yahoo passes).
    cfg = StrategyConfig(
        enable_1m_ignition_aggressive=True,
        enable_1m_ignition_confirmed=True,
        enable_1m_ignition_cum=True,
    )
    scanner = YahooLiveScanner(config=cfg, **base)
    assert scanner.ignition_1m_aggressive is True
    assert scanner.ignition_1m_confirmed is True
    assert scanner.ignition_1m_cum is True


def test_workflow_1m_ignition_defaults_on():
    wf = Path(".github/workflows/live_scanner.yml").read_text(encoding="utf-8")
    for key in ("ignition_1m_aggressive", "ignition_1m_confirmed", "ignition_1m_cum"):
        block = wf.split(f"{key}:")[1][:400]
        assert "default: true" in block, key
    # Scheduled runs (empty inputs) fall back to true; explicit false passes --no- flags.
    assert "github.event.inputs.ignition_1m_aggressive == '' && 'true'" in wf
    assert "github.event.inputs.ignition_1m_confirmed == '' && 'true'" in wf
    assert "github.event.inputs.ignition_1m_cum == '' && 'true'" in wf
    assert 'ARGS+=(--no-1m-ignition-aggressive)' in wf
    assert 'ARGS+=(--no-1m-ignition-confirmed)' in wf
    assert 'ARGS+=(--no-1m-ignition-cum)' in wf


def test_live_aggressive_late_poll_still_fires_within_window(tmp_path: Path):
    """A lagging Yahoo poll must not miss the ignition bar: with the follow bar
    already completed (latest=10:46), the 10:45 ignition is inside the 3-bar
    recent window and the aggressive alert still fires exactly once."""
    _df_ign, df_full, _coil, ctx = _make_1m_coil_session()
    scanner, _state = _make_live_scanner(
        tmp_path, df_full, ctx, enable_1m_ignition_aggressive=True
    )
    fired: list = []
    scanner._process_1m_symbol_bars("IGN1M", df_full, datetime(2026, 12, 31, 10, 47, 30), fired)
    assert [s.track for s in fired] == ["ignition_1m_close"]
    assert fired[0].timestamp == IGN_TS

    fired2: list = []
    scanner._process_1m_symbol_bars("IGN1M", df_full, datetime(2026, 12, 31, 10, 48, 30), fired2)
    assert fired2 == []  # deduped — fires once only


# ---------------------------------------------------------------------------
# Cumulative (multi-bar "grind") ignition — DBL 2026-12-31 pattern: no single
# 1m bar is explosive, but 3 bars grind +1.85% off the coil low on heavy
# cumulative volume. Single-bar tracks stay silent; the cum track fires.
# ---------------------------------------------------------------------------

GRIND_TS = datetime(2026, 12, 31, 10, 47)


def _make_1m_grind_session() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Dead-flat coil (09:15-10:44), then a 3-bar grind: 10:45/10:46/10:47."""
    _df_ign, _df_full, _coil, ctx = _make_1m_coil_session()
    grind = [
        {"timestamp": datetime(2026, 12, 31, 10, 45), "symbol": "IGN1M", "timeframe": "1m",
         "open": 100.05, "high": 100.45, "low": 100.00, "close": 100.35, "volume": 3000},
        {"timestamp": datetime(2026, 12, 31, 10, 46), "symbol": "IGN1M", "timeframe": "1m",
         "open": 100.40, "high": 101.20, "low": 100.35, "close": 101.15, "volume": 9000},
        {"timestamp": GRIND_TS, "symbol": "IGN1M", "timeframe": "1m",
         "open": 101.20, "high": 101.95, "low": 101.10, "close": 101.80, "volume": 14000},
    ]
    follow = {"timestamp": datetime(2026, 12, 31, 10, 48), "symbol": "IGN1M", "timeframe": "1m",
              "open": 101.85, "high": 102.05, "low": 101.70, "close": 101.95, "volume": 9000}
    return pd.DataFrame(grind), pd.DataFrame(grind + [follow]), ctx


def _make_daily_bars() -> pd.DataFrame:
    """22 prior daily bars + today's partial bar (overlay joins on today's session).

    Prior recent-5d vol 400k, 20d baseline ~730k (dry ~0.55), 3% ranges, close 100.
    Today's row is partial and must not leak into prior-session context.
    """
    rows = []
    start = datetime(2026, 12, 9)
    for i in range(23):
        if i >= 22:
            vol = 250000  # today (partial session)
        elif i >= 17:
            vol = 400000
        else:
            vol = 842105  # keeps 20d baseline ~730k, dry ratio ~0.55
        rows.append({
            "timestamp": start + timedelta(days=i), "symbol": "IGN1M", "timeframe": "1d",
            "open": 99.5, "high": 101.5, "low": 98.5, "close": 100.0, "volume": vol,
        })
    return pd.DataFrame(rows)


def test_1m_cum_grind_fires_where_single_bar_tracks_silent():
    grind, _full, ctx = _make_1m_grind_session()
    _df_ign, _df_full, coil, _ctx2 = _make_1m_coil_session()
    df = pd.concat([coil, grind], ignore_index=True)

    sigs = scan_bars(
        df, StrategyConfig(), daily_context=ctx,
        ignition_1m_aggressive=True, ignition_1m_confirmed=True, ignition_1m_cum=True,
    )
    cum = [s for s in sigs if s.track == "ignition_1m_cum_close"]
    assert len(cum) == 1
    sig = cum[0]
    assert sig.timestamp == GRIND_TS
    assert sig.entry_price == pytest.approx(101.80)  # detection-bar CLOSE
    # Structural stop at the window/coil low (99.95 less 0.02% buffer), not bar low.
    assert sig.stop_price == pytest.approx(99.95 * (1 - 0.0002), abs=0.05)
    assert sig.stop_price < sig.entry_price < sig.tp1_price
    # No single-bar ignition fired on the grind bars (bodies/volumes too small).
    assert [s for s in sigs if s.track in ("ignition_1m_close", "ignition_1m_confirm_high")] == []

    # One bar earlier (10:46) cumulative gain is only +1.2% — must NOT fire yet.
    df46 = df[df["timestamp"] <= datetime(2026, 12, 31, 10, 46)]
    sigs46 = scan_bars(df46, StrategyConfig(), daily_context=ctx, ignition_1m_cum=True)
    assert [s for s in sigs46 if s.track == "ignition_1m_cum_close"] == []


def test_1m_cum_off_by_default_and_5m_guard():
    grind, _full, ctx = _make_1m_grind_session()
    _df_ign, _df_full, coil, _ctx2 = _make_1m_coil_session()
    df = pd.concat([coil, grind], ignore_index=True)

    assert StrategyConfig().enable_1m_ignition_cum is False
    sigs = scan_bars(df, StrategyConfig(), daily_context=ctx)
    assert [s for s in sigs if s.track == "ignition_1m_cum_close"] == []

    df_5m = df.copy()
    df_5m["timeframe"] = "5m"
    sigs_5m = scan_bars(
        df_5m, StrategyConfig(enable_1m_ignition_cum=True),
        daily_context=ctx, ignition_1m_cum=True,
    )
    assert [s for s in sigs_5m if s.track == "ignition_1m_cum_close"] == []


def test_live_cum_grind_dispatch_cap_isolated(tmp_path: Path, capsys):
    grind, full, ctx = _make_1m_grind_session()
    _df_ign, _df_full, coil, _ctx2 = _make_1m_coil_session()
    df = pd.concat([coil, grind], ignore_index=True)
    scanner, _state = _make_live_scanner(
        tmp_path, df, ctx, enable_1m_ignition_cum=True
    )

    # 10:48:30 IST poll: latest completed bar 10:47 is the detection bar.
    fired: list = []
    scanner._process_1m_symbol_bars("IGN1M", df, datetime(2026, 12, 31, 10, 48, 30), fired)
    assert [s.track for s in fired] == ["ignition_1m_cum_close"]
    assert fired[0].timestamp == GRIND_TS
    assert fired[0].entry_price == pytest.approx(101.80)
    assert scanner.dedupe.daily_count("2026-12-31") == 0  # 5m cap untouched
    assert scanner.session_ignition_1m_alerts_fired == 1
    assert "CUMULATIVE" in capsys.readouterr().out

    # Re-poll after the follow bar: isolated dedupe blocks repeats.
    df_full = pd.concat([coil, full], ignore_index=True)
    fired2: list = []
    scanner._process_1m_symbol_bars("IGN1M", df_full, datetime(2026, 12, 31, 10, 49, 30), fired2)
    assert [s.track for s in fired2 if s.track == "ignition_1m_cum_close"] == []


def test_backtest_1m_cum_parity():
    _grind, full, _ctx = _make_1m_grind_session()
    _df_ign, _df_full, coil, _ctx2 = _make_1m_coil_session()
    df = pd.concat([coil, full], ignore_index=True)
    extra = [
        {"timestamp": datetime(2026, 12, 31, 10, 49) + timedelta(minutes=i), "symbol": "IGN1M",
         "timeframe": "1m", "open": 101.95, "high": 102.00, "low": 101.85, "close": 101.95,
         "volume": 4000}
        for i in range(30)
    ]
    df_ext = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)

    trades, _ = run_backtest(
        df_ext, StrategyConfig(enable_1m_ignition_cum=True), daily_bars=_make_daily_bars()
    )
    assert len(trades) == 1
    assert trades.iloc[0]["signal_track"] == "ignition_1m_cum_close"
    assert trades.iloc[0]["entry_price"] == pytest.approx(101.80)
    # Window-low stop parity with the live scanner.
    assert trades.iloc[0]["stop_price"] == pytest.approx(99.95 * (1 - 0.0002), abs=0.05)


# ---------------------------------------------------------------------------
# Missed-alert audit regressions: 1m target coverage, sticky hot promotion,
# cum denominator fallback. (See scan_ignition_1m_once / _update_hot_status.)
# ---------------------------------------------------------------------------


def _targets_scanner(tmp_path: Path, symbols, eligible, hot):
    from volscan.live_yahoo import YahooLiveScanner

    def fake_fetcher(sym, interval="1m", range_str="1d", timeout=5.0):
        return pd.DataFrame(columns=["timestamp", "symbol", "timeframe", "open", "high", "low", "close", "volume"]), None

    scanner = YahooLiveScanner(
        config=StrategyConfig(),
        symbols=symbols,
        notifier=None,
        dry_run=True,
        fetcher=fake_fetcher,
        state_path=tmp_path / "tgt_seen.json",
        alert_log_path=tmp_path / "tgt_alerts.jsonl",
        ignition_1m_cum=True,
    )
    scanner.eligible_symbols = list(eligible)
    scanner.hot_symbols = set(hot)
    return scanner


def test_1m_targets_explicit_watchlist_scans_all_eligible_even_when_hot_subset(tmp_path: Path):
    """Watchlist mode must poll EVERY eligible symbol, not only the hot subset —
    a named symbol that has not surged on 5m yet can still ignite on 1m first."""
    scanner = _targets_scanner(tmp_path, ["IGN1M", "OTHER"], ["IGN1M", "OTHER"], {"OTHER"})
    _fired, targets = scanner.scan_ignition_1m_once()
    assert set(targets) == {"IGN1M", "OTHER"}


def test_1m_targets_all_mode_hot_plus_rotation(tmp_path: Path):
    """ALL-universe mode: hot symbols every poll + a rotating slice of the rest,
    advancing each poll so the full eligible universe is swept regularly."""
    eligible = [f"S{i:02d}" for i in range(10)]
    scanner = _targets_scanner(tmp_path, None, eligible, {"S00"})
    scanner.ignition_1m_rotate_slice = 3
    _f1, t1 = scanner.scan_ignition_1m_once()
    assert t1 == ["S00", "S01", "S02", "S03"]
    _f2, t2 = scanner.scan_ignition_1m_once()
    assert t2 == ["S00", "S04", "S05", "S06"]


def test_hot_status_sticky_after_promotion(tmp_path: Path):
    """Once promoted hot, a symbol stays hot for the session — a mid-pattern
    volume dip must not drop it from 1m polling."""
    scanner = _targets_scanner(tmp_path, ["IGN1M"], ["IGN1M"], set())
    surge = pd.DataFrame({"volume": [100] * 12 + [1000]})
    scanner._update_hot_status("IGN1M", surge)
    assert "IGN1M" in scanner.hot_symbols
    quiet = pd.DataFrame({"volume": [100] * 13})
    scanner._update_hot_status("IGN1M", quiet)
    assert "IGN1M" in scanner.hot_symbols


def test_cum_vol_share_falls_back_to_baseline_daily_vol():
    """If recent_daily_vol is missing/NaN, cum_vol_share uses baseline_daily_vol
    instead of going permanently blind."""
    from volscan.indicators import add_cumulative_ignition_columns

    n = 12
    feats = pd.DataFrame({
        "timestamp": [datetime(2026, 12, 31, 10, 0) + timedelta(minutes=i) for i in range(n)],
        "symbol": ["IGN1M"] * n,
        "timeframe": ["1m"] * n,
        "session": [datetime(2026, 12, 31).date()] * n,
        "open": [100.0] * n, "high": [100.5] * n, "low": [99.5] * n, "close": [100.2] * n,
        "volume": [10000] * n, "turnover": [100.2 * 10000] * n,
        "recent_daily_vol": [float("nan")] * n,
        "baseline_daily_vol": [100000.0] * n,
    })
    out = add_cumulative_ignition_columns(feats.copy(), StrategyConfig())
    assert out["cum_vol_share"].iloc[-1] == pytest.approx(0.6)


def test_cli_help_does_not_crash():
    """Regression: a literal '%' in an argparse help string crashes --help
    (argparse %-formats help text). Every subcommand help must render —
    enumerate subcommands dynamically so future commands are covered too."""
    import argparse

    from volscan.cli import build_parser

    parser = build_parser()
    sub_parsers = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    assert sub_parsers, "expected subcommands on the root parser"
    names = sorted(sub_parsers[0].choices)
    assert len(names) >= 10  # sanity: enumeration really sees the subcommands
    for argv in [["--help"], *[ [name, "--help"] for name in names ]]:
        with pytest.raises(SystemExit) as excinfo:
            parser.parse_args(argv)
        assert excinfo.value.code == 0, f"--help crashed for {argv}"


def test_live_1m_lazy_daily_ctx_fill_recovers_cum_alert(tmp_path: Path):
    """If the startup daily fetch failed for a symbol (no ctx), the 1m path
    retries once lazily and the cumulative alert still fires."""
    from volscan.live_yahoo import YahooLiveScanner

    grind, _full, _ctx = _make_1m_grind_session()
    _df_ign, _df_full, coil, _c = _make_1m_coil_session()
    df = pd.concat([coil, grind], ignore_index=True)
    daily = _make_daily_bars()

    def fake_batch(symbols, interval="1d", period="2mo"):
        assert interval == "1d"
        return {"IGN1M": daily}

    scanner = YahooLiveScanner(
        config=StrategyConfig(),
        symbols=["IGN1M"],
        notifier=None,
        dry_run=True,
        fetcher=lambda s, interval="1m", range_str="1d", timeout=5.0: (df, None),
        batch_fetcher=fake_batch,
        clock=lambda: datetime(2026, 12, 31, 10, 48, 30),
        state_path=tmp_path / "lazy_seen.json",
        alert_log_path=tmp_path / "lazy_alerts.jsonl",
        ignition_1m_cum=True,
    )
    assert scanner.daily_contexts.get("IGN1M") is None  # startup fetch "failed"
    fired: list = []
    scanner._process_1m_symbol_bars("IGN1M", df, datetime(2026, 12, 31, 10, 48, 30), fired)
    assert "IGN1M" in scanner.daily_contexts  # lazily filled
    assert [s.track for s in fired] == ["ignition_1m_cum_close"]


def test_1m_poll_isolates_per_symbol_failure(tmp_path: Path):
    """One symbol raising during 1m processing must not skip the remaining
    targets in the same poll."""
    from volscan.live_yahoo import YahooLiveScanner

    grind, _full, ctx = _make_1m_grind_session()
    _df_ign, _df_full, coil, _c = _make_1m_coil_session()
    df = pd.concat([coil, grind], ignore_index=True)

    scanner = YahooLiveScanner(
        config=StrategyConfig(),
        symbols=["BAD1M", "IGN1M"],
        notifier=None,
        dry_run=True,
        fetcher=lambda s, interval="1m", range_str="1d", timeout=5.0: (df, None),
        clock=lambda: datetime(2026, 12, 31, 10, 48, 30),
        state_path=tmp_path / "iso_seen.json",
        alert_log_path=tmp_path / "iso_alerts.jsonl",
        ignition_1m_cum=True,
    )
    scanner.eligible_symbols = ["BAD1M", "IGN1M"]
    scanner.daily_contexts = {"BAD1M": ctx, "IGN1M": ctx}
    orig_process = scanner._process_1m_symbol_bars

    def flaky(sym, raw_df, cur_ist, fired_list):
        if sym == "BAD1M":
            raise RuntimeError("boom")
        return orig_process(sym, raw_df, cur_ist, fired_list)

    scanner._process_1m_symbol_bars = flaky  # instance attribute (unbound)
    fired, targets = scanner.scan_ignition_1m_once()
    assert set(targets) == {"BAD1M", "IGN1M"}
    assert [s.track for s in fired] == ["ignition_1m_cum_close"]


def test_1m_targets_hot_cap_rotation(tmp_path: Path):
    """When sticky-hot grows past the per-poll cap, hot symbols rotate in
    slices instead of all being fetched every poll."""
    eligible = [f"S{i:02d}" for i in range(10)]
    scanner = _targets_scanner(tmp_path, None, eligible, set(eligible))
    scanner.ignition_1m_hot_max_scan = 3
    _f1, t1 = scanner.scan_ignition_1m_once()
    _f2, t2 = scanner.scan_ignition_1m_once()
    assert len(t1) == 3 and len(t2) == 3
    assert set(t1).isdisjoint(set(t2))


def _cum_grind_df_with_quiet_tail() -> tuple[pd.DataFrame, dict, pd.Timestamp]:
    """Grind session extended with quiet flat bars to 11:35, so the cumulative
    ignition bar sits ~50 min behind the latest bar (far outside any recency
    window) — simulates a cold symbol revisited after a long rotation gap."""
    grind, _full, ctx = _make_1m_grind_session()
    _df_ign, _df_full, coil, _c = _make_1m_coil_session()
    df = pd.concat([coil, grind], ignore_index=True)
    sigs = scan_bars(df, StrategyConfig(), daily_context=ctx, ignition_1m_cum=True)
    cum = [s for s in sigs if s.track == "ignition_1m_cum_close"]
    assert cum, "fixture must produce a cumulative ignition"
    sig_ts = pd.Timestamp(cum[0].timestamp)
    last = df.iloc[-1]
    tail_rows = []
    ts = pd.Timestamp(last["timestamp"]) + pd.Timedelta(minutes=1)
    end = pd.Timestamp("2026-12-31 11:35")
    while ts <= end:
        row = last.to_dict()
        row["timestamp"] = ts
        row["open"] = row["high"] = row["low"] = row["close"] = float(last["close"])
        row["volume"] = 100
        tail_rows.append(row)
        ts += pd.Timedelta(minutes=1)
    ext = pd.concat([df, pd.DataFrame(tail_rows)], ignore_index=True)
    return ext, ctx, sig_ts


def _make_cum_live_scanner(tmp_path: Path, df: pd.DataFrame, ctx: dict, name: str):
    from volscan.live_yahoo import YahooLiveScanner

    scanner = YahooLiveScanner(
        config=StrategyConfig(),
        symbols=["IGN1M"],
        notifier=None,
        dry_run=True,
        fetcher=lambda s, interval="1m", range_str="1d", timeout=5.0: (df, None),
        clock=lambda: datetime(2026, 12, 31, 11, 36, 30),
        state_path=tmp_path / f"{name}_seen.json",
        alert_log_path=tmp_path / f"{name}_alerts.jsonl",
        ignition_1m_cum=True,
    )
    scanner.daily_contexts = {"IGN1M": ctx}
    return scanner


def test_1m_catchup_fires_after_rotation_gap(tmp_path: Path):
    """A symbol revisited after a long gap still fires its ignition: bars that
    arrived since the previous visit are always offered (seen-through cursor),
    instead of being discarded by a fixed recency window."""
    ext, ctx, sig_ts = _cum_grind_df_with_quiet_tail()
    scanner = _make_cum_live_scanner(tmp_path, ext, ctx, "catchup")

    head = ext[ext["timestamp"] <= sig_ts - pd.Timedelta(minutes=2)].copy()
    head_latest = pd.Timestamp(head["timestamp"].iloc[-1])
    fired1: list = []
    scanner._process_1m_symbol_bars(
        "IGN1M", head, head_latest.to_pydatetime() + timedelta(seconds=90), fired1
    )
    assert fired1 == []

    ext_latest = pd.Timestamp(ext["timestamp"].iloc[-1])
    assert ext_latest - sig_ts > timedelta(minutes=30)  # outside any fixed window
    fired2: list = []
    scanner._process_1m_symbol_bars(
        "IGN1M", ext, ext_latest.to_pydatetime() + timedelta(seconds=90), fired2
    )
    assert [s.track for s in fired2] == ["ignition_1m_cum_close"]
    assert pd.Timestamp(fired2[0].timestamp) == sig_ts


def test_1m_first_visit_window_skips_stale_ignition(tmp_path: Path):
    """First visit of the day (or --once) keeps a bounded recency window: an
    ignition ~50 min behind the latest bar does NOT blast on first sight."""
    ext, ctx, sig_ts = _cum_grind_df_with_quiet_tail()
    scanner = _make_cum_live_scanner(tmp_path, ext, ctx, "firstvisit")
    ext_latest = pd.Timestamp(ext["timestamp"].iloc[-1])
    fired: list = []
    scanner._process_1m_symbol_bars(
        "IGN1M", ext, ext_latest.to_pydatetime() + timedelta(seconds=90), fired
    )
    assert fired == []


def test_backtest_cli_includes_three_1m_entries_by_default(tmp_path: Path):
    """End-to-end: `volscan backtest --timeframe 1m` includes all three 1m entry
    tracks by default (same defaults as live-yahoo), each disable-able via
    --no-1m-ignition-*; produced trades match library-level parity entries."""
    from volscan.cli import build_parser, cmd_backtest, live_1m_ignition_enabled

    parser = build_parser()
    assert live_1m_ignition_enabled(parser.parse_args(["backtest", "--csv", "x.csv"])) == (True, True, True)
    assert live_1m_ignition_enabled(
        parser.parse_args(["backtest", "--csv", "x.csv", "--no-1m-ignition-cum"])
    ) == (True, True, False)

    def run_cli(name: str, df: pd.DataFrame, extra: list[str], daily: pd.DataFrame | None = None) -> pd.DataFrame:
        csv_path = tmp_path / f"{name}.csv"
        df.to_csv(csv_path, index=False)
        out = tmp_path / name
        argv = ["backtest", "--csv", str(csv_path), "--timeframe", "1m", "--no-pdf", "--out", str(out), *extra]
        if daily is not None:
            dpath = tmp_path / f"{name}_daily.csv"
            daily.to_csv(dpath, index=False)
            argv += ["--daily-csv", str(dpath)]
        assert cmd_backtest(build_parser().parse_args(argv)) == 0
        return pd.read_csv(out / "trades.csv")

    def tracks(trades: pd.DataFrame) -> list[str]:
        if "signal_track" not in trades.columns:
            return []
        return trades["signal_track"].astype(str).tolist()

    # Aggressive + confirmed fixture (library parity: agg entry 101.30 at close,
    # confirmed entry 101.45 on next-bar high break). Default run: agg wins the bar.
    _df_ign, df_full, _coil, _ctx = _make_1m_coil_session()
    df_ext = _extended_follow(df_full)
    trades = run_cli("agg_default", df_ext, [])
    assert tracks(trades) == ["ignition_1m_close"]
    assert trades.iloc[0]["entry_price"] == pytest.approx(101.30)

    trades = run_cli("conf_optout_agg", df_ext, ["--no-1m-ignition-aggressive"])
    assert tracks(trades) == ["ignition_1m_confirm_high"]
    assert trades.iloc[0]["entry_price"] == pytest.approx(101.45)

    # Cumulative grind fixture (library parity: entry 101.80, window-low stop).
    _grind, full, _ctx_g = _make_1m_grind_session()
    _d2, _f2, coil2, _c2 = _make_1m_coil_session()
    df_cum = pd.concat([coil2, full], ignore_index=True)
    extra = [
        {"timestamp": datetime(2026, 12, 31, 10, 49) + timedelta(minutes=i), "symbol": "IGN1M",
         "timeframe": "1m", "open": 101.95, "high": 102.00, "low": 101.85, "close": 101.95,
         "volume": 4000}
        for i in range(30)
    ]
    df_cum_ext = pd.concat([df_cum, pd.DataFrame(extra)], ignore_index=True)
    daily = _make_daily_bars()
    trades = run_cli("cum_default", df_cum_ext, [], daily=daily)
    assert tracks(trades) == ["ignition_1m_cum_close"]
    assert trades.iloc[0]["entry_price"] == pytest.approx(101.80)

    trades = run_cli("cum_optout", df_cum_ext, ["--no-1m-ignition-cum"], daily=daily)
    assert "ignition_1m_cum_close" not in tracks(trades)
