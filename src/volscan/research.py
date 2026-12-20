from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .backtest import run_backtest
from .config import StrategyConfig


def _split_half_stats(trades: pd.DataFrame) -> dict:
    if len(trades) == 0:
        return {"nov_trades": 0, "nov_wr": 0.0, "nov_pf": 0.0, "dec_trades": 0, "dec_wr": 0.0, "dec_pf": 0.0}
    ts = pd.to_datetime(trades["entry_time"])
    nov = trades[ts.dt.month == 11]
    dec = trades[ts.dt.month == 12]

    def _sub(df: pd.DataFrame) -> tuple[int, float, float]:
        if len(df) == 0:
            return 0, 0.0, 0.0
        wr = float((df["net_return"] > 0).mean())
        w = float(df.loc[df["net_return"] > 0, "net_return"].sum())
        l = float(-df.loc[df["net_return"] < 0, "net_return"].sum())
        pf = round(w / l, 2) if l > 0 else (99.0 if w > 0 else 0.0)
        return int(len(df)), round(wr * 100, 1), pf

    n_n, n_wr, n_pf = _sub(nov)
    d_n, d_wr, d_pf = _sub(dec)
    return {
        "nov_trades": n_n,
        "nov_wr": n_wr,
        "nov_pf": n_pf,
        "dec_trades": d_n,
        "dec_wr": d_wr,
        "dec_pf": d_pf,
    }


def _eval_variant(bars: pd.DataFrame, name: str, cfg: StrategyConfig) -> dict:
    trades, m = run_backtest(bars, cfg)
    sig = trades[trades["symbol"] == "SIGACHI"] if len(trades) else trades
    sig_ret = round(float(sig["net_return"].sum()) * 100, 2) if len(sig) else None
    sig_cnt = int(len(sig))
    row = {
        "name": name,
        "trades": int(m["trades"]),
        "win_rate_pct": round(float(m["win_rate"]) * 100, 2),
        "tp1_hit_pct": round(float(m["tp1_hit_rate"]) * 100, 2),
        "dir_acc_pct": round(float(m["directional_accuracy"]) * 100, 2),
        "profit_factor": None if m["profit_factor"] is None else round(float(m["profit_factor"]), 2),
        "payoff_ratio": None if m["payoff_ratio"] is None else round(float(m["payoff_ratio"]), 2),
        "expectancy_r": round(float(m["expectancy_r"]), 3),
        "avg_net_pct": round(float(m["avg_net_return"]) * 100, 2),
        "total_net_pct": round(float(m["total_net_return"]) * 100, 2),
        "total_gross_pct": round(float(m["total_gross_return"]) * 100, 2),
        "max_dd_pct": round(float(m["max_drawdown"]) * 100, 2),
        "capture_eff_pct": round(float(m["capture_efficiency"]) * 100, 1),
        "avg_win_pct": round(float(m["avg_win_return"]) * 100, 2),
        "avg_loss_pct": round(float(m["avg_loss_return"]) * 100, 2),
        "stop_exits": int(m["stop_exits"]),
        "be_exits": int(m["be_stop_exits"]),
        "trail_exits": int(m["ema9_trail_exits"]),
        "eod_exits": int(m["eod_exits"]),
        "sigachi_trades": sig_cnt,
        "sigachi_net_pct": sig_ret,
    }
    row.update(_split_half_stats(trades))
    return row


def run_research_sweep(bars: pd.DataFrame, out_json: str | Path) -> dict:
    """Systematically benchmark Entry, SL/Breakeven, Trailing/Targets, and Joint Accuracy Champions."""

    base = StrategyConfig()

    # Pre-filter to symbols that trigger at least 1 loose candidate signal (keeps sweep under 30s on 2,374 NSE stocks).
    loose = replace(
        base,
        rvol_threshold=10.0,
        max_prior_vol_ratio=0.75,
        breakout_buffer_pct=0.010,
        min_turnover=2_500_000.0,
    )
    loose_trades, _ = run_backtest(bars, loose)
    cand_syms = set(loose_trades["symbol"].astype(str).unique().tolist()) | {"SIGACHI"}
    sym_col = bars["symbol"].astype(str).str.upper().str.strip()
    sub_bars = bars.loc[sym_col.isin(cand_syms)].copy()

    # 1. Best Entry Point & Accuracy Filters
    entry_variants: list[tuple[str, StrategyConfig]] = [
        ("baseline_close", base),
        ("entry_confirm_high", replace(base, entry_mode="confirm_high")),
        ("entry_pullback_mid", replace(base, entry_mode="pullback_mid")),
        ("skip_lunch_1230_1330", replace(base, skip_lunch_window=True)),
        ("window_1000_1230", replace(base, entry_end_time="12:30")),
        ("max_vwap_ext_3.5pct", replace(base, max_vwap_ext_pct=0.035)),
        ("max_vwap_ext_3.0pct", replace(base, max_vwap_ext_pct=0.030)),
        ("min_turnover_50L", replace(base, min_turnover=5_000_000.0)),
        ("min_turnover_1Cr", replace(base, min_turnover=10_000_000.0)),
        ("min_price_50", replace(base, min_close=50.0)),
        ("min_price_100", replace(base, min_close=100.0)),
        ("rvol_20x_sma50", replace(base, rvol_threshold=20.0)),
        ("rvol_10x_sma50", replace(base, rvol_threshold=10.0)),
        ("rvol_5x_chartink_sma50", replace(base, volume_baseline_mode="sma_inclusive", rvol_threshold=5.0)),
        ("dry_0.55", replace(base, max_prior_vol_ratio=0.55)),
        ("dry_0.75", replace(base, max_prior_vol_ratio=0.75)),
        ("confirm_high+skip_lunch", replace(base, entry_mode="confirm_high", skip_lunch_window=True)),
        ("confirm_high+vwap3.5+skip_lunch", replace(base, entry_mode="confirm_high", skip_lunch_window=True, max_vwap_ext_pct=0.035)),
    ]

    # 2. Best Stop Loss & Breakeven Protection
    sl_variants: list[tuple[str, StrategyConfig]] = [
        ("sl_candle_low_0.02pct", base),
        ("sl_candle_low_0.15pct", replace(base, sl_buffer_pct=0.0015)),
        ("sl_candle_low_0.30pct", replace(base, sl_buffer_pct=0.0030)),
        ("sl_candle_mid", replace(base, sl_mode="candle_mid")),
        ("sl_ema9", replace(base, sl_mode="ema9")),
        ("sl_low+be_at_0.5R", replace(base, be_trigger_r=0.5)),
        ("sl_low+be_at_0.75R", replace(base, be_trigger_r=0.75)),
        ("sl_low+be_at_1.0R", replace(base, be_trigger_r=1.0)),
        ("sl_low+be_at_1.5R", replace(base, be_trigger_r=1.5)),
        ("sl_mid+be_at_1.0R", replace(base, sl_mode="candle_mid", be_trigger_r=1.0)),
        ("sl_ema9+be_at_1.0R", replace(base, sl_mode="ema9", be_trigger_r=1.0)),
    ]

    # 3. Best Trailing & Target Mix (Capture Max Move)
    trail_variants: list[tuple[str, StrategyConfig]] = [
        ("trail_ema9_after_tp1_50pct", base),
        ("trail_ema9_100pct_runner", replace(base, tp1_partial_pct=0.0)),
        ("trail_ema9_30pct_tp1", replace(base, tp1_partial_pct=0.3)),
        ("trail_ema9_fixed_tp1_1.5R", replace(base, tp1_rr=1.5, tp1_partial_pct=1.0)),
        ("trail_ema9_fixed_tp1_2.0R", replace(base, tp1_rr=2.0, tp1_partial_pct=1.0)),
        ("trail_ema9_tp1_1.5R_50pct", replace(base, tp1_rr=1.5, tp1_partial_pct=0.5)),
        ("trail_ema9_tp1_2.5R_50pct", replace(base, tp1_rr=2.5, tp1_partial_pct=0.5)),
        ("trail_ema9_from_bar1_0pct", replace(base, trail_trigger_r=0.0, tp1_partial_pct=0.0)),
        ("trail_ema9_from_bar1_50pct", replace(base, trail_trigger_r=0.0, tp1_partial_pct=0.5)),
        ("trail_ema9_after_0.75R_0pct", replace(base, trail_trigger_r=0.75, tp1_partial_pct=0.0)),
        ("trail_ema9_after_1.0R_0pct", replace(base, trail_trigger_r=1.0, tp1_partial_pct=0.0)),
        ("trail_ema9_after_1.0R_50pct", replace(base, trail_trigger_r=1.0, tp1_partial_pct=0.5)),
        ("trail_ema5_after_tp1_0pct", replace(base, trail_ema_period=5, tp1_partial_pct=0.0)),
        ("trail_ema15_from_bar1_0pct", replace(base, trail_ema_period=15, trail_trigger_r=0.0, tp1_partial_pct=0.0)),
        ("trail_ema15_after_1.0R_0pct", replace(base, trail_ema_period=15, trail_trigger_r=1.0, tp1_partial_pct=0.0)),
        ("trail_ema15_after_tp1_0pct", replace(base, trail_ema_period=15, tp1_partial_pct=0.0)),
        ("trail_ema20_from_bar1_0pct", replace(base, trail_ema_period=20, trail_trigger_r=0.0, tp1_partial_pct=0.0)),
        ("trail_ema20_after_1.0R_0pct", replace(base, trail_ema_period=20, trail_trigger_r=1.0, tp1_partial_pct=0.0)),
    ]

    # 4. Joint Accuracy-First & Max-Move Candidates
    joint_variants: list[tuple[str, StrategyConfig]] = [
        ("J1_skipLunch+vwap3.5+be1R+ema9_from_bar1", replace(base, skip_lunch_window=True, max_vwap_ext_pct=0.035, be_trigger_r=1.0, trail_trigger_r=0.0, tp1_partial_pct=0.0)),
        ("J2_skipLunch+vwap3.5+be0.75R+ema9_from1R", replace(base, skip_lunch_window=True, max_vwap_ext_pct=0.035, be_trigger_r=0.75, trail_trigger_r=1.0, tp1_partial_pct=0.0)),
        ("J3_skipLunch+vwap3.5+be1R+ema15_from0R", replace(base, skip_lunch_window=True, max_vwap_ext_pct=0.035, be_trigger_r=1.0, trail_ema_period=15, trail_trigger_r=0.0, tp1_partial_pct=0.0)),
        ("J4_skipLunch+vwap3.5+be1R+ema9_tp1.5_50p", replace(base, skip_lunch_window=True, max_vwap_ext_pct=0.035, be_trigger_r=1.0, tp1_rr=1.5, tp1_partial_pct=0.5)),
        ("J5_skipLunch+vwap3.5+slMid+be1R+ema9_0p", replace(base, skip_lunch_window=True, max_vwap_ext_pct=0.035, sl_mode="candle_mid", be_trigger_r=1.0, tp1_partial_pct=0.0)),
        ("J6_skipLunch+vwap3.5+slEma9+be1R+ema9_0p", replace(base, skip_lunch_window=True, max_vwap_ext_pct=0.035, sl_mode="ema9", be_trigger_r=1.0, tp1_partial_pct=0.0)),
        ("J7_confirmHi+skipLunch+vwap3.5+be1R+ema9_0p", replace(base, entry_mode="confirm_high", skip_lunch_window=True, max_vwap_ext_pct=0.035, be_trigger_r=1.0, tp1_partial_pct=0.0)),
        ("J8_confirmHi+skipLunch+vwap3.5+be1R+ema15_0R", replace(base, entry_mode="confirm_high", skip_lunch_window=True, max_vwap_ext_pct=0.035, be_trigger_r=1.0, trail_ema_period=15, trail_trigger_r=0.0, tp1_partial_pct=0.0)),
        ("J9_confirmHi+skipLunch+vwap3.5+be0.75R+tp1.5_50p", replace(base, entry_mode="confirm_high", skip_lunch_window=True, max_vwap_ext_pct=0.035, be_trigger_r=0.75, tp1_rr=1.5, tp1_partial_pct=0.5)),
        ("J10_win10_1230+vwap3.5+be1R+ema9_0p", replace(base, entry_end_time="12:30", max_vwap_ext_pct=0.035, be_trigger_r=1.0, tp1_partial_pct=0.0)),
        ("J11_skipLunch+vwap3.5+turn50L+be1R+ema9_0p", replace(base, skip_lunch_window=True, max_vwap_ext_pct=0.035, min_turnover=5_000_000.0, be_trigger_r=1.0, tp1_partial_pct=0.0)),
        ("J12_confirmHi+skipLunch+turn50L+be1R+ema9_0p", replace(base, entry_mode="confirm_high", skip_lunch_window=True, min_turnover=5_000_000.0, be_trigger_r=1.0, tp1_partial_pct=0.0)),
    ]

    results = {
        "candidate_symbols": len(cand_syms),
        "entry_experiments": [_eval_variant(sub_bars, n, c) for n, c in entry_variants],
        "sl_experiments": [_eval_variant(sub_bars, n, c) for n, c in sl_variants],
        "trailing_experiments": [_eval_variant(sub_bars, n, c) for n, c in trail_variants],
        "joint_experiments": [_eval_variant(sub_bars, n, c) for n, c in joint_variants],
    }

    out = Path(out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


REF_CASES = [
    ("AVTNPL", "2026-12-17", "10:15", "12:15", "10:30"),
    ("SURAKSHA", "2026-12-17", "11:50", "14:00", "12:05"),
    ("CENTENKA", "2026-12-17", "10:30", "11:05", "10:45"),
    ("PARAGMILK", "2026-12-18", "10:45", "11:30", "11:00"),
    ("SPMLINFRA", "2026-12-18", "11:55", "12:25", "12:10"),
    ("SIGACHI", "2026-12-18", "14:10", "14:35", "14:20"),
]


def _extract_reference_anatomy(precomputed_groups: list[tuple[str, str, pd.DataFrame]]) -> dict:
    by_sym = {sym: grp for sym, _, grp in precomputed_groups}
    anatomy: dict[str, list[dict]] = {}
    for sym, date_str, t_start, t_end, _ in REF_CASES:
        g = by_sym.get(sym)
        if g is None:
            anatomy[sym] = []
            continue
        sub = g[
            (g["session"].astype(str) == date_str)
            & (g["clock_slot"] >= t_start)
            & (g["clock_slot"] <= t_end)
        ]
        rows = []
        for _, r in sub.iterrows():
            prh = r["prior_range_high"]
            psh = r["prior_session_high"]
            vw = r["vwap"]
            c = float(r["close"])
            rows.append(
                {
                    "time": str(r["clock_slot"]),
                    "open": round(float(r["open"]), 2),
                    "high": round(float(r["high"]), 2),
                    "low": round(float(r["low"]), 2),
                    "close": round(c, 2),
                    "volume": int(r["volume"]),
                    "turn_L": round(float(r["turnover"]) / 1e5, 2),
                    "rvol": None if pd.isna(r["rvol"]) else round(float(r["rvol"]), 2),
                    "local_rvol": None if pd.isna(r["local_rvol"]) else round(float(r["local_rvol"]), 2),
                    "body_pct": round(float(r["body_pct"]) * 100, 2),
                    "close_pos": None if pd.isna(r["close_pos"]) else round(float(r["close_pos"]), 2),
                    "risk_pct": round(float(r["candle_risk_pct"]) * 100, 2),
                    "atr_mult": None if pd.isna(r["atr_mult"]) else round(float(r["atr_mult"]), 2),
                    "coil_pct": None if pd.isna(r["coil_spread_pct"]) else round(float(r["coil_spread_pct"]) * 100, 2),
                    "prange_pct": None if pd.isna(r["prior_range_pct"]) else round(float(r["prior_range_pct"]) * 100, 2),
                    "brk_pct": None if pd.isna(prh) else round((c - float(prh)) / float(prh) * 100, 2),
                    "dayhi_pct": None if pd.isna(psh) else round((c - float(psh)) / float(psh) * 100, 2),
                    "vwap_ext": None if pd.isna(vw) else round((c - float(vw)) / float(vw) * 100, 2),
                    "dry": None if pd.isna(r["prior_vol_dry_ratio"]) else round(float(r["prior_vol_dry_ratio"]), 2),
                    "above3": bool(r["above_all3"]),
                    "first3": bool(r["first_cross_all3"]),
                    "ema_ok": bool(r["ema_trend_ok"]),
                }
            )
        anatomy[sym] = rows
    return anatomy


def _eval_fc_variant(
    bars: pd.DataFrame,
    precomputed_groups: list[tuple[str, str, pd.DataFrame]],
    name: str,
    cfg: StrategyConfig,
) -> dict:
    trades, m = run_backtest(bars, cfg, precomputed_groups=precomputed_groups)
    ref_hits: dict[str, dict | None] = {}
    on_time = 0
    for sym, date_str, _, _, target_hm in REF_CASES:
        hit = None
        if len(trades):
            sub = trades[(trades["symbol"] == sym) & (trades["session"].astype(str) == date_str)]
            if len(sub):
                tr = sub.iloc[0]
                sig_hm = pd.to_datetime(tr["signal_time"]).strftime("%H:%M")
                ent_hm = pd.to_datetime(tr["entry_time"]).strftime("%H:%M")
                hit = {
                    "sig": sig_hm,
                    "ent": ent_hm,
                    "px": round(float(tr["entry_price"]), 2),
                    "net": round(float(tr["net_return"]) * 100, 2),
                    "reason": str(tr["exit_reason"]),
                }
                # On-time = signal fires within +/- 5 minutes of user's annotated first-cross candle
                t_min = int(target_hm[:2]) * 60 + int(target_hm[3:])
                s_min = int(sig_hm[:2]) * 60 + int(sig_hm[3:])
                if abs(s_min - t_min) <= 5:
                    on_time += 1
        ref_hits[sym] = hit

    row = {
        "name": name,
        "trades": int(m["trades"]),
        "win_rate_pct": round(float(m["win_rate"]) * 100, 2),
        "tp1_hit_pct": round(float(m["tp1_hit_rate"]) * 100, 2),
        "dir_acc_pct": round(float(m["directional_accuracy"]) * 100, 2),
        "profit_factor": None if m["profit_factor"] is None else round(float(m["profit_factor"]), 2),
        "payoff_ratio": None if m["payoff_ratio"] is None else round(float(m["payoff_ratio"]), 2),
        "expectancy_r": round(float(m["expectancy_r"]), 3),
        "total_net_pct": round(float(m["total_net_return"]) * 100, 2),
        "max_dd_pct": round(float(m["max_drawdown"]) * 100, 2),
        "capture_eff_pct": round(float(m["capture_efficiency"]) * 100, 1),
        "stop_exits": int(m["stop_exits"]),
        "be_exits": int(m["be_stop_exits"]),
        "trail_exits": int(m["ema9_trail_exits"]),
        "eod_exits": int(m["eod_exits"]),
        "ref_caught": sum(1 for v in ref_hits.values() if v is not None),
        "ref_on_time": on_time,
        "ref_hits": ref_hits,
    }
    row.update(_split_half_stats(trades))
    return row


def run_first_cross_study(bars: pd.DataFrame, out_json: str | Path) -> dict:
    """Diagnose the 6 late-entry reference stocks and sweep First-Cross (EMA9+EMA15+VWAP) entry rules."""

    from .indicators import add_features

    base_current = StrategyConfig()
    tf_series = bars["timeframe"].astype(str) if "timeframe" in bars.columns else pd.Series("5m", index=bars.index)
    sym_series = bars["symbol"].astype(str).str.upper().str.strip()
    precomputed: list[tuple[str, str, pd.DataFrame]] = []
    for (sym, tf), raw_group in bars.groupby([sym_series, tf_series], sort=False):
        if len(raw_group) < 2:
            continue
        g = add_features(raw_group, base_current)
        if len(g) >= 2:
            precomputed.append((str(sym), str(tf), g))

    anatomy = _extract_reference_anatomy(precomputed)

    # First-cross baseline template: require FIRST candle crossing above EMA9, EMA15, and VWAP,
    # keeping current SL/BE/EMA9-trail mechanics fixed while optimizing the ENTRY logic!
    fc_base = replace(
        base_current,
        require_first_cross_all3=True,
        require_ema_trend=False,            # At the very first cross, EMA9 may still be crossing EMA20
        require_session_high_break=False,   # First cross often precedes or equals Day High break
        require_breakout=False,             # Sweep breakout on/off systematically
        breakout_buffer_pct=0.0,
        rvol_threshold=5.0,
        max_prior_vol_ratio=0.75,
        min_volume=10_000.0,
        min_turnover=1_000_000.0,
        min_body_pct=0.004,
        min_close_pos=0.65,
        min_risk_pct=0.004,
        max_risk_pct=0.035,
        min_atr_mult=1.5,
        max_vwap_ext_pct=0.025,
        skip_lunch_window=True,
        entry_mode="close",                 # Enter right on the first-cross candle (also sweep confirm_high!)
    )

    variants: list[tuple[str, StrategyConfig]] = [
        # 0. Current Champion (late entry reference)
        ("00_CURRENT_CHAMPION_LATE", base_current),

        # A. First-Cross + RVOL Threshold Sweep (close entry vs confirm_high)
        ("A01_fc_rvol3_close", replace(fc_base, rvol_threshold=3.0)),
        ("A02_fc_rvol4_close", replace(fc_base, rvol_threshold=4.0)),
        ("A03_fc_rvol5_close", replace(fc_base, rvol_threshold=5.0)),
        ("A04_fc_rvol6_close", replace(fc_base, rvol_threshold=6.0)),
        ("A05_fc_rvol8_close", replace(fc_base, rvol_threshold=8.0)),
        ("A06_fc_rvol10_close", replace(fc_base, rvol_threshold=10.0)),
        ("A07_fc_rvol15_close", replace(fc_base, rvol_threshold=15.0)),
        ("A08_fc_rvol5_confirmHi", replace(fc_base, rvol_threshold=5.0, entry_mode="confirm_high")),
        ("A09_fc_rvol6_confirmHi", replace(fc_base, rvol_threshold=6.0, entry_mode="confirm_high")),
        ("A10_fc_rvol8_confirmHi", replace(fc_base, rvol_threshold=8.0, entry_mode="confirm_high")),
        ("A11_fc_rvol10_confirmHi", replace(fc_base, rvol_threshold=10.0, entry_mode="confirm_high")),
        ("A12_fc_rvol15_confirmHi", replace(fc_base, rvol_threshold=15.0, entry_mode="confirm_high")),

        # B. Tight Coil & Consolidation Compression Filters (matching all 6 flat-coil screenshots!)
        ("B01_fc_rvol5_coil0.5", replace(fc_base, max_coil_spread_pct=0.005)),
        ("B02_fc_rvol5_coil0.8", replace(fc_base, max_coil_spread_pct=0.008)),
        ("B03_fc_rvol5_coil1.0", replace(fc_base, max_coil_spread_pct=0.010)),
        ("B04_fc_rvol5_prange1.5", replace(fc_base, max_prior_range_pct=0.015)),
        ("B05_fc_rvol5_prange2.0", replace(fc_base, max_prior_range_pct=0.020)),
        ("B06_fc_rvol5_coil0.6+prange2.0", replace(fc_base, max_coil_spread_pct=0.006, max_prior_range_pct=0.020)),
        ("B07_fc_rvol5_coil0.8+prange2.0_confHi", replace(fc_base, max_coil_spread_pct=0.008, max_prior_range_pct=0.020, entry_mode="confirm_high")),
        ("B08_fc_rvol4_coil0.5+prange1.5_confHi", replace(fc_base, rvol_threshold=4.0, max_coil_spread_pct=0.005, max_prior_range_pct=0.015, entry_mode="confirm_high")),
        ("B09_fc_rvol6_coil0.8+localRvol4", replace(fc_base, rvol_threshold=6.0, max_coil_spread_pct=0.008, min_local_rvol=4.0)),
        ("B10_fc_rvol6_coil0.8+localRvol5_confHi", replace(fc_base, rvol_threshold=6.0, max_coil_spread_pct=0.008, min_local_rvol=5.0, entry_mode="confirm_high")),

        # C. Breakout & Day-High Structure on First Cross
        ("C01_fc_rvol5_brk12_0pct", replace(fc_base, require_breakout=True, breakout_buffer_pct=0.0)),
        ("C02_fc_rvol5_brk12_0.3pct", replace(fc_base, require_breakout=True, breakout_buffer_pct=0.003)),
        ("C03_fc_rvol5_brk12_0pct_confHi", replace(fc_base, require_breakout=True, breakout_buffer_pct=0.0, entry_mode="confirm_high")),
        ("C04_fc_rvol8_brk12_0pct", replace(fc_base, rvol_threshold=8.0, require_breakout=True, breakout_buffer_pct=0.0)),
        ("C05_fc_rvol8_brk12_0pct_confHi", replace(fc_base, rvol_threshold=8.0, require_breakout=True, breakout_buffer_pct=0.0, entry_mode="confirm_high")),
        ("C06_fc_rvol10_brk12_0pct_confHi", replace(fc_base, rvol_threshold=10.0, require_breakout=True, breakout_buffer_pct=0.0, entry_mode="confirm_high")),
        ("C07_fc_rvol5_dayHi_0pct", replace(fc_base, require_session_high_break=True, breakout_buffer_pct=0.0)),
        ("C08_fc_rvol5_dayHi_0pct_confHi", replace(fc_base, require_session_high_break=True, breakout_buffer_pct=0.0, entry_mode="confirm_high")),
        ("C09_fc_rvol8_dayHi_0pct_confHi", replace(fc_base, rvol_threshold=8.0, require_session_high_break=True, breakout_buffer_pct=0.0, entry_mode="confirm_high")),
        ("C10_fc_rvol10_dayHi_0.3pct_confHi", replace(fc_base, rvol_threshold=10.0, require_session_high_break=True, breakout_buffer_pct=0.003, entry_mode="confirm_high")),

        # D. Candle Ignition Quality, Dry Prior Days & Liquidity
        ("D01_fc_rvol5_dry0.65_brk0", replace(fc_base, max_prior_vol_ratio=0.65, require_breakout=True)),
        ("D02_fc_rvol5_dryNone_brk0", replace(fc_base, max_prior_vol_ratio=None, require_breakout=True)),
        ("D03_fc_rvol8_dry0.65_brk0_turn25L", replace(fc_base, rvol_threshold=8.0, max_prior_vol_ratio=0.65, require_breakout=True, min_turnover=2_500_000.0)),
        ("D04_fc_rvol8_dry0.65_brk0_turn25L_confHi", replace(fc_base, rvol_threshold=8.0, max_prior_vol_ratio=0.65, require_breakout=True, min_turnover=2_500_000.0, entry_mode="confirm_high")),
        ("D05_fc_rvol6_body0.8_atr2_brk0", replace(fc_base, rvol_threshold=6.0, min_body_pct=0.008, min_atr_mult=2.0, require_breakout=True)),
        ("D06_fc_rvol6_body0.8_atr2_brk0_confHi", replace(fc_base, rvol_threshold=6.0, min_body_pct=0.008, min_atr_mult=2.0, require_breakout=True, entry_mode="confirm_high")),
        ("D07_fc_rvol8_body1.0_atr2_brk0_confHi", replace(fc_base, rvol_threshold=8.0, min_body_pct=0.010, min_atr_mult=2.0, require_breakout=True, entry_mode="confirm_high")),
        ("D08_fc_rvol5_vwap1.5_coil0.6_brk0", replace(fc_base, max_vwap_ext_pct=0.015, max_coil_spread_pct=0.006, require_breakout=True)),
        ("D09_fc_rvol5_vwap1.5_coil0.6_brk0_confHi", replace(fc_base, max_vwap_ext_pct=0.015, max_coil_spread_pct=0.006, require_breakout=True, entry_mode="confirm_high")),
        ("D10_fc_rvol6_coil0.8_dry0.65_brk0_confHi", replace(fc_base, rvol_threshold=6.0, max_coil_spread_pct=0.008, max_prior_vol_ratio=0.65, require_breakout=True, entry_mode="confirm_high")),

        # E. Joint Precision First-Cross Champions (High Accuracy + On-Time Entry)
        ("E01_fc_rvol8_coil0.8_dry0.65_brk0_close", replace(fc_base, rvol_threshold=8.0, max_coil_spread_pct=0.008, max_prior_vol_ratio=0.65, require_breakout=True, min_body_pct=0.005, min_atr_mult=1.8, entry_mode="close")),
        ("E02_fc_rvol8_coil0.8_dry0.65_brk0_confHi", replace(fc_base, rvol_threshold=8.0, max_coil_spread_pct=0.008, max_prior_vol_ratio=0.65, require_breakout=True, min_body_pct=0.005, min_atr_mult=1.8, entry_mode="confirm_high")),
        ("E03_fc_rvol10_coil1.0_dry0.65_brk0_close", replace(fc_base, rvol_threshold=10.0, max_coil_spread_pct=0.010, max_prior_vol_ratio=0.65, require_breakout=True, min_body_pct=0.006, min_atr_mult=2.0, entry_mode="close")),
        ("E04_fc_rvol10_coil1.0_dry0.65_brk0_confHi", replace(fc_base, rvol_threshold=10.0, max_coil_spread_pct=0.010, max_prior_vol_ratio=0.65, require_breakout=True, min_body_pct=0.006, min_atr_mult=2.0, entry_mode="confirm_high")),
        ("E05_fc_rvol6_coil0.6_dry0.65_dayHi0_close", replace(fc_base, rvol_threshold=6.0, max_coil_spread_pct=0.006, max_prior_vol_ratio=0.65, require_session_high_break=True, min_body_pct=0.005, min_atr_mult=1.5, entry_mode="close")),
        ("E06_fc_rvol6_coil0.6_dry0.65_dayHi0_confHi", replace(fc_base, rvol_threshold=6.0, max_coil_spread_pct=0.006, max_prior_vol_ratio=0.65, require_session_high_break=True, min_body_pct=0.005, min_atr_mult=1.5, entry_mode="confirm_high")),
        ("E07_fc_rvol8_coil0.8_dry0.65_dayHi0_close", replace(fc_base, rvol_threshold=8.0, max_coil_spread_pct=0.008, max_prior_vol_ratio=0.65, require_session_high_break=True, min_body_pct=0.006, min_atr_mult=1.8, entry_mode="close")),
        ("E08_fc_rvol8_coil0.8_dry0.65_dayHi0_confHi", replace(fc_base, rvol_threshold=8.0, max_coil_spread_pct=0.008, max_prior_vol_ratio=0.65, require_session_high_break=True, min_body_pct=0.006, min_atr_mult=1.8, entry_mode="confirm_high")),
        ("E09_fc_rvol5_coil0.5_prange1.5_dry0.65_close", replace(fc_base, rvol_threshold=5.0, max_coil_spread_pct=0.005, max_prior_range_pct=0.015, max_prior_vol_ratio=0.65, require_breakout=False, min_body_pct=0.004, min_atr_mult=1.5, entry_mode="close")),
        ("E10_fc_rvol5_coil0.5_prange1.5_dry0.65_confHi", replace(fc_base, rvol_threshold=5.0, max_coil_spread_pct=0.005, max_prior_range_pct=0.015, max_prior_vol_ratio=0.65, require_breakout=False, min_body_pct=0.004, min_atr_mult=1.5, entry_mode="confirm_high")),
        ("E11_fc_rvol6_coil0.6_prange2.0_dry0.65_brk0_confHi", replace(fc_base, rvol_threshold=6.0, max_coil_spread_pct=0.006, max_prior_range_pct=0.020, max_prior_vol_ratio=0.65, require_breakout=True, min_body_pct=0.005, min_atr_mult=1.5, entry_mode="confirm_high")),
        ("E12_fc_rvol10_dry0.65_dayHi0.5_turn25L_close", replace(fc_base, rvol_threshold=10.0, max_prior_vol_ratio=0.65, require_session_high_break=True, breakout_buffer_pct=0.005, min_turnover=2_500_000.0, min_body_pct=0.008, min_atr_mult=2.0, entry_mode="close")),
    ]

    results = {
        "total_symbols": len(precomputed),
        "reference_anatomy": anatomy,
        "experiments": [_eval_fc_variant(bars, precomputed, n, c) for n, c in variants],
    }

    out = Path(out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results

