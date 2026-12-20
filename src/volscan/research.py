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


def _forensic_bucket(df: pd.DataFrame, col: str, bins: list[tuple[str, pd.Series]]) -> list[dict]:
    out = []
    for label, mask in bins:
        g = df[mask]
        n = int(len(g))
        if n == 0:
            continue
        wr = float((g["net_return"] > 0).mean()) * 100.0
        tp1 = float(g["tp1_hit"].mean()) * 100.0
        gw = float(g.loc[g["net_return"] > 0, "net_return"].sum())
        gl = float(-g.loc[g["net_return"] < 0, "net_return"].sum())
        pf = round(gw / gl, 2) if gl > 0 else (99.0 if gw > 0 else 0.0)
        out.append(
            {
                "bucket": label,
                "n": n,
                "wr_pct": round(wr, 1),
                "tp1_pct": round(tp1, 1),
                "pf": pf,
                "tot_net_pct": round(float(g["net_return"].sum()) * 100.0, 1),
                "avg_mfe_r": round(float(g["mfe_r"].mean()), 2),
                "shakeout_pct": round(float(g["stopped_then_tp1"].mean()) * 100.0, 1),
            }
        )
    return out


def _run_forensic_fc_audit(
    bars: pd.DataFrame,
    precomputed: list[tuple[str, str, pd.DataFrame]],
    audit_cfg: StrategyConfig,
) -> dict:
    trades, m = run_backtest(bars, audit_cfg, precomputed_groups=precomputed)
    if len(trades) == 0:
        return {"trades": 0, "factors": {}}

    # Join each executed trade back to its exact signal-bar features (strictly no lookahead)
    feat_rows = []
    by_sym = {sym: grp for sym, _, grp in precomputed}
    for _, tr in trades.iterrows():
        g = by_sym.get(str(tr["symbol"]))
        if g is None:
            continue
        sig_ts = pd.Timestamp(tr["signal_time"])
        match = g[g["timestamp"] == sig_ts]
        if len(match) == 0:
            continue
        r = match.iloc[0]
        c = float(r["close"])
        psh = float(r["prior_session_high"]) if pd.notna(r["prior_session_high"]) else float("nan")
        feat_rows.append(
            {
                "net_return": float(tr["net_return"]),
                "tp1_hit": bool(tr["tp1_hit"]),
                "mfe_r": float(tr["mfe_r"]),
                "stopped_then_tp1": bool(tr["stopped_then_tp1"]),
                "exit_reason": str(tr["exit_reason"]),
                "entry_price": float(tr["entry_price"]),
                "risk_pct": float(tr["risk_pct"]) * 100.0,
                "hour": sig_ts.strftime("%H:%M"),
                "bars_below": int(r["bars_below_all3"]),
                "first_of_day": bool(r["is_first_cross_of_day"]),
                "day_chg": float(r["prior_day_chg_pct"]) * 100.0 if pd.notna(r["prior_day_chg_pct"]) else float("nan"),
                "vwap_slope": float(r["vwap_slope_pct"]) * 100.0 if pd.notna(r["vwap_slope_pct"]) else float("nan"),
                "coil_pct": float(r["coil_spread_pct"]) * 100.0 if pd.notna(r["coil_spread_pct"]) else float("nan"),
                "prange_pct": float(r["prior_range_pct"]) * 100.0 if pd.notna(r["prior_range_pct"]) else float("nan"),
                "rvol": float(r["rvol"]) if pd.notna(r["rvol"]) else float("nan"),
                "local_rvol": float(r["local_rvol"]) if pd.notna(r["local_rvol"]) else float("nan"),
                "atr_mult": float(r["atr_mult"]) if pd.notna(r["atr_mult"]) else float("nan"),
                "body_pct": float(r["body_pct"]) * 100.0,
                "turn_L": float(r["turnover"]) / 1e5,
                "dayhi_pct": ((c - psh) / psh * 100.0) if (psh == psh and psh > 0) else float("nan"),
                "dry": float(r["prior_vol_dry_ratio"]) if pd.notna(r["prior_vol_dry_ratio"]) else float("nan"),
                "ema_ok": bool(r["ema_trend_ok"]),
            }
        )
    df = pd.DataFrame(feat_rows)
    if len(df) == 0:
        return {"trades": 0, "factors": {}}

    factors = {
        "bars_below_all3": _forensic_bucket(df, "bars_below", [
            ("1 bar (dip)", df["bars_below"] == 1),
            ("2-4 bars", df["bars_below"].between(2, 4)),
            ("5-10 bars", df["bars_below"].between(5, 10)),
            ("11-20 bars", df["bars_below"].between(11, 20)),
            ("21+ bars (long base)", df["bars_below"] >= 21),
        ]),
        "first_cross_of_day": _forensic_bucket(df, "first_of_day", [
            ("1st cross of day", df["first_of_day"]),
            ("2nd+ cross of day", ~df["first_of_day"]),
        ]),
        "prior_day_open_chg": _forensic_bucket(df, "day_chg", [
            ("< -1.5% (down)", df["day_chg"] < -1.5),
            ("-1.5% to +1.0% (flat)", df["day_chg"].between(-1.5, 1.0)),
            ("+1.0% to +2.5%", df["day_chg"].between(1.0, 2.5)),
            ("> +2.5% (already up)", df["day_chg"] > 2.5),
        ]),
        "vwap_slope": _forensic_bucket(df, "vwap_slope", [
            ("Falling (<-0.2%)", df["vwap_slope"] < -0.2),
            ("Flat (-0.2%..+0.2%)", df["vwap_slope"].between(-0.2, 0.2)),
            ("Rising (>+0.2%)", df["vwap_slope"] > 0.2),
        ]),
        "day_high_dist": _forensic_bucket(df, "dayhi_pct", [
            ("<-1.5% below DHi", df["dayhi_pct"] < -1.5),
            ("-1.5%..-0.3% below", df["dayhi_pct"].between(-1.5, -0.3)),
            ("-0.3%..+0.5% at DHi", df["dayhi_pct"].between(-0.3, 0.5)),
            ("+0.5%..+1.5% above", df["dayhi_pct"].between(0.5, 1.5)),
            (">+1.5% above DHi", df["dayhi_pct"] > 1.5),
        ]),
        "coil_spread_pct": _forensic_bucket(df, "coil_pct", [
            ("<=0.3% ultra-tight", df["coil_pct"] <= 0.3),
            ("0.3-0.6% tight", (df["coil_pct"] > 0.3) & (df["coil_pct"] <= 0.6)),
            ("0.6-1.0% med", (df["coil_pct"] > 0.6) & (df["coil_pct"] <= 1.0)),
            (">1.0% wide", df["coil_pct"] > 1.0),
        ]),
        "rvol": _forensic_bucket(df, "rvol", [
            ("5-8x", df["rvol"].between(5, 8)),
            ("8-15x", (df["rvol"] > 8) & (df["rvol"] <= 15)),
            ("15-30x", (df["rvol"] > 15) & (df["rvol"] <= 30)),
            ("30x+", df["rvol"] > 30),
        ]),
        "local_rvol": _forensic_bucket(df, "local_rvol", [
            ("<8x", df["local_rvol"] < 8),
            ("8-15x", df["local_rvol"].between(8, 15)),
            ("15-25x", (df["local_rvol"] > 15) & (df["local_rvol"] <= 25)),
            ("25x+", df["local_rvol"] > 25),
        ]),
        "atr_mult": _forensic_bucket(df, "atr_mult", [
            ("1.5-2.5x", df["atr_mult"].between(1.5, 2.5)),
            ("2.5-4.0x", (df["atr_mult"] > 2.5) & (df["atr_mult"] <= 4.0)),
            ("4.0-7.0x", (df["atr_mult"] > 4.0) & (df["atr_mult"] <= 7.0)),
            ("7.0x+", df["atr_mult"] > 7.0),
        ]),
        "body_pct": _forensic_bucket(df, "body_pct", [
            ("0.5-1.0%", df["body_pct"].between(0.5, 1.0)),
            ("1.0-1.8%", (df["body_pct"] > 1.0) & (df["body_pct"] <= 1.8)),
            ("1.8-3.0%", (df["body_pct"] > 1.8) & (df["body_pct"] <= 3.0)),
            ("3.0%+", df["body_pct"] > 3.0),
        ]),
        "turnover_L": _forensic_bucket(df, "turn_L", [
            ("15-30L", df["turn_L"].between(15, 30)),
            ("30-100L", (df["turn_L"] > 30) & (df["turn_L"] <= 100)),
            ("100-300L", (df["turn_L"] > 100) & (df["turn_L"] <= 300)),
            ("300L+ (3Cr+)", df["turn_L"] > 300),
        ]),
        "prior_dry_ratio": _forensic_bucket(df, "dry", [
            ("<=0.45", df["dry"] <= 0.45),
            ("0.45-0.70", (df["dry"] > 0.45) & (df["dry"] <= 0.70)),
            ("0.70-1.00", (df["dry"] > 0.70) & (df["dry"] <= 1.00)),
            (">1.00 (active)", df["dry"] > 1.00),
        ]),
        "ema9_ge_ema20": _forensic_bucket(df, "ema_ok", [
            ("EMA9 >= EMA20", df["ema_ok"]),
            ("EMA9 < EMA20", ~df["ema_ok"]),
        ]),
        "entry_hour": _forensic_bucket(df, "hour", [
            ("10:00-11:00", (df["hour"] >= "10:00") & (df["hour"] < "11:00")),
            ("11:00-12:30", (df["hour"] >= "11:00") & (df["hour"] < "12:30")),
            ("12:30-13:30", (df["hour"] >= "12:30") & (df["hour"] < "13:30")),
            ("13:30-14:30", (df["hour"] >= "13:30") & (df["hour"] <= "14:30")),
        ]),
        "price_tier": _forensic_bucket(df, "entry_price", [
            ("10-50", df["entry_price"] < 50),
            ("50-150", (df["entry_price"] >= 50) & (df["entry_price"] < 150)),
            ("150-500", (df["entry_price"] >= 150) & (df["entry_price"] < 500)),
            ("500+", df["entry_price"] >= 500),
        ]),
        "exit_reason": _forensic_bucket(df, "exit_reason", [
            (r, df["exit_reason"] == r) for r in sorted(df["exit_reason"].unique())
        ]),
    }
    return {
        "trades": int(m["trades"]),
        "win_rate_pct": round(float(m["win_rate"]) * 100, 2),
        "pf": None if m["profit_factor"] is None else round(float(m["profit_factor"]), 2),
        "factors": factors,
    }


def _run_champ_freshness_audit(
    bars: pd.DataFrame,
    precomputed: list[tuple[str, str, pd.DataFrame]],
    cfg: StrategyConfig,
) -> dict:
    """Audit Champion v2 trades by bars_above_all3, low_above_cluster_pct, and risk_pct."""
    trades, m = run_backtest(bars, cfg, precomputed_groups=precomputed)
    if len(trades) == 0:
        return {"trades": 0, "factors": {}}
    feat_map = {(sym, tf): g for sym, tf, g in precomputed}
    rows = []
    for _, tr in trades.iterrows():
        g = feat_map.get((str(tr["symbol"]).upper(), str(tr["timeframe"])))
        if g is None:
            continue
        sig_ts = pd.Timestamp(tr["signal_time"])
        match = g.loc[g["timestamp"] == sig_ts]
        if len(match) == 0:
            continue
        r = match.iloc[0]
        rows.append(
            {
                "symbol": str(tr["symbol"]),
                "sig_time": sig_ts.strftime("%Y-%m-%d %H:%M"),
                "net_return": float(tr["net_return"]),
                "tp1_hit": bool(tr["tp1_hit"]),
                "mfe_r": float(tr["mfe_r"]),
                "stopped_then_tp1": bool(tr["stopped_then_tp1"]),
                "bars_above": int(r["bars_above_all3"]),
                "low_clust_pct": float(r["low_above_cluster_pct"]) * 100.0 if pd.notna(r["low_above_cluster_pct"]) else float("nan"),
                "risk_pct": float(tr["risk_pct"]) * 100.0,
                "coil_pct": float(r["coil_spread_pct"]) * 100.0 if pd.notna(r["coil_spread_pct"]) else float("nan"),
            }
        )
    df = pd.DataFrame(rows)
    if len(df) == 0:
        return {"trades": 0, "factors": {}}
    factors = {
        "bars_above_all3": _forensic_bucket(df, "bars_above", [
            ("1 bar (1st cross)", df["bars_above"] == 1),
            ("2 bars", df["bars_above"] == 2),
            ("3 bars", df["bars_above"] == 3),
            ("4-5 bars", df["bars_above"].between(4, 5)),
            ("6-10 bars", df["bars_above"].between(6, 10)),
            ("11+ bars (LATE)", df["bars_above"] >= 11),
        ]),
        "low_above_cluster_pct": _forensic_bucket(df, "low_clust_pct", [
            ("<=0.0% (crossed!)", df["low_clust_pct"] <= 0.0),
            ("0.0-0.5% (hugging)", (df["low_clust_pct"] > 0.0) & (df["low_clust_pct"] <= 0.5)),
            ("0.5-1.0% (near)", (df["low_clust_pct"] > 0.5) & (df["low_clust_pct"] <= 1.0)),
            (">1.0% (extended)", df["low_clust_pct"] > 1.0),
        ]),
        "risk_pct": _forensic_bucket(df, "risk_pct", [
            ("<=2.5%", df["risk_pct"] <= 2.5),
            ("2.5-3.2%", (df["risk_pct"] > 2.5) & (df["risk_pct"] <= 3.2)),
            ("3.2-4.0%", (df["risk_pct"] > 3.2) & (df["risk_pct"] <= 4.0)),
            (">4.0% (wide)", df["risk_pct"] > 4.0),
        ]),
    }
    return {
        "trades": int(m["trades"]),
        "win_rate_pct": round(float(m["win_rate"]) * 100, 2),
        "pf": None if m["profit_factor"] is None else round(float(m["profit_factor"]), 2),
        "factors": factors,
        "per_trade_freshness": rows,
    }


def run_first_cross_study(bars: pd.DataFrame, out_json: str | Path) -> dict:
    """Round 4: Champion Freshness Audit + 45 Full-NSE First-Cross & Cluster-Cross Variants."""

    from .indicators import add_features

    base_current = StrategyConfig()
    tf_series = bars["timeframe"].astype(str) if "timeframe" in bars.columns else pd.Series("5m", index=bars.index)
    sym_series = bars["symbol"].astype(str).str.upper().str.strip()
    precomputed: list[tuple[str, str, pd.DataFrame]] = []
    ref_syms = {s for s, _, _, _, _ in REF_CASES}
    for (sym, tf), raw_group in bars.groupby([sym_series, tf_series], sort=False):
        if len(raw_group) < 2:
            continue
        g = add_features(raw_group, base_current)
        if len(g) < 2:
            continue
        sym_s = str(sym)
        has_cand = bool(
            (
                g["above_all3"]
                & g["rvol"].ge(8.0)
                & g["turnover"].ge(2_500_000.0)
            ).any()
        )
        if has_cand or sym_s in ref_syms:
            precomputed.append((sym_s, str(tf), g))

    anatomy = _extract_reference_anatomy(precomputed)
    champ_audit = _run_champ_freshness_audit(bars, precomputed, base_current)

    # Strict K=1 base built from TRUE 4,419-trade Full-NSE Forensic Winners:
    # high turnover (>=1Cr/3Cr), super-dry base (<=0.45/0.65), big ATR expansion (>=5x/7x),
    # non-climax body (1.5-3.0%), non-climax RVOL (8-30x), DayHigh breakout (0%..+1.5%).
    k1 = replace(
        base_current,
        require_first_cross_all3=True,
        first_cross_max_bars=1,
        first_cross_min_below_bars=1,
        require_ema_trend=False,
        require_session_high_break=True,
        session_high_buffer_pct=0.0,
        max_session_high_ext_pct=0.015,
        require_breakout=True,
        breakout_buffer_pct=0.005,
        rvol_threshold=8.0,
        max_rvol=30.0,
        max_prior_vol_ratio=0.65,
        min_volume=0.0,
        min_turnover=10_000_000.0,
        min_body_pct=0.015,
        max_body_pct=0.030,
        min_close_pos=0.70,
        min_risk_pct=0.010,
        max_risk_pct=0.035,
        min_atr_mult=5.0,
        max_coil_spread_pct=0.008,
        max_vwap_ext_pct=0.035,
        skip_lunch_window=True,
        entry_mode="confirm_high",
        be_trigger_r=1.0,
    )

    variants: list[tuple[str, StrategyConfig]] = [
        ("00_CURRENT_CHAMP_V2", base_current),

        # FAMILY A: Pure Champion v2 + Strict Fresh-Cross Cap (bars_above_all3 <= K) & Close vs ConfirmHigh
        ("R01_champ_k1_confHi", replace(base_current, require_first_cross_all3=True, first_cross_max_bars=1)),
        ("R02_champ_k2_confHi", replace(base_current, require_first_cross_all3=True, first_cross_max_bars=2)),
        ("R03_champ_k3_confHi", replace(base_current, require_first_cross_all3=True, first_cross_max_bars=3)),
        ("R04_champ_k4_confHi", replace(base_current, require_first_cross_all3=True, first_cross_max_bars=4)),
        ("R05_champ_k5_confHi", replace(base_current, require_first_cross_all3=True, first_cross_max_bars=5)),
        ("R06_champ_k8_confHi", replace(base_current, require_first_cross_all3=True, first_cross_max_bars=8)),
        ("R07_champ_k1_close", replace(base_current, require_first_cross_all3=True, first_cross_max_bars=1, entry_mode="close")),
        ("R08_champ_k2_close", replace(base_current, require_first_cross_all3=True, first_cross_max_bars=2, entry_mode="close")),
        ("R09_champ_k3_close", replace(base_current, require_first_cross_all3=True, first_cross_max_bars=3, entry_mode="close")),
        ("R10_champ_k5_close", replace(base_current, require_first_cross_all3=True, first_cross_max_bars=5, entry_mode="close")),
        ("R11_champ_all_close", replace(base_current, entry_mode="close")),
        ("R12_champ_k2_emaAny_dhi0_confHi", replace(base_current, require_first_cross_all3=True, first_cross_max_bars=2, require_ema_trend=False, session_high_buffer_pct=0.0, breakout_buffer_pct=0.010)),
        ("R13_champ_k3_emaAny_dhi0_confHi", replace(base_current, require_first_cross_all3=True, first_cross_max_bars=3, require_ema_trend=False, session_high_buffer_pct=0.0, breakout_buffer_pct=0.010)),
        ("R14_champ_k3_dhi0_brk1_confHi", replace(base_current, require_first_cross_all3=True, first_cross_max_bars=3, session_high_buffer_pct=0.0, breakout_buffer_pct=0.010)),

        # FAMILY B: Pure Champion v2 + Cluster-Cross Launch (candle low literally AT/BELOW EMA9/EMA15/VWAP!)
        ("R15_champ_lowClust0.0_confHi", replace(base_current, max_low_above_cluster_pct=0.0)),
        ("R16_champ_lowClust0.3_confHi", replace(base_current, max_low_above_cluster_pct=0.003)),
        ("R17_champ_lowClust0.5_confHi", replace(base_current, max_low_above_cluster_pct=0.005)),
        ("R18_champ_lowClust0.8_confHi", replace(base_current, max_low_above_cluster_pct=0.008)),
        ("R19_champ_lowClust1.0_confHi", replace(base_current, max_low_above_cluster_pct=0.010)),
        ("R20_champ_lowClust0.0_close", replace(base_current, max_low_above_cluster_pct=0.0, entry_mode="close")),
        ("R21_champ_lowClust0.3_close", replace(base_current, max_low_above_cluster_pct=0.003, entry_mode="close")),
        ("R22_champ_lowClust0.5_close", replace(base_current, max_low_above_cluster_pct=0.005, entry_mode="close")),
        ("R23_champ_lowClust0.5_k3_confHi", replace(base_current, max_low_above_cluster_pct=0.005, require_first_cross_all3=True, first_cross_max_bars=3)),
        ("R24_champ_lowClust0.8_k3_confHi", replace(base_current, max_low_above_cluster_pct=0.008, require_first_cross_all3=True, first_cross_max_bars=3)),
        ("R25_champ_lowClust0.5_risk3.5_confHi", replace(base_current, max_low_above_cluster_pct=0.005, max_risk_pct=0.035)),
        ("R26_champ_lowClust0.8_risk3.5_confHi", replace(base_current, max_low_above_cluster_pct=0.008, max_risk_pct=0.035)),

        # FAMILY C: Strict K=1 First-Cross built from TRUE 4,419-trade Full-NSE Forensic Winners
        ("R27_k1_turn1Cr_dry0.65_atr5_b1.5-3_rvol8-30_confHi", k1),
        ("R28_k1_turn1Cr_dry0.65_atr5_b1.5-3_rvol8-30_close", replace(k1, entry_mode="close")),
        ("R29_k1_turn3Cr_dry0.65_atr5_b1.5-3_rvol8-30_confHi", replace(k1, min_turnover=30_000_000.0)),
        ("R30_k1_turn3Cr_dry0.65_atr5_b1.5-3_rvol8-30_close", replace(k1, min_turnover=30_000_000.0, entry_mode="close")),
        ("R31_k1_turn3Cr_dry0.45_atr5_b1.5-3_rvol8-30_confHi", replace(k1, min_turnover=30_000_000.0, max_prior_vol_ratio=0.45)),
        ("R32_k1_turn1Cr_dry0.45_atr7_b1.5-3_rvol8-30_confHi", replace(k1, max_prior_vol_ratio=0.45, min_atr_mult=7.0)),
        ("R33_k1_turn1Cr_dry0.65_atr7_b1.5-3_rvol10+_confHi", replace(k1, min_atr_mult=7.0, rvol_threshold=10.0, max_rvol=None)),
        ("R34_k1_turn1Cr_dry0.65_atr7_b1.5-3_rvol10+_close", replace(k1, min_atr_mult=7.0, rvol_threshold=10.0, max_rvol=None, entry_mode="close")),
        ("R35_k1_turn25L_dry0.45_atr7_b1.5-3_rvol10+_dhi0_confHi", replace(k1, min_turnover=2_500_000.0, max_prior_vol_ratio=0.45, min_atr_mult=7.0, rvol_threshold=10.0, max_rvol=None, max_session_high_ext_pct=None)),
        ("R36_k1_turn25L_dry0.65_atr7_b1.5-3_rvol10+_dhi-0.3_confHi", replace(k1, min_turnover=2_500_000.0, min_atr_mult=7.0, rvol_threshold=10.0, max_rvol=None, session_high_buffer_pct=-0.003, max_session_high_ext_pct=None)),
        ("R37_k1_turn25L_dry0.65_atr7_b1.5-3_rvol10+_dhi-0.3_close", replace(k1, min_turnover=2_500_000.0, min_atr_mult=7.0, rvol_threshold=10.0, max_rvol=None, session_high_buffer_pct=-0.003, max_session_high_ext_pct=None, entry_mode="close")),
        ("R38_k1_turn3Cr_dryNone_atr5_b1.5-3_rvol8-30_confHi", replace(k1, min_turnover=30_000_000.0, max_prior_vol_ratio=None)),

        # FAMILY D: Champion v2 Anti-Late-Chase & Risk-Cap Refinements (kills 0.00R top-tick reversals!)
        ("R39_champ_risk3.5_confHi", replace(base_current, max_risk_pct=0.035)),
        ("R40_champ_risk3.2_confHi", replace(base_current, max_risk_pct=0.032)),
        ("R41_champ_k3_risk3.5_confHi", replace(base_current, require_first_cross_all3=True, first_cross_max_bars=3, max_risk_pct=0.035)),
        ("R42_champ_k5_risk3.5_confHi", replace(base_current, require_first_cross_all3=True, first_cross_max_bars=5, max_risk_pct=0.035)),
        ("R43_champ_k3_brk1.0_dhi0.5_risk3.5_confHi", replace(base_current, require_first_cross_all3=True, first_cross_max_bars=3, breakout_buffer_pct=0.010, session_high_buffer_pct=0.005, max_risk_pct=0.035)),
        ("R44_champ_k3_brk1.0_dhi0.0_body1.2_risk3.5_confHi", replace(base_current, require_first_cross_all3=True, first_cross_max_bars=3, breakout_buffer_pct=0.010, session_high_buffer_pct=0.0, min_body_pct=0.012, max_risk_pct=0.035)),
        ("R45_champ_k2_brk1.0_dhi-0.2_body1.1_emaAny_risk3.5_confHi", replace(base_current, require_first_cross_all3=True, first_cross_max_bars=2, breakout_buffer_pct=0.010, session_high_buffer_pct=-0.002, min_body_pct=0.011, require_ema_trend=False, max_risk_pct=0.035)),
    ]

    results = {
        "total_symbols": len(precomputed),
        "reference_anatomy": anatomy,
        "champ_freshness_audit": champ_audit,
        "experiments": [_eval_fc_variant(bars, precomputed, n, c) for n, c in variants],
    }

    out = Path(out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results

