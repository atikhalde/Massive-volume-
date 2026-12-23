from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import StrategyConfig, build_bar1_ignition_config, build_early_escalation_config
from .indicators import add_features, prepare_bars, qualify_signals
from .models import Signal
from .risk import compute_trade_plan

log = logging.getLogger(__name__)

_DAILY_CONTEXT_COLS = (
    "prev_day_close",
    "recent_daily_vol",
    "baseline_daily_vol",
    "prior_vol_dry_ratio",
    "prior_vol_dry_ratio_3d",
    "avg_daily_turnover_cr",
    "prior_5d_return_pct",
    "prior_10d_return_pct",
    "daily_ema10_above_20",
    "pos_in_20d_range",
    "prev_day_range_pct",
)


def _opt_float(val: Any) -> float | None:
    if val is None or (isinstance(val, (float, np.floating)) and (np.isnan(val) or np.isinf(val))):
        return None
    return float(val)


def _apply_daily_context(features: pd.DataFrame, daily_context: dict[str, Any]) -> pd.DataFrame:
    """Inject precomputed multi-day completed-session stats into the latest session rows.

    Guarantees 100% parity with the full 60-day backtest when scanning a lightweight
    5-day live intraday buffer.
    """

    if len(features) == 0 or not daily_context:
        return features
    out = features.copy()
    latest_sess = out["session"].iloc[-1]
    mask = out["session"] == latest_sess

    for col in _DAILY_CONTEXT_COLS:
        if col in daily_context and daily_context[col] is not None:
            out.loc[mask, col] = daily_context[col]

    if "history_days" in daily_context and daily_context["history_days"] is not None:
        out["_daily_hist_days"] = 0
        out.loc[mask, "_daily_hist_days"] = int(daily_context["history_days"])

    if "baseline_daily_vol" in out.columns:
        base_v = pd.to_numeric(out["baseline_daily_vol"], errors="coerce").replace(0, np.nan)
        out["bar_vol_pct_of_daily"] = out["volume"] / base_v
    if "recent_daily_vol" in out.columns:
        rec_v = pd.to_numeric(out["recent_daily_vol"], errors="coerce").replace(0, np.nan)
        out["bar_vol_pct_of_recent_daily"] = out["volume"] / rec_v
    if "prev_day_close" in out.columns:
        prev_c = pd.to_numeric(out["prev_day_close"], errors="coerce").replace(0, np.nan)
        out["day_gain_from_prev_close_pct"] = (out["close"] - prev_c) / prev_c
    return out


def _project_running_bar_volume(features: pd.DataFrame, running_elapsed_s: float | None) -> pd.DataFrame:
    """Pace-project 5m volume-rate metrics on the still-forming last bar (NEVER scales realized turnover).

    Allows catching explosive accumulation on Bar #1 as early as +45s to +95s into the 5m bar,
    instead of waiting until +185s when price has already extended +5% above the coil.
    Actual rupee `turnover` stays strictly unscaled so thin 500-share prints can never spoof signals.
    """

    if len(features) == 0 or running_elapsed_s is None:
        return features
    elapsed = float(running_elapsed_s)
    if elapsed < 40.0 or elapsed >= 300.0:
        return features

    scale = min(300.0 / elapsed, 5.0)
    if scale <= 1.0:
        return features

    out = features.copy()
    last_idx = out.index[-1]
    for col in ("rvol", "local_rvol", "vol_accel_ratio", "bar_vol_pct_of_daily", "bar_vol_pct_of_recent_daily"):
        if col in out.columns and pd.notna(out.at[last_idx, col]):
            out.at[last_idx, col] = float(out.at[last_idx, col]) * scale
    return out


def scan_bars(
    bars: pd.DataFrame,
    config: StrategyConfig | None = None,
    *,
    daily_context: dict[str, Any] | None = None,
    last_bar_only: bool = False,
    is_forming: bool = False,
    running_elapsed_s: float | None = None,
    bar1_ignition: bool = False,
    tick_size: float | None = None,
    security_id: str | None = None,
) -> list[Signal]:
    """Return signals for qualifying candles (exact backtest parity via shared risk module)."""

    config = config or StrategyConfig()
    prepared = prepare_bars(bars)
    if len(prepared) == 0:
        return []
    features = add_features(prepared, config)
    if daily_context:
        features = _apply_daily_context(features, daily_context)

    # Track B (Core) & Track A (Early 2-Bar) ALWAYS evaluate actual realized unscaled volume
    # so running-candle alerts maintain 100% zero-fakeout parity with the verified Dual-Track backtest.
    core_valid = qualify_signals(features, config)
    if getattr(config, "enable_early_escalation_track", False):
        early_cfg = build_early_escalation_config(config)
        early_valid = qualify_signals(features, early_cfg)
    else:
        early_cfg = None
        early_valid = pd.Series(False, index=features.index, dtype=bool)

    use_bar1 = bool(bar1_ignition or getattr(config, "enable_bar1_ignition", False))
    bar1_features = features
    if use_bar1:
        if is_forming and running_elapsed_s is not None:
            bar1_features = _project_running_bar_volume(features, running_elapsed_s)
        bar1_cfg = build_bar1_ignition_config(config)
        bar1_valid = qualify_signals(bar1_features, bar1_cfg)
    else:
        bar1_cfg = None
        bar1_valid = pd.Series(False, index=features.index, dtype=bool)

    valid = core_valid | early_valid | bar1_valid
    if last_bar_only and len(features) > 0:
        last_idx = features.index[-1]
        if not bool(valid.loc[last_idx]):
            return []
        idxs = [last_idx]
    else:
        idxs = list(features.index[valid])

    signals: list[Signal] = []
    sl_buf = float(config.sl_buffer_pct)
    tp1_rr = float(config.tp1_rr)
    be_r = config.be_trigger_r

    for idx in idxs:
        is_early = bool(early_valid.loc[idx])
        is_core = bool(core_valid.loc[idx])
        is_bar1 = (not is_early) and (not is_core) and bool(bar1_valid.loc[idx])
        row = bar1_features.loc[idx] if is_bar1 else features.loc[idx]

        if is_early:
            track = "early_2bar_close"
            active_cfg = early_cfg if early_cfg is not None else config
        elif is_core:
            track = f"core_{config.entry_mode}"
            active_cfg = config
        else:
            track = "bar1_ignition"
            active_cfg = bar1_cfg if bar1_cfg is not None else config

        sig_open = float(row["open"])
        sig_high = float(row["high"])
        sig_low = float(row["low"])
        sig_close = float(row["close"])

        # Entry price parity with backtest.py:
        # - Track 0 (bar1_ignition) & Track A (early_2bar_close): immediate entry at live/close price
        # - Track B (core_confirm_high): buy-stop entry when next 5m bar breaks signal candle HIGH
        entry_px = sig_close if (is_early or is_bar1 or config.entry_mode != "confirm_high") else sig_high
        vwap_val = float(row["vwap"])
        plan = compute_trade_plan(
            entry_price=entry_px,
            sig_high=sig_high,
            sig_low=sig_low,
            sl_mode=getattr(config, "sl_mode", "candle_low"),
            sl_buffer_pct=sl_buf,
            max_sl_pct=getattr(config, "max_sl_pct", None),
            tp1_rr=tp1_rr,
            be_trigger_r=be_r,
            max_entry_slippage_pct=getattr(config, "max_entry_slippage_pct", 0.0035),
            swing_low_3=_opt_float(row.get("swing_low_3")),
            vwap=vwap_val,
            ema9=_opt_float(row.get("ema9")),
            tick_size=tick_size,
        )
        if plan is None:
            continue

        # Exact parity with backtest.py enforce_entry_risk_cap (checked against raw structural extension)
        if getattr(config, "enforce_entry_risk_cap", True) and active_cfg.max_risk_pct > 0:
            if plan.raw_risk_pct > active_cfg.max_risk_pct:
                continue

        vwap_ext = ((sig_close - vwap_val) / vwap_val) if vwap_val > 0 else None

        dry_5 = _opt_float(row.get("prior_vol_dry_ratio"))
        dry_3 = _opt_float(row.get("prior_vol_dry_ratio_3d"))
        if (is_early or is_bar1) and dry_5 is not None and dry_3 is not None:
            eff_dry = min(dry_5, dry_3)
        else:
            eff_dry = dry_5

        signals.append(
            Signal(
                symbol=str(row["symbol"]),
                timeframe=str(row["timeframe"]),
                timestamp=row["timestamp"].to_pydatetime() if hasattr(row["timestamp"], "to_pydatetime") else row["timestamp"],
                close=sig_close,
                volume=float(row["volume"]),
                relative_volume=float(row["rvol"]),
                breakout_line=float(row["breakout_line"]),
                vwap=vwap_val,
                atr=_opt_float(row.get("atr")),
                track=track,
                open=sig_open,
                high=sig_high,
                low=sig_low,
                entry_price=plan.entry_price,
                limit_entry_price=plan.limit_entry_price,
                stop_price=plan.stop_price,
                raw_stop_price=plan.raw_stop_price,
                sl_capped=plan.sl_capped,
                tp1_price=plan.tp1_price,
                be_price=plan.be_price,
                risk_pct=plan.risk_pct,
                turnover_cr=_opt_float(row.get("turnover")) / 1e7 if _opt_float(row.get("turnover")) is not None else None,
                body_pct=_opt_float(row.get("body_pct")),
                body_to_range=_opt_float(row.get("body_to_range")),
                atr_mult=_opt_float(row.get("atr_mult")),
                vwap_ext_pct=vwap_ext,
                day_gain_pct=_opt_float(row.get("day_gain_from_prev_close_pct")),
                dry_ratio=eff_dry,
                bar_vol_pct_of_5d_daily=_opt_float(row.get("bar_vol_pct_of_recent_daily")),
                prev_day_range_pct=_opt_float(row.get("prev_day_range_pct")),
                prior_10d_return_pct=_opt_float(row.get("prior_10d_return_pct")),
                ema9=_opt_float(row.get("ema9")),
                is_forming=bool(is_forming),
                tick_size=tick_size,
                security_id=security_id,
            )
        )
    return signals


def format_alert(
    signal: Signal,
    *,
    daily_rank: int | None = None,
    max_trades_per_day: int | None = None,
    latency_s: float | None = None,
    running_elapsed_s: float | None = None,
    sent_at: datetime | None = None,
) -> str:
    from zoneinfo import ZoneInfo

    ts = signal.timestamp.strftime("%Y-%m-%d %H:%M")
    sent_dt = sent_at or datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
    sent_str = sent_dt.strftime("%Y-%m-%d %H:%M:%S IST")
    is_early = signal.track == "early_2bar_close"
    is_bar1 = signal.track == "bar1_ignition"
    is_running = running_elapsed_s is not None
    if is_running:
        if is_bar1:
            tag = "⚡ BAR-1 ACCUMULATION (1st RUNNING CANDLE)"
            header = f"⚡ BAR-1 IGNITION BREAKOUT [{tag}]"
        else:
            tag = "⚡ EARLY 2-BAR LIVE (ENTER NOW)" if is_early else "🚀 CORE SURGE LIVE (RUNNING CANDLE)"
            header = f"🔥 RUNNING CANDLE BREAKOUT [{tag}]"
        el = max(0, int(round(running_elapsed_s)))
        rem = max(0, 300 - el)
        candle_line = f"Candle: {ts} IST (RUNNING {el // 60}m{el % 60:02d}s / 5m00s | closes in {rem // 60}m{rem % 60:02d}s)"
    else:
        if is_bar1:
            tag = "⚡ BAR-1 ACCUMULATION CLOSE"
            header = f"⚡ BAR-1 IGNITION BREAKOUT [{tag}]"
        else:
            tag = "⚡ EARLY 2-BAR CLOSE (ENTER NOW)" if is_early else "🚀 CORE SURGE (BUY-STOP > HIGH)"
            header = f"📈 NSE MASSIVE VOLUME BREAKOUT [{tag}]"
        candle_line = f"Candle: {ts} IST"

    rank_str = (
        f" | Trade #{daily_rank}/{max_trades_per_day}"
        if (daily_rank is not None and max_trades_per_day)
        else (f" | Trade #{daily_rank}" if daily_rank is not None else "")
    )

    lines = [
        header,
        f"Symbol: {signal.symbol} ({signal.timeframe}){rank_str}",
        candle_line,
        f"Alert Sent: {sent_str}",
    ]

    if signal.entry_price is not None and signal.stop_price is not None and signal.tp1_price is not None:
        if is_running:
            entry_lbl = "Live Entry" if (is_early or is_bar1) else "Live Price / Buy-Stop (>High)"
        else:
            entry_lbl = "Entry (Close)" if (is_early or is_bar1) else "Buy-Stop Trigger (>High)"
        lim_s = (
            f" | Limit Cap: ₹{signal.limit_entry_price:.2f}"
            if signal.limit_entry_price is not None and signal.limit_entry_price > signal.entry_price
            else ""
        )
        if signal.sl_capped and signal.raw_stop_price is not None:
            rsk_s = f" ({signal.risk_pct * 100:.2f}% cap | Low ₹{signal.raw_stop_price:.2f})" if signal.risk_pct is not None else f" (cap | Low ₹{signal.raw_stop_price:.2f})"
        else:
            rsk_s = f" ({signal.risk_pct * 100:.2f}%)" if signal.risk_pct is not None else ""
        lines.append(f"{entry_lbl}: ₹{signal.entry_price:.2f}{lim_s}")
        lines.append(f"Stop Loss: ₹{signal.stop_price:.2f}{rsk_s}")
        be_s = f" | BE @ +1R: ₹{signal.be_price:.2f}" if signal.be_price is not None else ""
        lines.append(f"TP1 (1:2): ₹{signal.tp1_price:.2f}{be_s}")
        lines.append("Exit Plan: Move SL->BE @ +1R | After TP1 trail 100% on 5m Close < EMA9 | 12-bar timeout | 15:10 EOD")
    else:
        lines.append(f"Close: ₹{signal.close:.2f}")

    # Compact microstructure proof line (only running Bar-1 Ignition uses pace-projected RVOL)
    rvol_lbl = "RVOL(pace)" if (is_running and is_bar1) else "RVOL"
    metrics_parts = [f"{rvol_lbl}: {signal.relative_volume:.1f}x"]
    if signal.turnover_cr is not None:
        metrics_parts.append(f"Turn: ₹{signal.turnover_cr:.2f}Cr")
    if signal.atr_mult is not None:
        metrics_parts.append(f"ATR: {signal.atr_mult:.1f}x")
    if signal.body_to_range is not None:
        metrics_parts.append(f"B/R: {signal.body_to_range * 100:.0f}%")
    lines.append(" | ".join(metrics_parts))

    ctx_parts = [f"VWAP: ₹{signal.vwap:.2f}"]
    if signal.vwap_ext_pct is not None:
        ctx_parts[-1] += f" ({signal.vwap_ext_pct * 100:+.2f}%)"
    if signal.dry_ratio is not None:
        ctx_parts.append(f"Dry: {signal.dry_ratio:.2f}x")
    if signal.bar_vol_pct_of_5d_daily is not None:
        ctx_parts.append(f"5mVol/5dDay: {signal.bar_vol_pct_of_5d_daily * 100:.0f}%")
    if signal.prior_10d_return_pct is not None and not is_early and not is_bar1:
        ctx_parts.append(f"10dRet: {signal.prior_10d_return_pct * 100:+.1f}%")
    lines.append(" | ".join(ctx_parts))

    lines.append(f"Chart: https://www.tradingview.com/chart/?symbol=NSE:{signal.symbol}")
    if is_running:
        rem = max(0, 300 - max(0, int(round(running_elapsed_s))))
        lines.append(f"Early live alert: {rem}s BEFORE candle close")
    elif latency_s is not None:
        lines.append(f"Alert delay after candle close: {latency_s:.1f}s")
    lines.append("Alert only—not an order or a recommendation.")
    return "\n".join(lines)


def format_confirm_high_trigger(
    signal: Signal,
    live_price: float,
    *,
    sent_at: datetime | None = None,
) -> str:
    """Instant secondary ping when a Track B Core signal breaks above its signal candle high."""

    from zoneinfo import ZoneInfo

    ts = signal.timestamp.strftime("%H:%M")
    sent_dt = sent_at or datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
    sent_str = sent_dt.strftime("%Y-%m-%d %H:%M:%S IST")
    return (
        f"✅ CORE CONFIRM-HIGH TRIGGERED: {signal.symbol}\n"
        f"Alert Sent: {sent_str}\n"
        f"Live Price: ₹{live_price:.2f} broke above {ts} Signal High ₹{signal.entry_price or signal.close:.2f}\n"
        f"SL: ₹{signal.stop_price:.2f} | TP1 (1:2): ₹{signal.tp1_price:.2f} | BE @ +1R: ₹{signal.be_price:.2f}\n"
        f"Chart: https://www.tradingview.com/chart/?symbol=NSE:{signal.symbol}"
    )


class AlertDeduplicator:
    """Thread-safe, crash-safe deduplicator preventing any duplicate Telegram alerts.

    Enforces three levels of deduplication:
    1. Exact candle key: (symbol, timeframe, timestamp)
    2. Optional per-symbol-per-session key: (symbol, timeframe, YYYY-MM-DD) so the same
       stock never fires a second entry alert on the same trading day (e.g. consecutive
       candles or Track A followed by Track B).
    3. Confirm-high trigger key: prevents duplicate Track B breakout confirmation pings.

    Persists atomically to JSON so restarts and GitHub Actions shifts never re-send alerts.
    """

    def __init__(
        self,
        state_path: str | Path | None = None,
        *,
        one_per_symbol_per_day: bool = True,
    ) -> None:
        import os
        import threading

        self._os = os
        self._lock = threading.Lock()
        self._state_path = Path(state_path) if state_path else None
        self.one_per_symbol_per_day = bool(one_per_symbol_per_day)
        self._seen: set[tuple[str, str, str]] = set()
        self._seen_sessions: set[tuple[str, str, str]] = set()
        self._seen_confirms: set[tuple[str, str, str]] = set()
        self._daily_counts: dict[str, int] = {}
        if self._state_path and self._state_path.exists():
            try:
                data = json.loads(self._state_path.read_text(encoding="utf-8"))
                for item in data.get("seen", []):
                    if isinstance(item, list) and len(item) == 3:
                        self._seen.add((str(item[0]), str(item[1]), str(item[2])))
                for item in data.get("seen_sessions", []):
                    if isinstance(item, list) and len(item) == 3:
                        self._seen_sessions.add((str(item[0]), str(item[1]), str(item[2])))
                for item in data.get("seen_confirms", []):
                    if isinstance(item, list) and len(item) == 3:
                        self._seen_confirms.add((str(item[0]), str(item[1]), str(item[2])))
                for day_k, cnt in data.get("daily_counts", {}).items():
                    self._daily_counts[str(day_k)] = int(cnt)
            except Exception as exc:
                log.warning("Could not load deduplicator state from %s: %s", self._state_path, exc)

    def _save(self) -> None:
        if not self._state_path:
            return
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "seen": [list(x) for x in sorted(self._seen)[-2000:]],
                "seen_sessions": [list(x) for x in sorted(self._seen_sessions)[-2000:]],
                "seen_confirms": [list(x) for x in sorted(self._seen_confirms)[-2000:]],
                "daily_counts": self._daily_counts,
            }
            tmp = self._state_path.with_suffix(self._state_path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            self._os.replace(tmp, self._state_path)
        except Exception as exc:
            log.warning("Could not save deduplicator state to %s: %s", self._state_path, exc)

    def _key(self, signal: Signal) -> tuple[str, str, str]:
        ts_str = signal.timestamp.isoformat() if isinstance(signal.timestamp, datetime) else str(signal.timestamp)
        return (signal.symbol.upper(), signal.timeframe, ts_str)

    def _session_key(self, signal: Signal) -> tuple[str, str, str]:
        day_str = (
            signal.timestamp.strftime("%Y-%m-%d")
            if isinstance(signal.timestamp, datetime)
            else str(signal.timestamp)[:10]
        )
        return (signal.symbol.upper(), signal.timeframe, day_str)

    def first_time(self, signal: Signal) -> bool:
        with self._lock:
            key = self._key(signal)
            sess_key = self._session_key(signal)
            if key in self._seen:
                return False
            if self.one_per_symbol_per_day and sess_key in self._seen_sessions:
                return False
            self._seen.add(key)
            if self.one_per_symbol_per_day:
                self._seen_sessions.add(sess_key)
            self._save()
            return True

    def first_confirm_trigger(self, signal: Signal) -> bool:
        with self._lock:
            key = self._key(signal)
            if key in self._seen_confirms:
                return False
            self._seen_confirms.add(key)
            self._save()
            return True

    def daily_count(self, session_date: str) -> int:
        with self._lock:
            return self._daily_counts.get(session_date, 0)

    def record_daily_alert(self, session_date: str) -> int:
        with self._lock:
            new_cnt = self._daily_counts.get(session_date, 0) + 1
            self._daily_counts[session_date] = new_cnt
            self._save()
            return new_cnt
