from __future__ import annotations

import json
import logging
import math
import signal as py_signal
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .config import StrategyConfig, build_early_escalation_config
from .models import Signal
from .notifier import TelegramNotifier
from .nse_universe import fetch_nse_all_symbols, load_symbols_file
from .scanner import AlertDeduplicator, format_alert, format_confirm_high_trigger, scan_bars
from .yahoo_data import to_yahoo_ticker

log = logging.getLogger(__name__)

IST_TZ = ZoneInfo("Asia/Kolkata")
YAHOO_HOSTS = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

BAR_COLUMNS = ["timestamp", "symbol", "timeframe", "open", "high", "low", "close", "volume"]

_thread_local = threading.local()


def now_ist() -> datetime:
    """Return current time in Asia/Kolkata as a naive IST datetime."""

    return datetime.now(IST_TZ).replace(tzinfo=None)


def _get_http_session():
    """Return a thread-local requests.Session with keep-alive pooling if available."""

    sess = getattr(_thread_local, "session", None)
    if sess is not None:
        return sess
    try:
        import requests

        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
        s.mount("https://", adapter)
        s.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
        _thread_local.session = s
        return s
    except Exception:
        _thread_local.session = False
        return False


def _http_get_json(url: str, timeout: float = 6.0) -> dict[str, Any]:
    sess = _get_http_session()
    if sess:
        resp = sess.get(url, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_yahoo_chart_payload(
    payload: dict[str, Any],
    symbol: str,
    timeframe: str,
) -> tuple[pd.DataFrame, float | None]:
    """Parse Yahoo v8 chart JSON into normalized naive-IST OHLCV DataFrame + live market price."""

    chart = payload.get("chart") or {}
    results = chart.get("result") or []
    if not results:
        return pd.DataFrame(columns=BAR_COLUMNS), None

    res = results[0] or {}
    meta = res.get("meta") or {}
    live_px = meta.get("regularMarketPrice")
    live_price = float(live_px) if live_px is not None else None

    ts_list = res.get("timestamp") or []
    indicators = res.get("indicators") or {}
    quotes = indicators.get("quote") or []
    if not ts_list or not quotes:
        return pd.DataFrame(columns=BAR_COLUMNS), live_price

    q = quotes[0] or {}
    opens = q.get("open") or []
    highs = q.get("high") or []
    lows = q.get("low") or []
    closes = q.get("close") or []
    vols = q.get("volume") or []

    n = min(len(ts_list), len(opens), len(highs), len(lows), len(closes), len(vols))
    if n == 0:
        return pd.DataFrame(columns=BAR_COLUMNS), live_price

    idx = pd.to_datetime(ts_list[:n], unit="s", utc=True).tz_convert(IST_TZ).tz_localize(None)
    df = pd.DataFrame(
        {
            "timestamp": idx,
            "symbol": symbol.upper().strip(),
            "timeframe": timeframe,
            "open": pd.to_numeric(opens[:n], errors="coerce"),
            "high": pd.to_numeric(highs[:n], errors="coerce"),
            "low": pd.to_numeric(lows[:n], errors="coerce"),
            "close": pd.to_numeric(closes[:n], errors="coerce"),
            "volume": pd.to_numeric(vols[:n], errors="coerce"),
        }
    )
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    df = df[(df["volume"] >= 0) & (df["high"] >= df["low"]) & (df["open"] > 0) & (df["close"] > 0)]
    df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
    return df, live_price


def fetch_yahoo_chart_bars(
    symbol: str,
    *,
    interval: str = "5m",
    range_str: str = "1d",
    timeout: float = 6.0,
) -> tuple[pd.DataFrame, float | None]:
    """Ultra-low-latency Yahoo Finance v8 JSON fetch with dual-host failover."""

    ticker = to_yahoo_ticker(symbol)
    last_err: Exception | None = None
    for host in YAHOO_HOSTS:
        url = (
            f"https://{host}/v8/finance/chart/{ticker}"
            f"?range={range_str}&interval={interval}&includePrePost=false&events=none"
        )
        try:
            payload = _http_get_json(url, timeout=timeout)
            return parse_yahoo_chart_payload(payload, symbol, interval)
        except Exception as exc:
            last_err = exc
            continue
    log.debug("Yahoo v8 fetch failed for %s (%s/%s): %s", symbol, range_str, interval, last_err)
    return pd.DataFrame(columns=BAR_COLUMNS), None


def filter_completed_bars(
    bars: pd.DataFrame,
    current_ist: datetime,
    interval_minutes: int = 5,
) -> pd.DataFrame:
    """Strictly drop any still-forming candle whose close time > current_ist."""

    if len(bars) == 0:
        return bars
    cutoff = current_ist - timedelta(minutes=interval_minutes)
    out = bars[bars["timestamp"] <= cutoff].copy()
    return out.reset_index(drop=True)


def compute_daily_context_from_daily_bars(
    daily_bars: pd.DataFrame,
    today: date,
    config: StrategyConfig,
) -> dict[str, Any] | None:
    """Compute exact no-lookahead completed-prior-session context matching indicators.py."""

    if daily_bars is None or len(daily_bars) == 0:
        return None
    df = daily_bars.copy()
    df["session"] = pd.to_datetime(df["timestamp"]).dt.date
    # Strictly exclude today's incomplete session (zero lookahead!)
    df = df[df["session"] < today].sort_values("session").drop_duplicates(subset=["session"], keep="last").reset_index(drop=True)
    n = len(df)
    if n < 5:
        return None

    vols = df["volume"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    turns = closes * vols

    dry_days = max(1, int(config.dry_days))
    dry_base_days = max(dry_days + 1, int(config.dry_baseline_days))

    rec_5d = float(np.mean(vols[-dry_days:])) if n >= min(2, dry_days) else np.nan
    rec_3d = float(np.mean(vols[-3:])) if n >= 2 else np.nan
    base_20d = float(np.mean(vols[-dry_base_days:])) if n >= min(5, dry_base_days) else np.nan

    dry_5d = (rec_5d / base_20d) if (base_20d and not math.isnan(base_20d) and base_20d > 0) else None
    dry_3d = (rec_3d / base_20d) if (base_20d and not math.isnan(base_20d) and base_20d > 0) else None
    adt_cr = float(np.mean(turns[-dry_base_days:]) / 1e7) if n >= min(5, dry_base_days) else None

    last_close = float(closes[-1])
    prev_day_range_pct = float((highs[-1] - lows[-1]) / last_close) if last_close > 0 else None

    prior_5d_ret = float((closes[-1] - closes[-6]) / closes[-6]) if (n >= 6 and closes[-6] > 0) else None
    prior_10d_ret = float((closes[-1] - closes[-11]) / closes[-11]) if (n >= 11 and closes[-11] > 0) else None

    close_s = pd.Series(closes)
    ema10 = float(close_s.ewm(span=10, adjust=False).mean().iloc[-1])
    ema20 = float(close_s.ewm(span=20, adjust=False).mean().iloc[-1])

    win20_hi = float(np.max(highs[-20:])) if n >= 10 else np.nan
    win20_lo = float(np.min(lows[-20:])) if n >= 10 else np.nan
    pos_20 = (
        float((last_close - win20_lo) / (win20_hi - win20_lo))
        if (not math.isnan(win20_hi) and win20_hi > win20_lo)
        else None
    )

    return {
        "history_days": n + 1,  # completed days + today's live session
        "last_close": last_close,
        "recent_daily_vol": rec_5d,
        "baseline_daily_vol": base_20d,
        "prior_vol_dry_ratio": dry_5d,
        "prior_vol_dry_ratio_3d": dry_3d,
        "avg_daily_turnover_cr": adt_cr,
        "prev_day_range_pct": prev_day_range_pct,
        "prior_5d_return_pct": prior_5d_ret,
        "prior_10d_return_pct": prior_10d_ret,
        "daily_ema10_above_20": bool(ema10 >= ema20),
        "pos_in_20d_range": pos_20,
    }


def is_daily_eligible(ctx: dict[str, Any] | None, config: StrategyConfig) -> bool:
    """Lossless daily pre-filter: returns True iff symbol can possibly trigger Track A or Track B today."""

    if ctx is None:
        return False

    # Allow 20% headroom in case a ₹8.50 stock gaps above ₹10 today.
    if ctx["last_close"] < config.min_close * 0.80:
        return False

    early_cfg = build_early_escalation_config(config) if config.enable_early_escalation_track else None

    # Check Track B Core daily eligibility
    core_ok = True
    if config.min_prev_day_range_pct is not None and config.min_prev_day_range_pct > 0:
        pdr = ctx.get("prev_day_range_pct")
        if pdr is None or pdr < config.min_prev_day_range_pct:
            core_ok = False
    if core_ok and config.max_prior_vol_ratio is not None and config.max_prior_vol_ratio > 0:
        d5 = ctx.get("prior_vol_dry_ratio")
        if d5 is None or d5 > config.max_prior_vol_ratio:
            core_ok = False
    if core_ok and config.min_prior_10d_return_pct is not None:
        r10 = ctx.get("prior_10d_return_pct")
        if r10 is not None and r10 < config.min_prior_10d_return_pct:
            core_ok = False

    # Check Track A Early daily eligibility
    early_ok = False
    if early_cfg is not None:
        early_ok = True
        if early_cfg.min_prev_day_range_pct is not None and early_cfg.min_prev_day_range_pct > 0:
            pdr = ctx.get("prev_day_range_pct")
            if pdr is None or pdr < early_cfg.min_prev_day_range_pct:
                early_ok = False
        if early_ok and early_cfg.max_prior_vol_ratio is not None and early_cfg.max_prior_vol_ratio > 0:
            d5 = ctx.get("prior_vol_dry_ratio")
            d3 = ctx.get("prior_vol_dry_ratio_3d")
            eff = min(d5, d3) if (d5 is not None and d3 is not None) else (d5 if d5 is not None else d3)
            if eff is None or eff > early_cfg.max_prior_vol_ratio:
                early_ok = False
        if early_ok and early_cfg.max_avg_daily_turnover_cr is not None and early_cfg.max_avg_daily_turnover_cr > 0:
            adt = ctx.get("avg_daily_turnover_cr")
            if adt is None or adt > early_cfg.max_avg_daily_turnover_cr:
                early_ok = False

    return core_ok or early_ok


def merge_intraday_bars(existing: pd.DataFrame | None, incoming: pd.DataFrame, max_rows: int = 500) -> pd.DataFrame:
    """Merge newly fetched 5m bars into an in-memory rolling symbol buffer."""

    if existing is None or len(existing) == 0:
        out = incoming.copy()
    elif incoming is None or len(incoming) == 0:
        out = existing.copy()
    else:
        out = pd.concat([existing, incoming], ignore_index=True)
    if len(out) == 0:
        return pd.DataFrame(columns=BAR_COLUMNS)
    out = out.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp")
    if len(out) > max_rows:
        out = out.iloc[-max_rows:]
    return out.reset_index(drop=True)


def next_5m_boundary(current_ist: datetime) -> datetime:
    """Return the exact next 5-minute candle close boundary (HH:00, HH:05, ..., HH:55)."""

    floored_min = (current_ist.minute // 5) * 5
    base = current_ist.replace(minute=floored_min, second=0, microsecond=0)
    return base + timedelta(minutes=5)


def is_nse_market_hours(dt_ist: datetime) -> bool:
    """NSE Cash regular session: Mon–Fri 09:15 to 15:35 IST."""

    if dt_ist.weekday() >= 5:
        return False
    hm = dt_ist.strftime("%H:%M")
    return "09:15" <= hm <= "15:35"


class YahooLiveScanner:
    """Two-stage ultra-low-latency NSE Yahoo Finance Dual-Track scanner with instant Telegram alerts.

    Architecture:
    1. Stage 1 (Startup + 09:05 IST daily): fetches 2mo 1d history across all NSE EQ symbols
       (~2,458) and losslessly pre-filters to ~200-400 daily-eligible symbols while caching
       exact 20d/10d/5d completed-day stats for 100% backtest parity.
    2. Stage 2 (Startup + 09:05 IST daily): preloads 5d 5m intraday warmup bars into RAM.
    3. Stage 3 (Every 5m close boundary +1s, +4s, +9s, +16s): polls eligible symbols in parallel
       via Yahoo v8 JSON, evaluates each symbol the millisecond its response returns, and fires
       Telegram asynchronously on a dedicated thread with zero batch-wait delay.
    """

    def __init__(
        self,
        config: StrategyConfig | None = None,
        *,
        symbols: list[str] | None = None,
        notifier: TelegramNotifier | None = None,
        dry_run: bool = False,
        workers: int = 24,
        prefilter: bool = True,
        confirm_watch: bool = True,
        strict_daily_cap: bool = True,
        state_path: str | Path | None = "runs/live_seen_alerts.json",
        fetcher: Callable[..., tuple[pd.DataFrame, float | None]] = fetch_yahoo_chart_bars,
        clock: Callable[[], datetime] = now_ist,
    ) -> None:
        self.config = config or StrategyConfig()
        self.explicit_symbols = [s.upper().strip() for s in symbols] if symbols else None
        self.notifier = notifier
        self.dry_run = dry_run
        self.workers = max(1, int(workers))
        self.prefilter = prefilter
        self.confirm_watch = confirm_watch
        self.strict_daily_cap = strict_daily_cap
        self.dedupe = AlertDeduplicator(state_path=state_path)
        self.fetcher = fetcher
        self.clock = clock

        self.universe: list[str] = []
        self.eligible_symbols: list[str] = []
        self.daily_contexts: dict[str, dict[str, Any]] = {}
        self.buffers: dict[str, pd.DataFrame] = {}
        self.prepared_date: date | None = None
        self._stop_event = threading.Event()
        self._alert_lock = threading.Lock()
        self._watch_threads: list[threading.Thread] = []

    def stop(self) -> None:
        self._stop_event.set()

    def load_universe(self) -> list[str]:
        if self.explicit_symbols:
            self.universe = list(dict.fromkeys(self.explicit_symbols))
            log.info("Loaded %d explicit symbols", len(self.universe))
            return self.universe
        syms, source = fetch_nse_all_symbols(fallback_file="config/symbols.txt")
        self.universe = syms
        log.info("Loaded %d NSE symbols from %s", len(self.universe), source)
        return self.universe

    def prepare_session(self, session_day: date | None = None) -> int:
        """Run Stage 1 (daily pre-filter) + Stage 2 (5d 5m warmup) for today's session."""

        t0 = time.monotonic()
        today = session_day or self.clock().date()
        if not self.universe:
            self.load_universe()

        log.info(
            "Stage 1: Fetching 2mo daily context for %d symbols (workers=%d)...",
            len(self.universe),
            self.workers,
        )
        daily_ctxs: dict[str, dict[str, Any]] = {}
        eligible: list[str] = []

        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="yh-daily") as pool:
            futs = {
                pool.submit(self.fetcher, sym, interval="1d", range_str="2mo", timeout=8.0): sym
                for sym in self.universe
            }
            for fut in as_completed(futs):
                sym = futs[fut]
                try:
                    ddf, _ = fut.result()
                except Exception:
                    continue
                ctx = compute_daily_context_from_daily_bars(ddf, today, self.config)
                if ctx is not None:
                    daily_ctxs[sym] = ctx
                    if (not self.prefilter) or is_daily_eligible(ctx, self.config):
                        eligible.append(sym)
                elif not self.prefilter:
                    eligible.append(sym)

        eligible.sort()
        self.daily_contexts = daily_ctxs
        self.eligible_symbols = eligible
        t1 = time.monotonic()
        log.info(
            "Stage 1 complete in %.1fs: %d / %d symbols daily-eligible (lossless %.1f%% reduction)",
            t1 - t0,
            len(eligible),
            len(self.universe),
            100.0 * (1.0 - len(eligible) / max(1, len(self.universe))),
        )

        # Stage 2: Preload 5d 5m warmup bars ONLY for eligible symbols
        log.info("Stage 2: Warming up 5d 5m intraday buffers for %d eligible symbols...", len(eligible))
        cur_ist = self.clock()
        new_buffers: dict[str, pd.DataFrame] = {}
        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="yh-warm") as pool:
            futs = {
                pool.submit(self.fetcher, sym, interval="5m", range_str="5d", timeout=8.0): sym
                for sym in eligible
            }
            for fut in as_completed(futs):
                sym = futs[fut]
                try:
                    idf, _ = fut.result()
                except Exception:
                    continue
                completed = filter_completed_bars(idf, cur_ist, interval_minutes=5)
                if len(completed) > 0:
                    new_buffers[sym] = completed

        self.buffers = new_buffers
        self.prepared_date = today
        log.info(
            "Stage 2 complete in %.1fs: warmed %d / %d symbols ready for next-second polling.",
            time.monotonic() - t1,
            len(new_buffers),
            len(eligible),
        )
        return len(eligible)

    def _dispatch_signal(self, sig: Signal, boundary_ist: datetime | None = None) -> bool:
        """Deduplicate, enforce daily cap, and dispatch Telegram alert immediately."""

        session_str = sig.timestamp.strftime("%Y-%m-%d")
        with self._alert_lock:
            if not self.dedupe.first_time(sig):
                return False
            max_day = self.config.max_trades_per_day
            current_day_cnt = self.dedupe.daily_count(session_str)
            if self.strict_daily_cap and max_day is not None and current_day_cnt >= max_day:
                log.info(
                    "Skipping %s %s (%s): daily cap %d/%d already reached",
                    sig.symbol,
                    sig.timestamp.strftime("%H:%M"),
                    sig.track,
                    current_day_cnt,
                    max_day,
                )
                return False
            rank = self.dedupe.record_daily_alert(session_str)

        latency_s: float | None = None
        if boundary_ist is not None:
            latency_s = max(0.0, (self.clock() - boundary_ist).total_seconds())

        msg = format_alert(
            sig,
            daily_rank=rank,
            max_trades_per_day=self.config.max_trades_per_day,
            latency_s=latency_s,
        )
        print("\n" + msg + "\n", flush=True)

        if self.notifier and not self.dry_run:
            self.notifier.send_async(msg)

        # For Track B Core (confirm_high), optionally watch live ticks for next 5m to alert on exact High break!
        if self.confirm_watch and sig.track == "core_confirm_high" and not self.dry_run:
            t = threading.Thread(
                target=self._watch_confirm_high,
                args=(sig,),
                daemon=True,
                name=f"confirm-{sig.symbol}",
            )
            t.start()
            self._watch_threads.append(t)

        return True

    def _watch_confirm_high(self, sig: Signal) -> None:
        """Poll a single Track B symbol every 2s for up to 5m; alert immediately when live price > signal high."""

        trigger_px = float(sig.entry_price or sig.high or sig.close)
        deadline = sig.timestamp + timedelta(minutes=10)  # end of next 5m bar
        while not self._stop_event.is_set() and self.clock() < deadline:
            try:
                _, live_px = self.fetcher(sig.symbol, interval="1m", range_str="1d", timeout=4.0)
                if live_px is not None and trigger_px < live_px <= trigger_px * 1.02:
                    msg = format_confirm_high_trigger(sig, live_px)
                    print("\n" + msg + "\n", flush=True)
                    if self.notifier and not self.dry_run:
                        self.notifier.send_async(msg)
                    return
            except Exception:
                pass
            self._stop_event.wait(2.0)

    def scan_once(
        self,
        symbols: list[str] | None = None,
        *,
        expected_bar_ts: datetime | None = None,
        boundary_ist: datetime | None = None,
    ) -> tuple[list[Signal], list[str]]:
        """Poll symbols in parallel, evaluate each as soon as it arrives, and fire alerts immediately.

        Returns (fired_signals, pending_symbols_missing_expected_bar).
        """

        target_syms = list(symbols) if symbols is not None else list(self.eligible_symbols)
        if not target_syms:
            return [], []

        cur_ist = self.clock()
        fired: list[Signal] = []
        pending: list[str] = []

        def _fetch_one(sym: str) -> tuple[str, pd.DataFrame]:
            df, _ = self.fetcher(sym, interval="5m", range_str="1d", timeout=5.0)
            return sym, df

        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="yh-poll") as pool:
            futs = [pool.submit(_fetch_one, sym) for sym in target_syms]
            for fut in as_completed(futs):
                try:
                    sym, raw_df = fut.result()
                except Exception:
                    continue
                completed = filter_completed_bars(raw_df, cur_ist, interval_minutes=5)
                if len(completed) == 0:
                    if expected_bar_ts is not None:
                        pending.append(sym)
                    continue

                buf = merge_intraday_bars(self.buffers.get(sym), completed)
                self.buffers[sym] = buf

                latest_ts = pd.Timestamp(buf["timestamp"].iloc[-1]).to_pydatetime()
                if expected_bar_ts is not None and latest_ts < expected_bar_ts:
                    pending.append(sym)
                    continue

                # Evaluate immediately on the just-completed candle
                sigs = scan_bars(
                    buf,
                    self.config,
                    daily_context=self.daily_contexts.get(sym),
                    last_bar_only=True,
                )
                for sig in sigs:
                    if self._dispatch_signal(sig, boundary_ist=boundary_ist):
                        fired.append(sig)

        return fired, pending

    def run_boundary_cycle(self, boundary_ist: datetime, retry_offsets_s: tuple[float, ...] = (1.0, 4.0, 9.0, 16.0)) -> list[Signal]:
        """Run immediate +1s scan after a 5m close, then fast targeted retries for any Yahoo-lagging symbols."""

        expected_bar_ts = boundary_ist - timedelta(minutes=5)
        all_fired: list[Signal] = []
        pending = list(self.eligible_symbols)

        for pass_idx, offset_s in enumerate(retry_offsets_s, start=1):
            if self._stop_event.is_set() or not pending:
                break
            target_time = boundary_ist + timedelta(seconds=offset_s)
            wait_s = (target_time - self.clock()).total_seconds()
            if wait_s > 0:
                self._stop_event.wait(wait_s)
            if self._stop_event.is_set():
                break

            t_start = time.monotonic()
            fired, pending = self.scan_once(
                pending,
                expected_bar_ts=expected_bar_ts,
                boundary_ist=boundary_ist,
            )
            all_fired.extend(fired)
            elapsed = time.monotonic() - t_start
            log.info(
                "Candle %s pass #%d (+%.1fs): scanned in %.2fs | alerts=%d | pending=%d",
                expected_bar_ts.strftime("%H:%M"),
                pass_idx,
                (self.clock() - boundary_ist).total_seconds(),
                elapsed,
                len(fired),
                len(pending),
            )

        return all_fired

    def run_forever(self, send_startup_ping: bool = True) -> None:
        """24/7 IST market-hours live loop synchronized to every 5m candle close (+1s)."""

        def _handle_sig(signum, _frame):
            log.info("Received signal %s; shutting down live scanner cleanly...", signum)
            self.stop()

        try:
            py_signal.signal(py_signal.SIGINT, _handle_sig)
            py_signal.signal(py_signal.SIGTERM, _handle_sig)
        except ValueError:
            pass  # Not on main thread

        self.load_universe()
        self.prepare_session()

        startup_msg = (
            f"🟢 NSE Massive-Volume Live Scanner ONLINE (Yahoo Finance 5m)\n"
            f"Universe: {len(self.universe)} NSE EQ -> {len(self.eligible_symbols)} daily-eligible today\n"
            f"Tracks: Track A (Early 2-Bar Close) + Track B (Core Confirm-High)\n"
            f"Window: {self.config.entry_start_time}-{self.config.entry_end_time} IST "
            f"{'(no 12:30-13:30 lunch)' if self.config.skip_lunch_window else ''} | Max/day: {self.config.max_trades_per_day}\n"
            f"Sync: Polling +1s after every 5m close with instant async Telegram dispatch."
        )
        print(startup_msg, flush=True)
        if send_startup_ping and self.notifier and not self.dry_run:
            self.notifier.send_async(startup_msg)

        while not self._stop_event.is_set():
            cur = self.clock()

            # Refresh daily pre-filter every new trading morning around 09:05 IST
            if cur.weekday() < 5 and cur.date() != self.prepared_date and cur.strftime("%H:%M") >= "09:05":
                try:
                    self.prepare_session(cur.date())
                except Exception as exc:
                    log.error("Daily session preparation failed: %s", exc)
                    self._stop_event.wait(30.0)
                    continue

            if not is_nse_market_hours(cur):
                log.info("Outside NSE market hours (%s IST). Sleeping 30s...", cur.strftime("%Y-%m-%d %H:%M:%S"))
                self._stop_event.wait(30.0)
                continue

            boundary = next_5m_boundary(cur)
            wait_s = (boundary - self.clock()).total_seconds()
            if wait_s > 0.2:
                log.info(
                    "Waiting %.1fs for %s IST candle close (%d eligible symbols)...",
                    wait_s,
                    boundary.strftime("%H:%M"),
                    len(self.eligible_symbols),
                )
                self._stop_event.wait(wait_s)
            if self._stop_event.is_set():
                break

            try:
                self.run_boundary_cycle(boundary)
            except Exception as exc:
                log.error("Error in boundary scan cycle %s: %s", boundary.strftime("%H:%M"), exc)
                self._stop_event.wait(5.0)

        if self.notifier:
            self.notifier.close()
