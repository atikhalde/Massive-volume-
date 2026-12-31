from __future__ import annotations

import json
import logging
import math
import signal as py_signal
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace as dataclass_replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .config import StrategyConfig, build_early_escalation_config
from .models import PullbackAlert, Signal
from .notifier import TelegramNotifier
from .nse_universe import InstrumentMeta, fetch_nse_all_symbols, fetch_nse_intraday_universe
from .scanner import (
    AlertDeduplicator,
    compute_live_features,
    format_alert,
    format_confirm_high_trigger,
    format_pullback_alert,
    has_volscan_breakout_today,
    scan_bars,
    scan_pullback_alerts,
)
from .yahoo_data import from_yahoo_ticker, normalize_history, to_yahoo_ticker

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
    """Low-latency Yahoo Finance v8 JSON fetch with dual-host failover."""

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


def fetch_yfinance_batch(
    symbols: list[str],
    *,
    interval: str = "5m",
    period: str = "1d",
) -> dict[str, pd.DataFrame]:
    """Fetch a batch of NSE symbols via yfinance (handles Yahoo cookies, crumbs & TLS cleanly)."""

    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("yfinance is not installed. Run: pip install -e '.[yahoo]'") from exc

    clean_syms = list(dict.fromkeys(str(s).strip().upper() for s in symbols if str(s).strip()))
    if not clean_syms:
        return {}

    yahoo_tickers = [to_yahoo_ticker(s) for s in clean_syms]
    out: dict[str, pd.DataFrame] = {}

    if len(yahoo_tickers) == 1:
        yt = yahoo_tickers[0]
        sym = from_yahoo_ticker(yt)
        try:
            raw = yf.Ticker(yt).history(period=period, interval=interval, auto_adjust=False)
            norm = normalize_history(raw, yt, interval)
            if len(norm) > 0:
                out[sym] = norm
        except Exception as exc:
            log.debug("yfinance single fetch failed for %s: %s", yt, exc)
        return out

    try:
        raw = yf.download(
            tickers=yahoo_tickers,
            period=period,
            interval=interval,
            auto_adjust=False,
            group_by="ticker",
            threads=True,
            progress=False,
        )
    except Exception as exc:
        log.warning("yfinance batch download failed (%d syms, %s/%s): %s", len(yahoo_tickers), period, interval, exc)
        return {}

    if raw is None or len(raw) == 0:
        return {}

    if isinstance(raw.columns, pd.MultiIndex):
        top_levels = set(raw.columns.get_level_values(0))
        for yt in yahoo_tickers:
            if yt not in top_levels:
                continue
            norm = normalize_history(raw[yt], yt, interval)
            if len(norm) > 0:
                out[from_yahoo_ticker(yt)] = norm
    else:
        norm = normalize_history(raw, yahoo_tickers[0], interval)
        if len(norm) > 0:
            out[from_yahoo_ticker(yahoo_tickers[0])] = norm

    return out


def fetch_yfinance_live_price(symbol: str) -> float | None:
    """Fast single-symbol live price lookup using yfinance fast_info with v8 fallback."""

    try:
        import yfinance as yf

        fi = yf.Ticker(to_yahoo_ticker(symbol)).fast_info
        px = fi.get("lastPrice") or fi.get("last_price") or fi.get("regularMarketPrice")
        if px is not None and float(px) > 0:
            return float(px)
    except Exception:
        pass
    _, live_px = fetch_yahoo_chart_bars(symbol, interval="1m", range_str="1d", timeout=4.0)
    return live_px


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


def filter_bars_for_scan(
    bars: pd.DataFrame,
    current_ist: datetime,
    interval_minutes: int = 5,
    *,
    include_forming: bool = False,
    min_forming_elapsed_s: float = 60.0,
) -> pd.DataFrame:
    """Return bars eligible for evaluation: completed only, or completed + sufficiently-formed running bar."""

    if len(bars) == 0:
        return bars
    if not include_forming:
        return filter_completed_bars(bars, current_ist, interval_minutes=interval_minutes)
    # Keep all completed bars PLUS the running bar once at least min_forming_elapsed_s has elapsed.
    max_start = current_ist - timedelta(seconds=max(0.0, float(min_forming_elapsed_s)))
    out = bars[bars["timestamp"] <= max_start].copy()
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
        "prev_day_close": last_close,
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

    # Allow 20% headroom in case a stock slightly below min_close gaps above it today.
    if ctx["last_close"] < config.min_close * 0.80:
        return False

    # Minimum 20d avg daily turnover liquidity guard (eliminates dead illiquid microcaps losslessly).
    min_adt = getattr(config, "min_avg_daily_turnover_cr", None)
    if min_adt is not None and min_adt > 0:
        adt = ctx.get("avg_daily_turnover_cr")
        if adt is None or adt < min_adt:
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


def is_nse_session_or_premarket(dt_ist: datetime) -> bool:
    """NSE trading day window including 08:45-09:15 IST pre-market warmup (Mon-Fri 08:45-15:35 IST)."""

    if dt_ist.weekday() >= 5:
        return False
    hm = dt_ist.strftime("%H:%M")
    return "08:45" <= hm <= "15:35"


NSE_HOLIDAY_BELLWETHERS = ("RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK")


def is_bar_in_active_entry_window(bar_ts: datetime, config: StrategyConfig) -> bool:
    """Return True iff completed candle start `bar_ts` falls inside configured entry window."""

    hm = bar_ts.strftime("%H:%M")
    if config.entry_start_time and hm < config.entry_start_time:
        return False
    if config.entry_end_time and hm > config.entry_end_time:
        return False
    if config.skip_lunch_window and "12:30" <= hm < "13:30":
        return False
    return True


def _chunked(items: list[str], size: int) -> list[list[str]]:
    step = max(1, int(size))
    return [items[i : i + step] for i in range(0, len(items), step)]


class YahooLiveScanner:
    """Two-stage low-latency NSE Dual-Track scanner on yfinance / Yahoo Finance with instant Telegram alerts.

    Architecture:
    1. Stage 1 (Startup + 09:05 IST daily): fetches 2mo 1d history across all NSE EQ symbols
       (~2,458) and losslessly pre-filters to ~200-400 daily-eligible symbols while caching
       exact 20d/10d/5d completed-day stats for 100% backtest parity.
    2. Stage 2 (Startup + 09:05 IST daily): preloads 5d 5m intraday warmup bars into RAM.
    3. Stage 3 (Every 5m close boundary +1s, +5s, +12s, +22s): polls eligible symbols in parallel
       micro-batches via yfinance (default, GitHub Actions resilient) or Yahoo v8 JSON, evaluates
       each symbol as soon as its data arrives, and fires Telegram asynchronously with zero delay.
    """

    def __init__(
        self,
        config: StrategyConfig | None = None,
        *,
        symbols: list[str] | None = None,
        notifier: TelegramNotifier | None = None,
        dry_run: bool = False,
        feed: str = "yfinance",
        workers: int = 24,
        batch_size: int = 80,
        live_intrabar: bool = True,
        bar1_ignition: bool = False,
        ignition_1m_aggressive: bool = False,
        ignition_1m_confirmed: bool = False,
        ignition_1m_cum: bool = False,
        pullback_reclaim_alerts: bool = True,
        intrabar_offsets_s: tuple[float, ...] = (45.0, 95.0, 145.0, 195.0, 245.0, 285.0),
        min_forming_elapsed_s: float = 45.0,
        prefilter: bool = True,
        confirm_watch: bool = True,
        strict_daily_cap: bool = True,
        state_path: str | Path | None = "runs/live_seen_alerts.json",
        alert_log_path: str | Path | None = "runs/live_alerts.jsonl",
        fetcher: Callable[..., tuple[pd.DataFrame, float | None]] | None = None,
        batch_fetcher: Callable[..., dict[str, pd.DataFrame]] = fetch_yfinance_batch,
        price_fetcher: Callable[[str], float | None] = fetch_yfinance_live_price,
        clock: Callable[[], datetime] = now_ist,
    ) -> None:
        self.config = config or StrategyConfig()
        self.explicit_symbols = [s.upper().strip() for s in symbols] if symbols else None
        self.notifier = notifier
        self.dry_run = dry_run
        # If caller explicitly supplies a per-symbol fetcher (e.g. unit tests), default to yahoo_v8 path
        self.feed = "yahoo_v8" if (fetcher is not None and feed == "yfinance") else feed
        self.workers = max(1, int(workers))
        self.batch_size = max(1, int(batch_size))
        self.live_intrabar = bool(live_intrabar)
        self.bar1_ignition = bool(bar1_ignition)
        # ADDITIONAL 1m ignition alerts (opt-in; also honoured via StrategyConfig flags).
        # Isolated dispatch path — never consumes the original 5m daily cap.
        self.ignition_1m_aggressive = bool(ignition_1m_aggressive) or bool(
            getattr(self.config, "enable_1m_ignition_aggressive", False)
        )
        self.ignition_1m_confirmed = bool(ignition_1m_confirmed) or bool(
            getattr(self.config, "enable_1m_ignition_confirmed", False)
        )
        self.ignition_1m_cum = bool(ignition_1m_cum) or bool(
            getattr(self.config, "enable_1m_ignition_cum", False)
        )
        self.pullback_reclaim_alerts = bool(pullback_reclaim_alerts)
        self.intrabar_offsets_s = tuple(sorted(float(x) for x in intrabar_offsets_s if 10.0 <= float(x) <= 295.0))
        self.min_forming_elapsed_s = max(0.0, float(min_forming_elapsed_s))
        self.prefilter = prefilter
        self.confirm_watch = confirm_watch
        self.strict_daily_cap = strict_daily_cap
        self.dedupe = AlertDeduplicator(state_path=state_path)
        self.alert_log_path = Path(alert_log_path) if alert_log_path else None
        self.fetcher = fetcher or fetch_yahoo_chart_bars
        self.batch_fetcher = batch_fetcher
        self.price_fetcher = price_fetcher
        self.clock = clock

        self.universe: list[str] = []
        self.instrument_meta: dict[str, InstrumentMeta] = {}
        self.eligible_symbols: list[str] = []
        self.hot_symbols: set[str] = set()
        self.pullback_watch_symbols: set[str] = set()
        self.daily_contexts: dict[str, dict[str, Any]] = {}
        self.buffers: dict[str, pd.DataFrame] = {}
        self.buffers_1m: dict[str, pd.DataFrame] = {}
        self.prepared_date: date | None = None
        self.session_alerts_fired: int = 0
        self.session_pullback_alerts_fired: int = 0
        self.session_ignition_1m_alerts_fired: int = 0
        self.session_cycles_run: int = 0
        self._stop_event = threading.Event()
        self._alert_lock = threading.Lock()
        self._watch_threads: list[threading.Thread] = []
        self._ignition_1m_threads: list[threading.Thread] = []
        self._ignition_1m_cursor: int = 0  # rotation offset for ALL-mode eligible sweep
        self._ctx_fetch_attempted: set[str] = set()  # symbols with a lazy daily-ctx retry this session
        self._ignition_1m_seen_through: dict[str, pd.Timestamp] = {}  # per-symbol 1m catch-up cursor (latest bar processed)
        self.ignition_1m_rotate_slice: int = 80  # non-hot eligible symbols scanned per 1m poll (ALL mode)
        self._ignition_1m_hot_cursor: int = 0  # rotation offset for capped hot scans
        self.ignition_1m_hot_max_scan: int = 150  # hot symbols scanned per poll before hot rotation kicks in

    def stop(self) -> None:
        self._stop_event.set()

    def load_universe(self) -> list[str]:
        if self.explicit_symbols:
            self.universe = list(dict.fromkeys(self.explicit_symbols))
            log.info("Loaded %d explicit symbols", len(self.universe))
            return self.universe
        if getattr(self.config, "intraday_only_universe", True):
            syms, meta, source = fetch_nse_intraday_universe(
                fallback_file="config/symbols.txt",
                min_price_band_pct=float(getattr(self.config, "min_circuit_band_pct", 10.0)),
            )
            self.universe = syms
            self.instrument_meta = meta
        else:
            syms, source = fetch_nse_all_symbols(fallback_file="config/symbols.txt", intraday_only=False)
            self.universe = syms
            self.instrument_meta = {}
        log.info("Loaded %d NSE symbols from %s", len(self.universe), source)
        return self.universe

    def _fetch_many(
        self,
        symbols: list[str],
        *,
        interval: str,
        period: str,
        yf_batch_size: int,
        timeout: float = 8.0,
    ) -> dict[str, pd.DataFrame]:
        """Fetch OHLCV frames for many symbols using either yfinance batching or yahoo_v8 threads."""

        if not symbols:
            return {}

        results: dict[str, pd.DataFrame] = {}
        if self.feed == "yfinance":
            chunks = _chunked(symbols, yf_batch_size)
            for idx, chunk in enumerate(chunks, start=1):
                if self._stop_event.is_set():
                    break
                got = self.batch_fetcher(chunk, interval=interval, period=period)
                results.update(got)
                if len(chunks) >= 8 and (idx % 5 == 0 or idx == len(chunks)):
                    log.info(
                        "yfinance %s/%s progress: batch %d/%d (%d symbols loaded)",
                        period,
                        interval,
                        idx,
                        len(chunks),
                        len(results),
                    )
            return results

        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="yh-fetch") as pool:
            futs = {
                pool.submit(self.fetcher, sym, interval=interval, range_str=period, timeout=timeout): sym
                for sym in symbols
            }
            for fut in as_completed(futs):
                sym = futs[fut]
                try:
                    df, _ = fut.result()
                except Exception:
                    continue
                if df is not None and len(df) > 0:
                    results[sym] = df
        return results

    def prepare_session(self, session_day: date | None = None) -> int:
        """Run Stage 1 (daily pre-filter) + Stage 2 (5d 5m warmup) for today's session."""

        t0 = time.monotonic()
        today = session_day or self.clock().date()
        if not self.universe:
            self.load_universe()

        log.info(
            "Stage 1 [%s]: Fetching 2mo 1d context for %d symbols...",
            self.feed,
            len(self.universe),
        )
        daily_frames = self._fetch_many(
            self.universe,
            interval="1d",
            period="2mo",
            yf_batch_size=80,
            timeout=8.0,
        )

        daily_ctxs: dict[str, dict[str, Any]] = {}
        eligible: list[str] = []
        for sym in self.universe:
            ddf = daily_frames.get(sym)
            ctx = compute_daily_context_from_daily_bars(ddf, today, self.config) if ddf is not None else None
            if ctx is not None:
                daily_ctxs[sym] = ctx
                # Explicitly named watchlist symbols are ALWAYS eligible: the user
                # explicitly asked to watch them — never silently drop one at the
                # prefilter stage (signals still must pass full qualify gates).
                if (not self.prefilter) or self.explicit_symbols or is_daily_eligible(ctx, self.config):
                    eligible.append(sym)
            elif not self.prefilter or self.explicit_symbols:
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
        log.info("Stage 2 [%s]: Warming up 5d 5m buffers for %d eligible symbols...", self.feed, len(eligible))
        cur_ist = self.clock()
        warm_frames = self._fetch_many(
            eligible,
            interval="5m",
            period="5d",
            yf_batch_size=40,
            timeout=8.0,
        )
        new_buffers: dict[str, pd.DataFrame] = {}
        for sym, idf in warm_frames.items():
            completed = filter_completed_bars(idf, cur_ist, interval_minutes=5)
            if len(completed) > 0:
                new_buffers[sym] = completed

        self.buffers = new_buffers
        self.buffers_1m.clear()  # fresh session: no stale prior-day 1m bars in rolling features
        self.hot_symbols.clear()  # sticky-hot is per-session (re-promoted by today's surges)
        self._ignition_1m_cursor = 0
        self._ignition_1m_hot_cursor = 0
        self._ctx_fetch_attempted.clear()
        self._ignition_1m_seen_through.clear()
        self.pullback_watch_symbols.clear()
        if self.pullback_reclaim_alerts:
            for sym, buf in new_buffers.items():
                if len(buf) >= 2 and pd.Timestamp(buf["timestamp"].iloc[-1]).date() == today:
                    if has_volscan_breakout_today(buf, self.config, daily_context=self.daily_contexts.get(sym)):
                        self.pullback_watch_symbols.add(sym)
                        self.hot_symbols.add(sym)
            if self.pullback_watch_symbols:
                log.info(
                    "Seeded %d existing today Volscan symbols into VP12 pullback watch: %s",
                    len(self.pullback_watch_symbols),
                    sorted(self.pullback_watch_symbols),
                )
        self.prepared_date = today
        log.info(
            "Stage 2 complete in %.1fs: warmed %d / %d symbols ready for next-second polling.",
            time.monotonic() - t1,
            len(new_buffers),
            len(eligible),
        )
        return len(eligible)

    def _append_alert_log(self, sig: Signal, rank: int, latency_s: float | None) -> None:
        if not self.alert_log_path:
            return
        try:
            self.alert_log_path.parent.mkdir(parents=True, exist_ok=True)
            rec = sig.as_dict()
            rec["timestamp"] = sig.timestamp.isoformat()
            rec["daily_rank"] = rank
            rec["latency_s"] = round(latency_s, 2) if latency_s is not None else None
            rec["dispatched_at_ist"] = self.clock().isoformat()
            with self.alert_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
        except Exception as exc:
            log.warning("Could not write alert log %s: %s", self.alert_log_path, exc)

    def _append_pullback_alert_log(self, alert: PullbackAlert) -> None:
        if not self.alert_log_path:
            return
        try:
            self.alert_log_path.parent.mkdir(parents=True, exist_ok=True)
            rec = alert.as_dict()
            rec["type"] = "pullback_alert"
            rec["timestamp"] = alert.timestamp.isoformat()
            rec["signal_time"] = alert.signal_time.isoformat()
            rec["dispatched_at_ist"] = self.clock().isoformat()
            with self.alert_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
        except Exception as exc:
            log.warning("Could not write pullback alert log %s: %s", self.alert_log_path, exc)

    def _dispatch_pullback_alert(
        self,
        alert: PullbackAlert,
        *,
        running_elapsed_s: float | None = None,
    ) -> bool:
        """Deduplicate, log, and dispatch an informational VP12 pullback watch/reclaim alert.

        Strictly informational: NEVER alters V00 signals and NEVER consumes V00's daily trade cap.
        """

        with self._alert_lock:
            if not self.dedupe.first_pullback_alert(alert):
                return False
            self.session_pullback_alerts_fired += 1

        self.pullback_watch_symbols.add(alert.symbol)
        self.hot_symbols.add(alert.symbol)

        dispatch_ts = self.clock()
        self._append_pullback_alert_log(alert)
        msg = format_pullback_alert(
            alert,
            sent_at=dispatch_ts,
            running_elapsed_s=running_elapsed_s,
        )
        print("\n" + msg + "\n", flush=True)

        if self.notifier and not self.dry_run:
            self.notifier.send_async(msg)
        return True

    def _append_ignition_1m_alert_log(self, sig: Signal, latency_s: float | None) -> None:
        if not self.alert_log_path:
            return
        try:
            self.alert_log_path.parent.mkdir(parents=True, exist_ok=True)
            rec = sig.as_dict()
            rec["type"] = "ignition_1m_alert"
            rec["timestamp"] = sig.timestamp.isoformat()
            rec["latency_s"] = round(latency_s, 2) if latency_s is not None else None
            rec["dispatched_at_ist"] = self.clock().isoformat()
            with self.alert_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
        except Exception as exc:
            log.warning("Could not write 1m ignition alert log %s: %s", self.alert_log_path, exc)

    def _dispatch_ignition_1m_alert(
        self,
        sig: Signal,
        *,
        boundary_ist: datetime | None = None,
    ) -> bool:
        """Dispatch an ADDITIONAL 1m ignition alert (aggressive close / confirmed break).

        Strictly additive: isolated deduplication (1 per symbol+track+day), NEVER
        consumes the original V00 daily cap and NEVER blocks original 5m alerts.
        """

        with self._alert_lock:
            if not self.dedupe.first_ignition_1m_alert(sig):
                return False
            self.session_ignition_1m_alerts_fired += 1

        dispatch_ts = self.clock()
        latency_s: float | None = None
        if boundary_ist is not None:
            latency_s = max(0.0, (dispatch_ts - boundary_ist).total_seconds())

        self._append_ignition_1m_alert_log(sig, latency_s)
        msg = format_alert(sig, latency_s=latency_s, sent_at=dispatch_ts)
        print("\n" + msg + "\n", flush=True)

        if self.notifier and not self.dry_run:
            self.notifier.send_async(msg)

        self.hot_symbols.add(sig.symbol)
        return True

    def _dispatch_signal(
        self,
        sig: Signal,
        boundary_ist: datetime | None = None,
        *,
        running_elapsed_s: float | None = None,
    ) -> bool:
        """Deduplicate, enforce daily cap, log JSONL, and dispatch Telegram alert immediately."""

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
            self.session_alerts_fired += 1

        dispatch_ts = self.clock()
        latency_s: float | None = None
        if running_elapsed_s is not None:
            latency_s = -max(0.0, 300.0 - float(running_elapsed_s))
        elif boundary_ist is not None:
            latency_s = max(0.0, (dispatch_ts - boundary_ist).total_seconds())

        self._append_alert_log(sig, rank, latency_s)

        msg = format_alert(
            sig,
            daily_rank=rank,
            max_trades_per_day=self.config.max_trades_per_day,
            latency_s=latency_s if running_elapsed_s is None else None,
            running_elapsed_s=running_elapsed_s,
            sent_at=dispatch_ts,
        )
        print("\n" + msg + "\n", flush=True)

        if self.notifier and not self.dry_run:
            self.notifier.send_async(msg)

        if self.pullback_reclaim_alerts:
            self.pullback_watch_symbols.add(sig.symbol)
            self.hot_symbols.add(sig.symbol)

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
                live_px = self.price_fetcher(sig.symbol)
                if live_px is not None and trigger_px < live_px <= trigger_px * 1.02:
                    if not self.dedupe.first_confirm_trigger(sig):
                        return
                    msg = format_confirm_high_trigger(sig, live_px, sent_at=self.clock())
                    print("\n" + msg + "\n", flush=True)
                    if self.notifier and not self.dry_run:
                        self.notifier.send_async(msg)
                    return
            except Exception:
                pass
            self._stop_event.wait(2.0)

    def _update_hot_status(self, sym: str, eval_buf: pd.DataFrame) -> None:
        """Promote stocks showing >=2.5x surge volume on the latest bar into hot_symbols for Chunk #1 polling.

        Sticky for the session once promoted (cleared in prepare_session): a
        mid-pattern volume dip must never drop a symbol from hot/1m polling
        right when its 1m ignition is completing.
        """

        if sym in self.pullback_watch_symbols:
            self.hot_symbols.add(sym)
            return
        if len(eval_buf) < 6:
            return
        vols = eval_buf["volume"].to_numpy(dtype=float)
        cur_v = vols[-1]
        base_v = float(np.mean(vols[-13:-1])) if len(vols) >= 13 else float(np.mean(vols[:-1]))
        if base_v > 0 and cur_v >= 2.5 * base_v:
            self.hot_symbols.add(sym)

    def _process_symbol_bars(
        self,
        sym: str,
        raw_df: pd.DataFrame | None,
        cur_ist: datetime,
        expected_bar_ts: datetime | None,
        boundary_ist: datetime | None,
        fired: list[Signal],
        pending: list[str],
        *,
        include_forming: bool = False,
    ) -> None:
        if raw_df is None or len(raw_df) == 0:
            if expected_bar_ts is not None:
                pending.append(sym)
            return

        # Commit ONLY strictly completed bars to immutable RAM buffer so half-formed candles never corrupt history.
        completed = filter_completed_bars(raw_df, cur_ist, interval_minutes=5)
        if len(completed) > 0:
            self.buffers[sym] = merge_intraday_bars(self.buffers.get(sym), completed)

        if include_forming:
            scan_df = filter_bars_for_scan(
                raw_df,
                cur_ist,
                interval_minutes=5,
                include_forming=True,
                min_forming_elapsed_s=self.min_forming_elapsed_s,
            )
            if len(scan_df) == 0:
                return
            eval_buf = merge_intraday_bars(self.buffers.get(sym), scan_df)
        else:
            if len(completed) == 0:
                if expected_bar_ts is not None:
                    pending.append(sym)
                return
            eval_buf = self.buffers[sym]

        latest_ts = pd.Timestamp(eval_buf["timestamp"].iloc[-1]).to_pydatetime()
        if expected_bar_ts is not None and latest_ts < expected_bar_ts:
            if not include_forming:
                pending.append(sym)
            return

        self._update_hot_status(sym, eval_buf)

        is_forming_bar = include_forming and (cur_ist - latest_ts).total_seconds() < 300.0
        running_elapsed_s = max(0.0, (cur_ist - latest_ts).total_seconds()) if is_forming_bar else None
        meta = self.instrument_meta.get(sym)
        daily_ctx = self.daily_contexts.get(sym)
        features = compute_live_features(eval_buf, self.config, daily_context=daily_ctx)

        sigs = scan_bars(
            eval_buf,
            self.config,
            daily_context=daily_ctx,
            precomputed_features=features,
            last_bar_only=True,
            is_forming=is_forming_bar,
            running_elapsed_s=running_elapsed_s,
            bar1_ignition=self.bar1_ignition,
            tick_size=meta.tick_size if meta else None,
            security_id=meta.security_id if meta else None,
        )
        for sig in sigs:
            if self._dispatch_signal(sig, boundary_ist=boundary_ist, running_elapsed_s=running_elapsed_s):
                fired.append(sig)

        if self.pullback_reclaim_alerts:
            pb_alerts = scan_pullback_alerts(
                eval_buf,
                self.config,
                daily_context=daily_ctx,
                precomputed_features=features,
                last_bar_only=True,
                is_forming=is_forming_bar,
                tick_size=meta.tick_size if meta else None,
            )
            for pb_alert in pb_alerts:
                self._dispatch_pullback_alert(pb_alert, running_elapsed_s=running_elapsed_s)

    # ------------------------------------------------------------------
    # ADDITIONAL 1m ignition alerts (opt-in; original 5m path above untouched)
    # ------------------------------------------------------------------

    def _find_1m_confirm_trigger(self, eval_buf: pd.DataFrame, setup: Signal) -> Signal | None:
        """Return the triggered alert Signal if the bar right AFTER the ignition bar
        breaks the ignition high (strict next-1m parity with backtest confirm_high),
        else None. Fill mirrors backtest: max(next open, ignition high), gap-guarded."""

        setup_ts = pd.Timestamp(setup.timestamp)
        ts_col = pd.to_datetime(eval_buf["timestamp"])
        hits = np.flatnonzero((ts_col == setup_ts).to_numpy())
        if len(hits) == 0:
            return None
        idx = int(hits[0])
        if idx + 1 >= len(eval_buf):
            return None
        nxt = eval_buf.iloc[idx + 1]
        nxt_high = float(nxt["high"])
        nxt_open = float(nxt["open"])
        sig_high = float(setup.high if setup.high is not None else setup.entry_price or setup.close)
        if nxt_high <= sig_high or nxt_open > sig_high * 1.02:
            return None
        nxt_ts = pd.Timestamp(nxt["timestamp"]).to_pydatetime()
        return dataclass_replace(
            setup,
            timestamp=nxt_ts,
            close=float(nxt["close"]),
            open=float(nxt["open"]),
            high=nxt_high,
            entry_price=max(nxt_open, sig_high),
        )

    def _process_1m_symbol_bars(
        self,
        sym: str,
        raw_df: pd.DataFrame | None,
        cur_ist: datetime,
        fired: list[Signal],
    ) -> None:
        """Evaluate completed 1m bars for one symbol and dispatch ADDITIONAL ignition alerts.

        Aggressive fires when the latest completed 1m bar is the ignition candle
        (entry at its close). Confirmed fires only when the following 1m bar breaks
        the ignition high. Only ignition-track signals are dispatched here — all
        original-track alerts continue to come from the 5m path exclusively.
        """

        if raw_df is None or len(raw_df) == 0:
            return
        completed = filter_completed_bars(raw_df, cur_ist, interval_minutes=1)
        if len(completed) == 0:
            return
        merged = merge_intraday_bars(self.buffers_1m.get(sym), completed)
        if merged is None or len(merged) == 0:
            return
        self.buffers_1m[sym] = merged

        meta = self.instrument_meta.get(sym)
        daily_ctx = self.daily_contexts.get(sym)
        if daily_ctx is None and sym not in self._ctx_fetch_attempted:
            # Startup daily fetch hiccup must not blind the 1m tracks (cum needs
            # recent_daily_vol) all day: one lazy retry on first 1m poll.
            self._ctx_fetch_attempted.add(sym)
            try:
                frames = self.batch_fetcher([sym], interval="1d", period="2mo")
                ddf = frames.get(sym) if frames else None
                if ddf is not None and len(ddf):
                    ctx = compute_daily_context_from_daily_bars(ddf, self.clock().date(), self.config)
                    if ctx is not None:
                        self.daily_contexts[sym] = ctx
                        daily_ctx = ctx
            except Exception:
                pass
        tick_size = meta.tick_size if meta else None
        security_id = meta.security_id if meta else None
        features = compute_live_features(merged, self.config, daily_context=daily_ctx)

        latest_ts = pd.Timestamp(merged["timestamp"].iloc[-1]).to_pydatetime()
        prev_seen = self._ignition_1m_seen_through.get(sym)
        if self.ignition_1m_aggressive or self.ignition_1m_cum:
            # Catch-up dispatch so a lagging poll / rotation gap can never skip
            # the ignition bar: bars arriving since this symbol's previous visit
            # are always offered (isolated dedupe caps it at 1/day/track) with
            # true latency printed. The cumulative-grind track
            # (ignition_1m_cum_close) rides the same scan/dispatch path.
            agg_sigs = scan_bars(
                merged,
                self.config,
                daily_context=daily_ctx,
                precomputed_features=features,
                is_forming=False,
                ignition_1m_aggressive=self.ignition_1m_aggressive,
                ignition_1m_confirmed=False,
                ignition_1m_cum=self.ignition_1m_cum,
                tick_size=tick_size,
                security_id=security_id,
            )
            for sig in agg_sigs:
                if sig.track not in ("ignition_1m_close", "ignition_1m_cum_close"):
                    continue
                if prev_seen is not None:
                    # Revisited symbol: only bars newer than the previous visit
                    # are fresh (a fixed recency window would permanently
                    # discard ignitions from a ~15-min rotation gap).
                    if pd.Timestamp(sig.timestamp) <= prev_seen:
                        continue
                elif sig.timestamp < latest_ts - timedelta(minutes=10):
                    # First visit today (or --once): bounded recency window so a
                    # stale all-day frame cannot blast hours-old ignitions.
                    continue
                boundary = sig.timestamp + timedelta(minutes=1)
                if self._dispatch_ignition_1m_alert(sig, boundary_ist=boundary):
                    fired.append(sig)

        if self.ignition_1m_confirmed:
            conf_sigs = scan_bars(
                merged,
                self.config,
                daily_context=daily_ctx,
                precomputed_features=features,
                ignition_1m_aggressive=False,
                ignition_1m_confirmed=True,
                ignition_1m_cum=False,
                tick_size=tick_size,
                security_id=security_id,
            )
            for setup in conf_sigs:
                if setup.track != "ignition_1m_confirm_high":
                    continue
                if prev_seen is None and setup.timestamp < latest_ts - timedelta(minutes=10):
                    continue
                triggered = self._find_1m_confirm_trigger(merged, setup)
                if triggered is None:
                    continue
                if prev_seen is not None and pd.Timestamp(triggered.timestamp) <= prev_seen:
                    continue
                boundary = triggered.timestamp + timedelta(minutes=1)
                if self._dispatch_ignition_1m_alert(triggered, boundary_ist=boundary):
                    fired.append(triggered)

        # Advance the catch-up cursor only after successful processing: if a
        # section above raised, the next visit re-offers the same bars (dedupe
        # suppresses repeats) instead of skipping them permanently.
        self._ignition_1m_seen_through[sym] = pd.Timestamp(latest_ts)

    def scan_ignition_1m_once(
        self,
        symbols: list[str] | None = None,
    ) -> tuple[list[Signal], list[str]]:
        """One 1m polling pass. Returns (fired_signals, target_symbols).

        Target coverage (never miss an alert):
        - Explicit watchlist: ALL eligible symbols every poll (watchlists are small).
        - ALL-universe mode: every hot symbol every poll PLUS a rotating slice of
          the remaining eligible symbols, so the full eligible universe is swept
          every few minutes even if a symbol was never promoted hot by the 5m path
          (a 1m grind can ignite before any 5m bar shows a 2.5x surge).
        """

        if not (self.ignition_1m_aggressive or self.ignition_1m_confirmed or self.ignition_1m_cum):
            return [], []
        if symbols:
            targets = list(symbols)
        elif self.explicit_symbols:
            targets = list(self.eligible_symbols)
        else:
            hot = sorted(self.hot_symbols)
            rest = [s for s in self.eligible_symbols if s not in self.hot_symbols]
            targets = []
            # Sticky-hot grows all session; cap per-poll hot fetches (rotating when
            # exceeded) so poll latency/throttling can never starve the 30s cycle.
            # A capped hot symbol is still swept every ceil(len/150) polls (~90s).
            n_hot_max = max(1, int(self.ignition_1m_hot_max_scan))
            if len(hot) <= n_hot_max:
                targets.extend(hot)
            elif hot:
                hstart = self._ignition_1m_hot_cursor % len(hot)
                targets.extend(hot[(hstart + k) % len(hot)] for k in range(min(n_hot_max, len(hot))))
                self._ignition_1m_hot_cursor = (hstart + n_hot_max) % len(hot)
            if rest:
                n_rot = max(1, int(self.ignition_1m_rotate_slice))
                start = self._ignition_1m_cursor % len(rest)
                rot = [rest[(start + k) % len(rest)] for k in range(min(n_rot, len(rest)))]
                self._ignition_1m_cursor = (start + n_rot) % len(rest)
                targets.extend(rot)
        fired: list[Signal] = []
        if not targets:
            return fired, targets

        def _fetch(sym: str) -> tuple[str, pd.DataFrame | None]:
            try:
                df, _live_px = self.fetcher(sym, interval="1m", range_str="1d", timeout=5.0)
            except Exception:
                return sym, None
            return sym, df

        # Serial merge/dispatch per symbol; only the network fetch is parallel.
        fetched: list[tuple[str, pd.DataFrame | None]] = []
        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="ign1m-fetch") as pool:
            futs = {pool.submit(_fetch, s): s for s in targets}
            for fut in as_completed(futs):
                try:
                    fetched.append(fut.result())
                except Exception:
                    continue
        cur_ist = self.clock()
        for sym, df in fetched:
            try:
                self._process_1m_symbol_bars(sym, df, cur_ist, fired)
            except Exception as exc:
                # One bad symbol/frame must never skip the remaining targets.
                log.warning("1m ignition processing failed for %s: %s", sym, exc)
                continue
        return fired, targets

    def _run_ignition_1m_loop(self) -> None:
        """Background ~30s polling thread for ADDITIONAL 1m ignition alerts.

        Runs only while opted in; respects the same entry window / lunch skip as the
        original tracks and exits cleanly on stop(). Targets: hot symbols first
        (see scan_ignition_1m_once target resolution)."""

        while not self._stop_event.is_set():
            try:
                cur = self.clock()
                if is_nse_market_hours(cur) and is_bar_in_active_entry_window(
                    cur - timedelta(minutes=1), self.config
                ):
                    fired, targets = self.scan_ignition_1m_once()
                    if fired:
                        log.info(
                            "1m ignition alerts fired: %d (targets=%d)",
                            len(fired),
                            len(targets),
                        )
            except Exception as exc:
                log.warning("1m ignition poll error: %s", exc)
            self._stop_event.wait(30.0)

    def _prioritized_chunks(self, target_syms: list[str]) -> list[list[str]]:
        """Put hot surging symbols into tiny fast Chunk #1 (~0.5s), then batch remaining symbols."""

        hot = [s for s in target_syms if s in self.hot_symbols]
        cold = [s for s in target_syms if s not in self.hot_symbols]
        chunks: list[list[str]] = []
        if hot:
            chunks.extend(_chunked(hot, min(25, self.batch_size)))
        if cold:
            chunks.extend(_chunked(cold, self.batch_size))
        return chunks

    def scan_once(
        self,
        symbols: list[str] | None = None,
        *,
        expected_bar_ts: datetime | None = None,
        boundary_ist: datetime | None = None,
        include_forming: bool = False,
    ) -> tuple[list[Signal], list[str]]:
        """Poll symbols (hot surging symbols first!), evaluate immediately, and fire Telegram alerts.

        Returns (fired_signals, pending_symbols_missing_expected_bar).
        """

        target_syms = list(symbols) if symbols is not None else list(self.eligible_symbols)
        if not target_syms:
            return [], []

        cur_ist = self.clock()
        fired: list[Signal] = []
        pending: list[str] = []

        if self.feed == "yfinance":
            chunks = self._prioritized_chunks(target_syms)
            for chunk in chunks:
                if self._stop_event.is_set():
                    break
                try:
                    batch_data = self.batch_fetcher(chunk, interval="5m", period="1d")
                except Exception as exc:
                    # One failed chunk must not abort the whole poll: queue its
                    # symbols for the boundary-cycle retry passes and move on.
                    log.warning("Batch fetch failed for chunk of %d symbols: %s", len(chunk), exc)
                    if expected_bar_ts is not None:
                        pending.extend(chunk)
                    continue
                for sym in chunk:
                    try:
                        self._process_symbol_bars(
                            sym,
                            batch_data.get(sym),
                            cur_ist,
                            expected_bar_ts,
                            boundary_ist,
                            fired,
                            pending,
                            include_forming=include_forming,
                        )
                    except Exception as exc:
                        # Per-symbol isolation: one bad frame must never skip the
                        # remaining symbols this cycle (live scan is last-bar-only,
                        # so an abort here would permanently miss their alerts).
                        log.warning("5m scan failed for %s: %s", sym, exc)
                        if expected_bar_ts is not None:
                            pending.append(sym)
            return fired, pending

        # Prioritize hot symbols first for yahoo_v8 thread pool too
        ordered_syms = [s for s in target_syms if s in self.hot_symbols] + [s for s in target_syms if s not in self.hot_symbols]

        def _fetch_one(sym: str) -> tuple[str, pd.DataFrame]:
            df, _ = self.fetcher(sym, interval="5m", range_str="1d", timeout=5.0)
            return sym, df

        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="yh-poll") as pool:
            futs = [pool.submit(_fetch_one, sym) for sym in ordered_syms]
            for fut in as_completed(futs):
                try:
                    sym, raw_df = fut.result()
                except Exception:
                    continue
                try:
                    self._process_symbol_bars(
                        sym,
                        raw_df,
                        cur_ist,
                        expected_bar_ts,
                        boundary_ist,
                        fired,
                        pending,
                        include_forming=include_forming,
                    )
                except Exception as exc:
                    log.warning("5m scan failed for %s: %s", sym, exc)
                    if expected_bar_ts is not None:
                        pending.append(sym)

        return fired, pending

    def run_boundary_cycle(
        self,
        boundary_ist: datetime,
        retry_offsets_s: tuple[float, ...] = (0.3, 2.5, 6.0, 12.0),
    ) -> list[Signal]:
        """Run immediate +0.3s close scan (hot symbols first!), then fast retries for Yahoo-lagging symbols."""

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
                include_forming=False,
            )
            all_fired.extend(fired)
            elapsed = time.monotonic() - t_start
            log.info(
                "Candle %s close pass #%d (+%.1fs): scanned in %.2fs | alerts=%d | pending=%d | hot=%d",
                expected_bar_ts.strftime("%H:%M"),
                pass_idx,
                (self.clock() - boundary_ist).total_seconds(),
                elapsed,
                len(fired),
                len(pending),
                len(self.hot_symbols),
            )

        self.session_cycles_run += 1
        return all_fired

    def check_nse_holiday(self, today: date) -> bool:
        """Probe 5 liquid NSE bellwethers after 09:35 IST; True iff feed responded with 0 bars for today."""

        try:
            frames = self._fetch_many(
                list(NSE_HOLIDAY_BELLWETHERS),
                interval="5m",
                period="1d",
                yf_batch_size=5,
                timeout=6.0,
            )
        except Exception as exc:
            log.warning("Holiday probe fetch failed (%s); assuming market open", exc)
            return False
        if not frames:
            return False  # Network hiccup — do not falsely treat as holiday
        for df in frames.values():
            if len(df) > 0:
                latest_day = pd.Timestamp(df["timestamp"].iloc[-1]).date()
                if latest_day == today:
                    return False
        return True

    def _should_stop_session(
        self,
        cur_ist: datetime,
        started_monotonic: float,
        stop_after_ist: str | None,
        max_runtime_minutes: int | None,
    ) -> str | None:
        if stop_after_ist and cur_ist.strftime("%H:%M") >= stop_after_ist:
            return f"reached --stop-after-ist {stop_after_ist} IST"
        if max_runtime_minutes is not None and max_runtime_minutes > 0:
            elapsed_min = (time.monotonic() - started_monotonic) / 60.0
            if elapsed_min >= max_runtime_minutes:
                return f"reached --max-runtime-minutes {max_runtime_minutes}m"
        return None

    def run_forever(
        self,
        send_startup_ping: bool = True,
        *,
        stop_after_ist: str | None = None,
        max_runtime_minutes: int | None = None,
        exit_when_closed: bool = True,
    ) -> None:
        """IST market-hours live loop synchronized to every 5m candle close (+1s).

        When exit_when_closed=True (default), exits immediately whenever NSE is outside
        Mon-Fri 08:45-15:35 IST (pre-market warmup + regular market hours) instead of
        looping overnight. Pass exit_when_closed=False (--wait-for-open) for a 24/7 daemon.
        """

        started_monotonic = time.monotonic()

        def _handle_sig(signum, _frame):
            log.info("Received signal %s; shutting down live scanner cleanly...", signum)
            self.stop()

        try:
            py_signal.signal(py_signal.SIGINT, _handle_sig)
            py_signal.signal(py_signal.SIGTERM, _handle_sig)
        except ValueError:
            pass  # Not on main thread

        cur0 = self.clock()
        if exit_when_closed and not is_nse_session_or_premarket(cur0):
            log.info(
                "NSE market is CLOSED (%s IST). Cancelling/exiting immediately (pass --wait-for-open for 24/7 daemon).",
                cur0.strftime("%Y-%m-%d %H:%M:%S"),
            )
            if self.notifier:
                self.notifier.close()
            return

        stop_reason = self._should_stop_session(cur0, started_monotonic, stop_after_ist, max_runtime_minutes)
        if stop_reason:
            log.info("Exiting before warmup: %s.", stop_reason)
            if self.notifier:
                self.notifier.close()
            return

        try:
            self.load_universe()
            self.prepare_session()
        except Exception as exc:
            # Transient startup fetch failure must not kill the shift: prepared_date
            # stays unset, so the loop retries preparation at the 09:05 IST refresh.
            log.error("Initial session preparation failed (%s); will retry at 09:05 IST refresh.", exc)

        shift_note = f" | Stop: {stop_after_ist} IST" if stop_after_ist else ""
        mode_note = (
            f"Running-candle intrabar alerts ON (+{int(self.min_forming_elapsed_s)}s into bar) + +0.3s close sync"
            if self.live_intrabar
            else "Completed-candle +0.3s close sync (hot symbols first)"
        )
        sl_cap_note = (
            f"Hybrid {self.config.max_sl_pct * 100:.1f}% SL Cap"
            if self.config.max_sl_pct
            else "Candle-Low SL"
        )
        uni_note = (
            f"Intraday-Only NSE EQ (>={self.config.min_circuit_band_pct:g}% band, no T2T/ASM/GSM)"
            if getattr(self.config, "intraday_only_universe", True)
            else "NSE EQ"
        )
        bar1_note = " + Bar-1 Ignition (VWAP<=2.5%)" if self.bar1_ignition else ""
        _ign_parts = []
        if self.ignition_1m_aggressive:
            _ign_parts.append("1m Aggressive Close")
        if self.ignition_1m_confirmed:
            _ign_parts.append("1m Confirmed Next-High")
        if self.ignition_1m_cum:
            _ign_parts.append("1m Cumulative Grind")
        ign_note = f" + {' + '.join(_ign_parts)} [ADDITIONAL, cap-isolated]" if _ign_parts else ""
        pb_note = " + 2nd-Chance Pullback Watch/Reclaim [INFO VP12]" if self.pullback_reclaim_alerts else ""
        startup_msg = (
            f"🟢 NSE Massive-Volume Live Scanner ONLINE ({self.feed} 5m)\n"
            f"Universe: {len(self.universe)} {uni_note} -> {len(self.eligible_symbols)} daily-eligible today\n"
            f"Tracks: Track A (Early 2-Bar) + Track B (Core Confirm-High){bar1_note}{ign_note}{pb_note} | {sl_cap_note} | EOD {self.config.eod_time or '15:10'}\n"
            f"Window: {self.config.entry_start_time}-{self.config.entry_end_time} IST "
            f"{'(no 12:30-13:30 lunch)' if self.config.skip_lunch_window else ''} | "
            f"Max/day: {self.config.max_trades_per_day}{shift_note}\n"
            f"Latency: {mode_note} with instant async Telegram dispatch."
        )
        print(startup_msg, flush=True)
        if send_startup_ping and self.notifier and not self.dry_run:
            self.notifier.send_async(startup_msg)

        # ADDITIONAL 1m ignition polling thread (opt-in only; original 5m loop untouched)
        if self.ignition_1m_aggressive or self.ignition_1m_confirmed or self.ignition_1m_cum:
            t_ign = threading.Thread(
                target=self._run_ignition_1m_loop,
                daemon=True,
                name="ignition-1m",
            )
            t_ign.start()
            self._ignition_1m_threads.append(t_ign)
            log.info("1m ignition polling thread started (targets: hot symbols / explicit watchlist).")

        exit_reason = "shutdown signal"
        holiday_checked_date: date | None = None
        while not self._stop_event.is_set():
            cur = self.clock()
            stop_reason = self._should_stop_session(cur, started_monotonic, stop_after_ist, max_runtime_minutes)
            if stop_reason:
                exit_reason = stop_reason
                log.info("Session complete (%s).", stop_reason)
                break

            # Refresh daily pre-filter every new trading morning around 09:05 IST
            if cur.weekday() < 5 and cur.date() != self.prepared_date and cur.strftime("%H:%M") >= "09:05":
                try:
                    self.prepare_session(cur.date())
                except Exception as exc:
                    log.error("Daily session preparation failed: %s", exc)
                    self._stop_event.wait(30.0)
                    continue

            if not is_nse_market_hours(cur):
                if exit_when_closed and not is_nse_session_or_premarket(cur):
                    exit_reason = f"NSE market closed ({cur.strftime('%H:%M IST')})"
                    log.info("NSE market is CLOSED (%s IST). Exiting immediately.", cur.strftime("%Y-%m-%d %H:%M:%S"))
                    break
                # Short pre-market window (08:45-09:15 IST): sleep cleanly once until 09:15 open
                if cur.weekday() < 5 and "08:45" <= cur.strftime("%H:%M") < "09:15":
                    open_ist = cur.replace(hour=9, minute=15, second=0, microsecond=0)
                    wait_open_s = max(1.0, (open_ist - cur).total_seconds())
                    log.info(
                        "Pre-market warmup ready (%s IST). Waiting %.0fs for NSE 09:15 IST open...",
                        cur.strftime("%H:%M:%S"),
                        wait_open_s,
                    )
                    self._stop_event.wait(wait_open_s)
                    continue
                log.info("Outside NSE market hours (%s IST). Sleeping 30s...", cur.strftime("%Y-%m-%d %H:%M:%S"))
                self._stop_event.wait(30.0)
                continue

            # Once after 09:35 IST on any weekday, verify NSE is actually open (catches weekday NSE holidays!)
            if exit_when_closed and holiday_checked_date != cur.date() and cur.strftime("%H:%M") >= "09:35":
                holiday_checked_date = cur.date()
                if self.check_nse_holiday(cur.date()):
                    exit_reason = f"NSE exchange holiday ({cur.strftime('%Y-%m-%d')} — 0/5 bellwethers trading)"
                    log.info("NSE exchange holiday detected (%s). Exiting cleanly.", cur.strftime("%Y-%m-%d"))
                    break

            boundary = next_5m_boundary(cur)
            if stop_after_ist and boundary.strftime("%H:%M") > stop_after_ist:
                exit_reason = f"next boundary {boundary.strftime('%H:%M')} > --stop-after-ist {stop_after_ist} IST"
                log.info("Session complete (%s).", exit_reason)
                break

            expected_bar_ts = boundary - timedelta(minutes=5)
            is_active_bar = is_bar_in_active_entry_window(expected_bar_ts, self.config)

            # Live running-candle intrabar scans: catches explosive breakouts BEFORE candle close!
            if is_active_bar and self.live_intrabar and self.intrabar_offsets_s:
                for offset_s in self.intrabar_offsets_s:
                    if self._stop_event.is_set():
                        break
                    checkpoint = expected_bar_ts + timedelta(seconds=offset_s)
                    # Leave >=8s buffer before close so +0.3s close pass fires right on time
                    if checkpoint > boundary - timedelta(seconds=8):
                        continue
                    now_t = self.clock()
                    if checkpoint <= now_t - timedelta(seconds=5):
                        continue
                    wait_cp = (checkpoint - now_t).total_seconds()
                    if wait_cp > 0.2:
                        self._stop_event.wait(wait_cp)
                    if self._stop_event.is_set():
                        break
                    try:
                        t_ib = time.monotonic()
                        fired_ib, _ = self.scan_once(
                            expected_bar_ts=expected_bar_ts,
                            boundary_ist=boundary,
                            include_forming=True,
                        )
                        log.info(
                            "Running candle %s (+%ds): scanned in %.2fs | live_alerts=%d | hot=%d",
                            expected_bar_ts.strftime("%H:%M"),
                            int(offset_s),
                            time.monotonic() - t_ib,
                            len(fired_ib),
                            len(self.hot_symbols),
                        )
                    except Exception as exc:
                        log.warning("Intrabar scan error (%s +%ds): %s", expected_bar_ts.strftime("%H:%M"), int(offset_s), exc)

            if self._stop_event.is_set():
                break

            wait_s = (boundary - self.clock()).total_seconds()
            if wait_s > 0.2:
                log.info(
                    "Waiting %.1fs for %s IST candle close (%d eligible, %d hot)...",
                    wait_s,
                    boundary.strftime("%H:%M"),
                    len(self.eligible_symbols),
                    len(self.hot_symbols),
                )
                self._stop_event.wait(wait_s)
            if self._stop_event.is_set():
                break

            # Save Yahoo API budget outside configured entry window (e.g. 09:15-09:55 opening noise or 12:30-13:25 lunch).
            # Exception: when optional VP12 pullback alerts are enabled, continue lightweight polling of already-watched
            # Volscan breakout symbols (1-3 stocks) through 14:50 IST so lunch/late-session reclaims aren't missed.
            if not is_active_bar:
                bar_hm = expected_bar_ts.strftime("%H:%M")
                if (
                    self.pullback_reclaim_alerts
                    and self.pullback_watch_symbols
                    and "10:00" <= bar_hm <= "14:50"
                ):
                    try:
                        watch_list = sorted(self.pullback_watch_symbols)
                        self.scan_once(
                            symbols=watch_list,
                            expected_bar_ts=expected_bar_ts,
                            boundary_ist=boundary,
                            include_forming=False,
                        )
                        log.info(
                            "Pullback-watch poll (%s IST, outside V00 window): checked %d Volscan symbols.",
                            bar_hm,
                            len(watch_list),
                        )
                    except Exception as exc:
                        log.warning("Pullback-watch poll error (%s): %s", bar_hm, exc)
                else:
                    log.info(
                        "Candle %s IST outside active window (%s-%s%s); skipping poll.",
                        bar_hm,
                        self.config.entry_start_time,
                        self.config.entry_end_time,
                        " ex-lunch" if self.config.skip_lunch_window else "",
                    )
                continue

            try:
                self.run_boundary_cycle(boundary)
            except Exception as exc:
                log.error("Error in boundary scan cycle %s: %s", boundary.strftime("%H:%M"), exc)
                self._stop_event.wait(5.0)

        if (stop_after_ist or max_runtime_minutes) and send_startup_ping and self.notifier and not self.dry_run:
            end_msg = (
                f"🔵 NSE Live Scanner Shift Complete ({self.clock().strftime('%H:%M IST')})\n"
                f"Reason: {exit_reason} | 5m Cycles: {self.session_cycles_run} | Alerts Fired: {self.session_alerts_fired}"
            )
            print(end_msg, flush=True)
            self.notifier.send_async(end_msg)

        if self.notifier:
            self.notifier.close()
