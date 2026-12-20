from __future__ import annotations

from pathlib import Path

import pandas as pd

IST = "Asia/Kolkata"


def to_yahoo_ticker(symbol: str) -> str:
    """Convert an NSE symbol like SIGACHI to Yahoo's SIGACHI.NS form."""

    s = str(symbol).strip().upper()
    if s.endswith(".NS") or s.endswith(".BO"):
        return s
    return f"{s}.NS"


def from_yahoo_ticker(ticker: str) -> str:
    """Convert Yahoo ticker SIGACHI.NS back to NSE symbol SIGACHI."""

    s = str(ticker).strip().upper()
    for suffix in (".NS", ".BO"):
        if s.endswith(suffix):
            return s[: -len(suffix)]
    return s


def normalize_history(frame: pd.DataFrame, ticker: str, timeframe: str) -> pd.DataFrame:
    """Normalize a yfinance history frame to the scanner CSV schema.

    Input: DatetimeIndex (tz-aware IST or UTC) with Open/High/Low/Close/Volume.
    Output: timestamp,symbol,timeframe,open,high,low,close,volume with naive IST
    candle-start timestamps.
    """

    if frame is None or len(frame) == 0:
        return pd.DataFrame(
            columns=["timestamp", "symbol", "timeframe", "open", "high", "low", "close", "volume"]
        )
    out = frame.copy()
    # yfinance returns tz-aware index; convert to IST then drop tz for CSV.
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is None:
        idx = idx.tz_localize(IST)
    else:
        idx = idx.tz_convert(IST)
    idx = idx.tz_localize(None)
    out.index = idx
    symbol = from_yahoo_ticker(ticker)
    result = pd.DataFrame(
        {
            "timestamp": out.index,
            "symbol": symbol,
            "timeframe": timeframe,
            "open": pd.to_numeric(out["Open"], errors="coerce"),
            "high": pd.to_numeric(out["High"], errors="coerce"),
            "low": pd.to_numeric(out["Low"], errors="coerce"),
            "close": pd.to_numeric(out["Close"], errors="coerce"),
            "volume": pd.to_numeric(out["Volume"], errors="coerce"),
        }
    )
    result = result.dropna(subset=["open", "high", "low", "close", "volume"])
    result = result.sort_values("timestamp").reset_index(drop=True)
    return result


def download_yahoo_history(
    tickers: list[str], start: str, end: str, interval: str, out_path: str
) -> pd.DataFrame:
    """Download Yahoo Finance history for NSE symbols and save to CSV.

    Yahoo intraday history is limited (roughly 30 days for 1m, 60 days for 5m)
    and NSE quotes are delayed, so this is for backtest research only — not for
    live breakout alerts. Requires: pip install -e '.[yahoo]'
    """

    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError(
            "yfinance is not installed. Run: pip install -e '.[yahoo]'"
        ) from exc

    frames: list[pd.DataFrame] = []
    errors: list[str] = []
    for symbol in tickers:
        yahoo_ticker = to_yahoo_ticker(symbol)
        ticker_obj = yf.Ticker(yahoo_ticker)
        try:
            hist = ticker_obj.history(start=start, end=end, interval=interval, auto_adjust=False)
        except Exception as exc:
            msg = f"{yahoo_ticker}: {exc}"
            errors.append(msg)
            print(f"Warning: Yahoo download failed for {msg}")
            continue
        normalized = normalize_history(hist, yahoo_ticker, interval)
        if len(normalized) == 0:
            print(f"Warning: no Yahoo rows returned for {yahoo_ticker} ({start} to {end}, {interval})")
            continue
        frames.append(normalized)
    if not frames:
        detail = f" Last error: {errors[-1]}" if errors else ""
        raise RuntimeError(
            f"No Yahoo history returned for {tickers} ({start} to {end}, {interval}).{detail} "
            "Check network access to Yahoo Finance, symbol spelling, and interval lookback limits "
            "(Yahoo caps 1m at ~7d/request, 5m/15m at ~60d, 1h at ~730d; 1d supports 5+ years)."
        )
    combined = pd.concat(frames, ignore_index=True).sort_values(
        ["symbol", "timeframe", "timestamp"]
    ).reset_index(drop=True)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out, index=False)
    return combined
