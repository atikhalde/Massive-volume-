from __future__ import annotations

from pathlib import Path

import pandas as pd

IST = "Asia/Kolkata"


def to_yahoo_ticker(symbol: str) -> str:
    """Convert an NSE symbol like SIGACHI to Yahoo's SIGACHI.NS form."""

    s = str(symbol).strip().upper()
    if s.endswith((".NS", ".BO")):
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

    cols = ["timestamp", "symbol", "timeframe", "open", "high", "low", "close", "volume"]
    if frame is None or len(frame) == 0:
        return pd.DataFrame(columns=cols)
    out = frame.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(set(out.columns)):
        return pd.DataFrame(columns=cols)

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
    tickers: list[str],
    start: str,
    end: str,
    interval: str,
    out_path: str,
    batch_size: int = 80,
) -> pd.DataFrame:
    """Download Yahoo Finance history for NSE symbols (batched) and save to CSV.

    Yahoo intraday history is limited (roughly 7d/request for 1m, 60d for 5m/15m,
    730d for 1h; 1d supports 5+ years) and NSE quotes are delayed, so this is for
    backtest research only — not for live breakout alerts.
    Requires: pip install -e '.[yahoo]'
    """

    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError(
            "yfinance is not installed. Run: pip install -e '.[yahoo]'"
        ) from exc

    clean_tickers = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
    if not clean_tickers:
        raise RuntimeError("No tickers supplied")

    frames: list[pd.DataFrame] = []
    errors: list[str] = []
    step = max(1, int(batch_size))
    total_batches = (len(clean_tickers) + step - 1) // step

    for b_idx in range(0, len(clean_tickers), step):
        batch = clean_tickers[b_idx : b_idx + step]
        batch_num = (b_idx // step) + 1
        yahoo_batch = [to_yahoo_ticker(s) for s in batch]

        if len(yahoo_batch) == 1:
            yt = yahoo_batch[0]
            try:
                hist = yf.Ticker(yt).history(
                    start=start, end=end, interval=interval, auto_adjust=False
                )
                norm = normalize_history(hist, yt, interval)
                if len(norm) > 0:
                    frames.append(norm)
            except Exception as exc:
                errors.append(f"{yt}: {exc}")
                print(f"Warning: Yahoo download failed for {yt}: {exc}")
            continue

        try:
            raw = yf.download(
                tickers=yahoo_batch,
                start=start,
                end=end,
                interval=interval,
                auto_adjust=False,
                group_by="ticker",
                threads=True,
                progress=False,
            )
        except Exception as exc:
            errors.append(f"batch {batch_num}: {exc}")
            print(f"Warning: Yahoo batch {batch_num}/{total_batches} failed: {exc}")
            continue

        if raw is None or len(raw) == 0:
            print(f"Warning: Yahoo batch {batch_num}/{total_batches} returned 0 rows")
            continue

        batch_ok = 0
        if isinstance(raw.columns, pd.MultiIndex):
            top_levels = set(raw.columns.get_level_values(0))
            for yt in yahoo_batch:
                if yt not in top_levels:
                    continue
                sub = raw[yt]
                norm = normalize_history(sub, yt, interval)
                if len(norm) > 0:
                    frames.append(norm)
                    batch_ok += 1
        else:
            norm = normalize_history(raw, yahoo_batch[0], interval)
            if len(norm) > 0:
                frames.append(norm)
                batch_ok += 1

        print(
            f"Batch {batch_num}/{total_batches}: downloaded {batch_ok}/{len(yahoo_batch)} symbols",
            flush=True,
        )

    if not frames:
        detail = f" Last error: {errors[-1]}" if errors else ""
        raise RuntimeError(
            f"No Yahoo history returned for {len(clean_tickers)} symbol(s) ({start} to {end}, {interval}).{detail} "
            "Check network access to Yahoo Finance, symbol spelling, and interval lookback limits "
            "(Yahoo caps 1m at ~7d/request, 5m/15m at ~60d, 1h at ~730d; 1d supports 5+ years)."
        )

    combined = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["symbol", "timeframe", "timestamp"])
        .reset_index(drop=True)
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out, index=False)
    return combined
