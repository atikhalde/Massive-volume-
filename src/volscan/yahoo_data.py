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


def stream_yahoo_history_to_csv(
    tickers: list[str],
    start: str,
    end: str,
    interval: str,
    out_path: str,
    batch_size: int | None = None,
) -> dict:
    """Download Yahoo Finance history in batches and stream directly to CSV (low RAM).

    Ideal for full-NSE 5m intraday downloads (~2,000+ symbols). Returns summary dict:
    {"rows": int, "symbols": int, "path": Path, "sample": pd.DataFrame}.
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

    if batch_size is None or batch_size <= 0:
        batch_size = 40 if interval in ("1m", "2m", "5m", "15m", "30m") else 80

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    step = max(1, int(batch_size))
    total_batches = (len(clean_tickers) + step - 1) // step
    total_rows = 0
    downloaded_symbols = 0
    wrote_header = False
    sample_df = pd.DataFrame()
    errors: list[str] = []

    for b_idx in range(0, len(clean_tickers), step):
        batch = clean_tickers[b_idx : b_idx + step]
        batch_num = (b_idx // step) + 1
        yahoo_batch = [to_yahoo_ticker(s) for s in batch]
        batch_frames: list[pd.DataFrame] = []

        if len(yahoo_batch) == 1:
            yt = yahoo_batch[0]
            try:
                hist = yf.Ticker(yt).history(
                    start=start, end=end, interval=interval, auto_adjust=False
                )
                norm = normalize_history(hist, yt, interval)
                if len(norm) > 0:
                    batch_frames.append(norm)
            except Exception as exc:
                errors.append(f"{yt}: {exc}")
                print(f"Warning: Yahoo download failed for {yt}: {exc}")
        else:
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

            if isinstance(raw.columns, pd.MultiIndex):
                top_levels = set(raw.columns.get_level_values(0))
                for yt in yahoo_batch:
                    if yt not in top_levels:
                        continue
                    norm = normalize_history(raw[yt], yt, interval)
                    if len(norm) > 0:
                        batch_frames.append(norm)
            else:
                norm = normalize_history(raw, yahoo_batch[0], interval)
                if len(norm) > 0:
                    batch_frames.append(norm)
            del raw

        if batch_frames:
            chunk = pd.concat(batch_frames, ignore_index=True)
            chunk.to_csv(out, mode="a", header=not wrote_header, index=False)
            wrote_header = True
            if sample_df.empty:
                sample_df = chunk.head(10).copy()
            total_rows += len(chunk)
            downloaded_symbols += len(batch_frames)
            del chunk, batch_frames

        if total_batches > 1:
            print(
                f"Batch {batch_num}/{total_batches}: {downloaded_symbols} symbols / {total_rows} bars saved",
                flush=True,
            )

    if total_rows == 0:
        detail = f" Last error: {errors[-1]}" if errors else ""
        raise RuntimeError(
            f"No Yahoo history returned for {len(clean_tickers)} symbol(s) ({start} to {end}, {interval}).{detail} "
            "Check network access to Yahoo Finance, symbol spelling, and interval lookback limits "
            "(Yahoo caps 1m at ~7d/request, 5m/15m at ~60d, 1h at ~730d; 1d supports 5+ years)."
        )

    return {
        "rows": total_rows,
        "symbols": downloaded_symbols,
        "path": out,
        "sample": sample_df,
    }


def download_yahoo_history(
    tickers: list[str],
    start: str,
    end: str,
    interval: str,
    out_path: str,
    batch_size: int = 80,
) -> pd.DataFrame:
    """Download Yahoo Finance history for NSE symbols (batched) and save to CSV."""
    stream_yahoo_history_to_csv(
        tickers=tickers,
        start=start,
        end=end,
        interval=interval,
        out_path=out_path,
        batch_size=batch_size,
    )
    return pd.read_csv(out_path)
