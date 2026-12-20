from __future__ import annotations

import io
import time
import urllib.request
from pathlib import Path

import pandas as pd

NSE_EQUITY_URLS = (
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}


def load_symbols_file(path: str | Path) -> list[str]:
    """Read NSE symbols from a text file (one symbol per line, ignoring # comments)."""
    p = Path(path)
    if not p.exists():
        return []
    syms = [
        line.strip().upper()
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    return list(dict.fromkeys(syms))


def parse_nse_equity_csv(csv_text: str) -> list[str]:
    """Parse NSE EQUITY_L.csv text and return clean EQ-series NSE symbols."""
    df = pd.read_csv(io.StringIO(csv_text))
    df.columns = [str(c).strip().upper() for c in df.columns]
    if "SYMBOL" not in df.columns:
        raise ValueError("NSE equity CSV missing SYMBOL column")
    if "SERIES" in df.columns:
        series = df["SERIES"].astype(str).str.strip().str.upper()
        eq = df[series == "EQ"]
        if len(eq) > 0:
            df = eq
    syms = [
        str(s).strip().upper()
        for s in df["SYMBOL"].dropna().tolist()
        if str(s).strip()
    ]
    return list(dict.fromkeys(syms))


def fetch_nse_all_symbols(
    fallback_file: str | Path = "config/symbols.txt",
    timeout: int = 30,
) -> tuple[list[str], str]:
    """Fetch the full active NSE equity universe, falling back to config/symbols.txt.

    Returns:
        (symbols, source_description)
    """
    for attempt in range(5):
        for url in NSE_EQUITY_URLS:
            try:
                req = urllib.request.Request(url, headers=HEADERS)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="ignore")
                symbols = parse_nse_equity_csv(raw)
                if len(symbols) >= 100:
                    return symbols, f"NSE official EQUITY_L.csv ({len(symbols)} EQ symbols)"
            except Exception as exc:
                print(f"Warning (attempt {attempt + 1}/5): could not fetch NSE universe from {url}: {exc}")
        if attempt < 4:
            time.sleep(3.0 * (attempt + 1))

    fallback = load_symbols_file(fallback_file)
    if fallback:
        return fallback, f"fallback {fallback_file} ({len(fallback)} symbols)"
    raise RuntimeError(
        "Unable to fetch NSE equity list and fallback symbols file is empty or missing."
    )
