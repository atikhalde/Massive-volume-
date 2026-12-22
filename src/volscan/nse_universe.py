from __future__ import annotations

import io
import json
import logging
import re
import time
import urllib.request
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

NSE_EQUITY_URLS = (
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
)

NSE_SEC_LIST_URLS = (
    "https://nsearchives.nseindia.com/content/equities/sec_list.csv",
    "https://archives.nseindia.com/content/equities/sec_list.csv",
)

DHAN_SCRIP_MASTER_URLS = (
    "https://images.dhan.co/api-data/api-scrip-master-detailed.csv",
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

# Non-equity / non-intraday instrument patterns (ETFs, Bees, Liquid funds, Rights Entitlements, SGBs, REITs/InvITs)
_NON_EQUITY_SUFFIXES = ("-RE", "-RE1", "-RE2", "-BE", "-BZ", "BEES", "ETF", "IETF", "LIQUID", "CASE")
_NON_EQUITY_NAME_RE = re.compile(
    r"\b(ETF|EXCHANGE TRADED FUND|MUTUAL FUND|REIT|INVIT|SOVEREIGN GOLD|RIGHTS ENTITLEMENT|LIQUID FUND|INDEX FUND)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class InstrumentMeta:
    """Broker- and exchange-verified intraday metadata for one NSE EQ equity."""

    symbol: str
    series: str = "EQ"
    price_band_pct: float | None = None  # None = F&O "No Band" (unlimited); else 10.0, 20.0, etc.
    tick_size: float = 0.05
    security_id: str | None = None       # DhanHQ NSE_EQ SecurityId (ready for WebSocket & Order API)
    intraday_allowed: bool = True
    asm_gsm_flag: str = "N"
    lot_size: int = 1


def _is_clean_equity_symbol(symbol: str, company_name: str = "") -> bool:
    """Reject ETFs, BEES, Rights Entitlements, REITs/InvITs, and malformed symbols."""

    s = str(symbol or "").strip().upper()
    if not s or len(s) > 20:
        return False
    if any(s.endswith(suf) for suf in _NON_EQUITY_SUFFIXES):
        return False
    if s.startswith(("SGB", "NIFTY", "SENSEX", "GOLD", "SILVER", "GILT", "BHARAT22")):
        # Allow legitimate operating companies like GOLDIAM or GOLDTECH while blocking ETFs
        if s.endswith(("BEES", "ETF", "IETF", "50", "100", "NEXT50", "MID150", "BANK", "IT", "PSU")):
            return False
        if s.startswith("SGB"):
            return False
    if company_name and _NON_EQUITY_NAME_RE.search(str(company_name)):
        return False
    return True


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


def load_blocked_symbols(path: str | Path = "config/blocked_symbols.txt") -> set[str]:
    """Read permanently excluded symbols (e.g. illiquid, surveillance, user-blacklisted)."""

    return set(load_symbols_file(path))


def parse_nse_equity_csv(csv_text: str, *, strict_equity_only: bool = True) -> list[str]:
    """Parse NSE EQUITY_L.csv text and return clean EQ-series, lot-1 NSE equity symbols."""

    df = pd.read_csv(io.StringIO(csv_text))
    df.columns = [str(c).strip().upper() for c in df.columns]
    if "SYMBOL" not in df.columns:
        raise ValueError("NSE equity CSV missing SYMBOL column")
    if "SERIES" in df.columns:
        series = df["SERIES"].astype(str).str.strip().str.upper()
        eq = df[series == "EQ"]
        if len(eq) > 0:
            df = eq
    if strict_equity_only and "MARKET LOT" in df.columns:
        lot = pd.to_numeric(df["MARKET LOT"], errors="coerce").fillna(1)
        lot1 = df[lot == 1]
        if len(lot1) > 0:
            df = lot1

    name_col = "NAME OF COMPANY" if "NAME OF COMPANY" in df.columns else None
    syms: list[str] = []
    for _, row in df.iterrows():
        sym = str(row["SYMBOL"]).strip().upper() if pd.notna(row["SYMBOL"]) else ""
        if not sym:
            continue
        cname = str(row[name_col]) if (name_col and pd.notna(row[name_col])) else ""
        if strict_equity_only and not _is_clean_equity_symbol(sym, cname):
            continue
        syms.append(sym)
    return list(dict.fromkeys(syms))


def parse_nse_sec_list_csv(
    csv_text: str,
    *,
    min_price_band_pct: float = 10.0,
) -> tuple[set[str], dict[str, float | None], dict[str, str]]:
    """Parse NSE daily sec_list.csv (live series + circuit price bands).

    Eliminates:
    - Any stock currently shifted into non-EQ / Trade-to-Trade series (BE, BZ, ST, SM, IL, etc.)
    - Any stock with a tight daily circuit band < min_price_band_pct (default 10%,
      which removes all 2% and 5% circuit-band stocks while keeping 10%, 20%, and F&O 'No Band').

    Returns:
        (allowed_symbols, band_by_symbol, rejected_reasons)
    """

    df = pd.read_csv(io.StringIO(csv_text))
    df.columns = [str(c).strip().upper() for c in df.columns]
    sym_col = next((c for c in df.columns if "SYMBOL" in c), None)
    if sym_col is None:
        raise ValueError("NSE sec_list.csv missing Symbol column")
    ser_col = next((c for c in df.columns if "SERIES" in c), None)
    band_col = next((c for c in df.columns if "BAND" in c), None)

    allowed: set[str] = set()
    bands: dict[str, float | None] = {}
    rejected: dict[str, str] = {}

    for _, row in df.iterrows():
        sym = str(row[sym_col]).strip().upper() if pd.notna(row[sym_col]) else ""
        if not sym:
            continue
        ser = str(row[ser_col]).strip().upper() if (ser_col and pd.notna(row[ser_col])) else "EQ"
        if ser != "EQ":
            rejected[sym] = f"non_eq_series:{ser}"
            continue

        band_val: float | None = None
        if band_col and pd.notna(row[band_col]):
            raw_band = str(row[band_col]).strip().upper()
            if raw_band in ("", "NO BAND", "NOBAND", "NA", "NONE", "-"):
                band_val = None  # F&O / No fixed circuit band -> fully intraday-safe
            else:
                cleaned = raw_band.replace("%", "").strip()
                try:
                    band_val = float(cleaned)
                except ValueError:
                    band_val = None

        if band_val is not None and band_val < float(min_price_band_pct):
            rejected[sym] = f"tight_circuit_band:{band_val:g}%"
            continue

        allowed.add(sym)
        bands[sym] = band_val

    return allowed, bands, rejected


def parse_dhan_scrip_master_csv(csv_text: str) -> tuple[dict[str, InstrumentMeta], dict[str, str]]:
    """Parse DhanHQ public api-scrip-master-detailed.csv for NSE EQ intraday-eligible stocks.

    Eliminates:
    - Non-NSE / non-equity / non-EQ series (BE, BZ, SM, ST, ETFs, derivatives, bonds)
    - ASM / GSM / ESM surveillance-flagged stocks (ASM_GSM_FLAG == 'Y')
    - Buy/Sell restricted scrips (BUY_SELL_INDICATOR != 'A' when column present)
    - Odd-lot / SME stocks (LOT_SIZE != 1)
    - Scrips explicitly disabled for intraday orders on Dhan (when BRACKET_FLAG / COVER_FLAG
      or intraday margin columns are present and indicate non-intraday)

    Returns:
        (meta_by_symbol, rejected_reasons)
    """

    df = pd.read_csv(io.StringIO(csv_text), low_memory=False)
    df.columns = [str(c).strip().upper() for c in df.columns]

    def _col(*candidates: str) -> str | None:
        for c in candidates:
            if c in df.columns:
                return c
        return None

    exch_col = _col("EXCH_ID", "SEM_EXM_EXCH_ID")
    seg_col = _col("SEGMENT", "SEM_SEGMENT")
    inst_col = _col("INSTRUMENT", "SEM_INSTRUMENT_NAME")
    ser_col = _col("SERIES", "SEM_SERIES")
    sym_col = _col("SYMBOL_NAME", "SM_SYMBOL_NAME", "UNDERLYING_SYMBOL", "SEM_TRADING_SYMBOL", "DISPLAY_NAME")
    # Prefer the exact trading symbol column when available
    if "SEM_TRADING_SYMBOL" in df.columns:
        sym_col = "SEM_TRADING_SYMBOL"
    elif "UNDERLYING_SYMBOL" in df.columns and "SM_SYMBOL_NAME" not in df.columns:
        sym_col = "UNDERLYING_SYMBOL"
    elif "SM_SYMBOL_NAME" in df.columns:
        sym_col = "SM_SYMBOL_NAME"

    secid_col = _col("SECURITY_ID", "SEM_SMST_SECURITY_ID")
    tick_col = _col("TICK_SIZE", "SEM_TICK_SIZE")
    lot_col = _col("LOT_SIZE", "SEM_LOT_UNITS")
    asm_col = _col("ASM_GSM_FLAG")
    asm_cat_col = _col("ASM_GSM_CATEGORY")
    bs_col = _col("BUY_SELL_INDICATOR")
    co_col = _col("COVER_FLAG")
    bo_col = _col("BRACKET_FLAG")
    co_mgn_col = _col("BUY_CO_MIN_MARGIN_PER")
    bo_mgn_col = _col("BUY_BO_MIN_MARGIN_PER")
    name_col = _col("DISPLAY_NAME", "CUSTOM_SYMBOL", "SM_SYMBOL_NAME")

    if sym_col is None or exch_col is None:
        raise ValueError("Dhan scrip master CSV missing required symbol/exchange columns")

    # Narrow down to NSE Equity segment first
    mask = df[exch_col].astype(str).str.strip().str.upper() == "NSE"
    if seg_col:
        mask &= df[seg_col].astype(str).str.strip().str.upper() == "E"
    if inst_col:
        mask &= df[inst_col].astype(str).str.strip().str.upper() == "EQUITY"
    sub = df.loc[mask]

    # Detect whether Dhan's intraday CO/BO flags are populated on this CSV revision
    has_co_bo_flags = False
    if co_col and bo_col and len(sub) > 0:
        co_yes = (sub[co_col].astype(str).str.strip().str.upper() == "Y").sum()
        bo_yes = (sub[bo_col].astype(str).str.strip().str.upper() == "Y").sum()
        has_co_bo_flags = (co_yes + bo_yes) >= 50

    meta_by_sym: dict[str, InstrumentMeta] = {}
    rejected: dict[str, str] = {}

    for _, row in sub.iterrows():
        raw_sym = str(row[sym_col]).strip().upper() if pd.notna(row[sym_col]) else ""
        if not raw_sym:
            continue
        # Strip any '-EQ' suffix if present in trading symbol
        sym = raw_sym[:-3] if raw_sym.endswith("-EQ") else raw_sym
        cname = str(row[name_col]) if (name_col and pd.notna(row[name_col])) else ""
        if not _is_clean_equity_symbol(sym, cname):
            rejected[sym] = "non_equity_instrument"
            continue

        ser = str(row[ser_col]).strip().upper() if (ser_col and pd.notna(row[ser_col])) else "EQ"
        if ser != "EQ":
            rejected[sym] = f"dhan_non_eq_series:{ser}"
            continue

        lot = 1
        if lot_col and pd.notna(row[lot_col]):
            try:
                lot = int(float(row[lot_col]))
            except (TypeError, ValueError):
                lot = 1
        if lot != 1:
            rejected[sym] = f"lot_size:{lot}"
            continue

        asm_flag = str(row[asm_col]).strip().upper() if (asm_col and pd.notna(row[asm_col])) else "N"
        asm_cat = str(row[asm_cat_col]).strip().upper() if (asm_cat_col and pd.notna(row[asm_cat_col])) else "NA"
        if asm_flag == "Y" or (asm_cat not in ("", "NA", "NONE", "NAN")):
            rejected[sym] = f"surveillance:{asm_flag}/{asm_cat}"
            continue

        if bs_col and pd.notna(row[bs_col]):
            bs = str(row[bs_col]).strip().upper()
            if bs and bs != "A":
                rejected[sym] = f"buy_sell_restricted:{bs}"
                continue

        if has_co_bo_flags:
            co_ok = str(row[co_col]).strip().upper() == "Y" if pd.notna(row[co_col]) else False
            bo_ok = str(row[bo_col]).strip().upper() == "Y" if pd.notna(row[bo_col]) else False
            co_mgn = float(pd.to_numeric(row[co_mgn_col], errors="coerce") or 0.0) if co_mgn_col else 0.0
            bo_mgn = float(pd.to_numeric(row[bo_mgn_col], errors="coerce") or 0.0) if bo_mgn_col else 0.0
            if not (co_ok or bo_ok or co_mgn > 0 or bo_mgn > 0):
                rejected[sym] = "dhan_intraday_disabled"
                continue

        tick = 0.05
        if tick_col and pd.notna(row[tick_col]):
            try:
                t_val = float(row[tick_col])
                if t_val > 0:
                    tick = t_val
            except (TypeError, ValueError):
                tick = 0.05

        sec_id = str(row[secid_col]).strip() if (secid_col and pd.notna(row[secid_col])) else None
        if sec_id and sec_id.endswith(".0"):
            sec_id = sec_id[:-2]

        meta_by_sym[sym] = InstrumentMeta(
            symbol=sym,
            series=ser,
            price_band_pct=None,
            tick_size=tick,
            security_id=sec_id,
            intraday_allowed=True,
            asm_gsm_flag=asm_flag,
            lot_size=lot,
        )

    return meta_by_sym, rejected


def _download_text(urls: tuple[str, ...], timeout: int = 25, attempts: int = 3) -> str | None:
    for attempt in range(attempts):
        for url in urls:
            try:
                req = urllib.request.Request(url, headers=HEADERS)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return resp.read().decode("utf-8", errors="ignore")
            except Exception as exc:
                log.debug("Attempt %d/%d failed for %s: %s", attempt + 1, attempts, url, exc)
        if attempt < attempts - 1:
            time.sleep(1.5 * (attempt + 1))
    return None


def fetch_nse_intraday_universe(
    *,
    fallback_file: str | Path = "config/symbols.txt",
    blocked_file: str | Path = "config/blocked_symbols.txt",
    min_price_band_pct: float = 10.0,
    use_sec_list: bool = True,
    use_dhan_master: bool = True,
    cache_dir: str | Path | None = "runs/cache",
    timeout: int = 25,
) -> tuple[list[str], dict[str, InstrumentMeta], str]:
    """Build a strictly intraday-supported NSE EQ equity universe (algo-safe).

    Combines up to 4 authoritative layers:
    1. NSE official EQUITY_L.csv (EQ series, Market Lot == 1, excludes ETFs/BEES/REITs/SGBs/Rights)
    2. NSE daily sec_list.csv (eliminates live BE/BZ/T2T shifts & 2%/5% tight circuit-band stocks)
    3. DhanHQ public api-scrip-master-detailed.csv (eliminates ASM/GSM/ESM surveillance,
       restricted scrips, & Dhan non-intraday stocks; captures security_id + tick_size)
    4. Local config/blocked_symbols.txt permanent exclusions

    Degrades gracefully if any remote feed is unreachable while logging exact exclusions.
    """

    today_str = date.today().isoformat()
    cache_file = (
        Path(cache_dir) / f"intraday_universe_{today_str}_band{int(min_price_band_pct)}.json"
        if cache_dir
        else None
    )
    blocked = load_blocked_symbols(blocked_file)

    if cache_file and cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            syms = [s for s in cached.get("symbols", []) if s not in blocked]
            meta = {
                s: InstrumentMeta(**m)
                for s, m in (cached.get("meta") or {}).items()
                if s not in blocked
            }
            if len(syms) >= 100:
                return syms, meta, f"{cached.get('source', 'cached intraday universe')} (cached)"
        except Exception as exc:
            log.debug("Ignoring stale universe cache %s: %s", cache_file, exc)

    # Layer 1: Base NSE EQ universe
    base_syms: list[str] = []
    source_parts: list[str] = []
    eq_raw = _download_text(NSE_EQUITY_URLS, timeout=timeout, attempts=3)
    if eq_raw:
        try:
            parsed = parse_nse_equity_csv(eq_raw, strict_equity_only=True)
            if len(parsed) >= 100:
                base_syms = parsed
                source_parts.append(f"NSE EQUITY_L ({len(parsed)} EQ)")
        except Exception as exc:
            log.warning("Could not parse NSE EQUITY_L.csv: %s", exc)

    # Layer 2: NSE sec_list.csv (live series + circuit price band filter)
    sec_allowed: set[str] | None = None
    sec_bands: dict[str, float | None] = {}
    if use_sec_list:
        sec_raw = _download_text(NSE_SEC_LIST_URLS, timeout=timeout, attempts=2)
        if sec_raw:
            try:
                sec_allowed, sec_bands, sec_rej = parse_nse_sec_list_csv(
                    sec_raw, min_price_band_pct=min_price_band_pct
                )
                if len(sec_allowed) >= 100:
                    source_parts.append(
                        f"sec_list >= {min_price_band_pct:g}% band (-{len(sec_rej)} T2T/tight-band)"
                    )
                else:
                    sec_allowed = None
            except Exception as exc:
                log.warning("Could not parse NSE sec_list.csv: %s", exc)

    # Layer 3: Dhan public detailed scrip master (ASM/GSM + intraday eligibility + tick_size + security_id)
    dhan_meta: dict[str, InstrumentMeta] | None = None
    if use_dhan_master:
        dhan_raw = _download_text(DHAN_SCRIP_MASTER_URLS, timeout=max(timeout, 35), attempts=2)
        if dhan_raw:
            try:
                dm, dhan_rej = parse_dhan_scrip_master_csv(dhan_raw)
                if len(dm) >= 100:
                    dhan_meta = dm
                    source_parts.append(f"Dhan intraday EQ ({len(dm)} ok, -{len(dhan_rej)} ASM/GSM/non-MIS)")
            except Exception as exc:
                log.warning("Could not parse Dhan scrip master CSV: %s", exc)

    # Combine available authoritative sources
    if not base_syms and dhan_meta:
        base_syms = sorted(dhan_meta.keys())
    if not base_syms and sec_allowed:
        base_syms = sorted(sec_allowed)
    if not base_syms:
        fallback = load_symbols_file(fallback_file)
        if not fallback:
            raise RuntimeError(
                "Unable to fetch NSE/Dhan equity lists and fallback symbols file is empty or missing."
            )
        base_syms = fallback
        source_parts.append(f"fallback {fallback_file} ({len(fallback)} symbols)")

    final_syms: list[str] = []
    final_meta: dict[str, InstrumentMeta] = {}
    for sym in base_syms:
        if sym in blocked:
            continue
        if sec_allowed is not None and sym not in sec_allowed:
            continue
        if dhan_meta is not None and sym not in dhan_meta:
            continue
        dm_item = dhan_meta.get(sym) if dhan_meta else None
        final_syms.append(sym)
        final_meta[sym] = InstrumentMeta(
            symbol=sym,
            series="EQ",
            price_band_pct=sec_bands.get(sym),
            tick_size=dm_item.tick_size if dm_item else 0.05,
            security_id=dm_item.security_id if dm_item else None,
            intraday_allowed=True,
            asm_gsm_flag=dm_item.asm_gsm_flag if dm_item else "N",
            lot_size=1,
        )

    # Safety net: if intersection accidentally collapses (<50 stocks due to temporary upstream glitch),
    # fall back cleanly to the base EQ list minus blocked symbols rather than halting the scanner.
    if len(final_syms) < 50 and len(base_syms) >= 50:
        log.warning(
            "Intraday intersection yielded only %d symbols; falling back to base EQ list (%d)",
            len(final_syms),
            len(base_syms),
        )
        final_syms = [s for s in base_syms if s not in blocked]
        final_meta = {s: InstrumentMeta(symbol=s) for s in final_syms}

    source_desc = " + ".join(source_parts) + f" => {len(final_syms)} intraday-safe EQ symbols"
    if cache_file and len(final_syms) >= 100:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "date": today_str,
                "source": source_desc,
                "symbols": final_syms,
                "meta": {k: asdict(v) for k, v in final_meta.items()},
            }
            cache_file.write_text(json.dumps(payload), encoding="utf-8")
        except Exception as exc:
            log.debug("Could not write universe cache %s: %s", cache_file, exc)

    return final_syms, final_meta, source_desc


def fetch_nse_all_symbols(
    fallback_file: str | Path = "config/symbols.txt",
    timeout: int = 30,
    *,
    intraday_only: bool = True,
    min_price_band_pct: float = 10.0,
) -> tuple[list[str], str]:
    """Fetch active NSE equity universe (intraday-supported EQ only by default).

    Returns:
        (symbols, source_description)
    """

    if intraday_only:
        syms, _meta, desc = fetch_nse_intraday_universe(
            fallback_file=fallback_file,
            min_price_band_pct=min_price_band_pct,
            timeout=timeout,
        )
        return syms, desc

    for attempt in range(5):
        for url in NSE_EQUITY_URLS:
            try:
                req = urllib.request.Request(url, headers=HEADERS)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="ignore")
                symbols = parse_nse_equity_csv(raw, strict_equity_only=False)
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
