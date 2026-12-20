import pandas as pd

from volscan.nse_universe import load_symbols_file, parse_nse_equity_csv
from volscan.yahoo_data import normalize_history


def test_yahoo_history_normalizes_to_nse_local_timestamp():
    index = pd.DatetimeIndex(["2026-12-18 09:15:00"], tz="Asia/Kolkata")
    frame = pd.DataFrame(
        {"Open": [10], "High": [11], "Low": [9], "Close": [10.5], "Volume": [1234]},
        index=index,
    )
    out = normalize_history(frame, "TEST.NS", "5m")
    assert out.iloc[0].symbol == "TEST"
    assert out.iloc[0].timeframe == "5m"
    assert out.iloc[0].timestamp == pd.Timestamp("2026-12-18 09:15:00")
    assert out.iloc[0].volume == 1234


def test_parse_nse_equity_csv_filters_eq_series_and_deduplicates():
    csv_text = (
        "SYMBOL,NAME OF COMPANY,SERIES,DATE OF LISTING\n"
        "SIGACHI,Sigachi Industries Limited,EQ,15-NOV-2021\n"
        "RELIANCE,Reliance Industries Limited,EQ,29-NOV-1995\n"
        "SOMEBOND,Test Bond,N1,01-JAN-2020\n"
        "SIGACHI,Sigachi Industries Limited,EQ,15-NOV-2021\n"
    )
    syms = parse_nse_equity_csv(csv_text)
    assert syms == ["SIGACHI", "RELIANCE"]


def test_fallback_symbols_file_loads_broad_universe():
    syms = load_symbols_file("config/symbols.txt")
    assert len(syms) >= 100
    assert "SIGACHI" in syms
    assert "RELIANCE" in syms

