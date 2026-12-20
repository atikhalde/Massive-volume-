import pandas as pd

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
