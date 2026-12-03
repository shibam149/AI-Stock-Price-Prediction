import pandas as pd
import numpy as np
from stock_prediction.features import add_features, build_supervised_data

def sample_prices(n=40):
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    close = np.linspace(100, 140, n)
    return pd.DataFrame({
        "Open": close - 1, "High": close + 1, "Low": close - 2,
        "Close": close, "Volume": np.arange(n) + 1000
    }, index=idx)

def test_features_are_created():
    result = add_features(sample_prices())
    assert {"Daily_Return", "MA_5", "MA_10", "Volatility_5D"}.issubset(result.columns)

def test_target_is_next_session_close():
    prices = sample_prices()
    result = build_supervised_data(prices)
    first_date = result.index[0]
    original_position = prices.index.get_loc(first_date)
    assert result.loc[first_date, "Target"] == prices["Close"].iloc[original_position + 1]
