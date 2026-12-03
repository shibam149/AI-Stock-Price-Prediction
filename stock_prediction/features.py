import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "Close", "Volume", "Daily_Return", "Return_5D",
    "MA_5", "MA_10", "Volatility_5D", "Volume_Change"
]

def add_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Create features using information available on each trading date."""
    data = prices.copy()
    data["Daily_Return"] = data["Close"].pct_change()
    data["Return_5D"] = data["Close"].pct_change(5)
    data["MA_5"] = data["Close"].rolling(5).mean()
    data["MA_10"] = data["Close"].rolling(10).mean()
    data["Volatility_5D"] = data["Daily_Return"].rolling(5).std()
    data["Volume_Change"] = data["Volume"].pct_change()
    return data.replace([np.inf, -np.inf], np.nan)

def build_supervised_data(prices: pd.DataFrame) -> pd.DataFrame:
    """Target is the next available trading session's closing price."""
    data = add_features(prices)
    data["Target"] = data["Close"].shift(-1)
    return data.dropna(subset=FEATURE_COLUMNS + ["Target"])
