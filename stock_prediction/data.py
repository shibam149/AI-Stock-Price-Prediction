import yfinance as yf
import pandas as pd

def download_stock_data(ticker: str, period: str = "2y") -> pd.DataFrame:
    """Download auto-adjusted OHLCV history and normalize Yahoo Finance columns."""
    if not ticker or any(ch.isspace() for ch in ticker):
        raise ValueError("Enter a valid ticker symbol without spaces.")
    frame = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if frame.empty:
        return pd.DataFrame()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise ValueError(f"Downloaded data is missing columns: {missing}")
    return frame[required].dropna().sort_index()
