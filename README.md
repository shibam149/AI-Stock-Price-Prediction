# AI Stock Price Prediction System

An end-to-end Python machine-learning project that estimates the next trading session's adjusted closing price from historical market data. It includes data collection, feature engineering, model comparison, evaluation, visualization and a Streamlit dashboard.

## Features
- Live historical OHLCV data via Yahoo Finance (`yfinance`)
- NSE examples: `RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `SBIN.NS`
- US examples: `AAPL`, `MSFT`, `NVDA`
- Feature engineering: daily returns, 5-day returns, 5/10-day moving averages, 5-day volatility and volume change
- Linear Regression and Random Forest Regression
- Chronological 80/20 holdout evaluation using MAE, RMSE and R²
- Actual-vs-predicted chart, recent price history and CSV export

## Run locally (macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local address printed in the terminal, usually `http://localhost:8501`.

## Project structure

```text
AI-Stock-Price-Prediction/
├── app.py
├── stock_prediction/
│   ├── __init__.py
│   ├── data.py
│   ├── features.py
│   └── model.py
├── tests/
│   └── test_features.py
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Methodology
For each trading date, the features use information available up to that date. The label is the next available trading session's adjusted closing price. Rows are kept in chronological order; the earliest 80% train the models and the latest 20% form the test set. The model with the lower test RMSE is selected for the dashboard and then retrained on all labelled rows for the next-session estimate.

## Limitations
This is a learning project, not financial advice or an automated trading strategy. Market prices are noisy and affected by news, macroeconomic events and other factors not included here. A historical test score does not guarantee future performance. Yahoo Finance data access and ticker formats may change.

## Future work
- Add verified financial-news sentiment and company fundamentals
- Add walk-forward validation and benchmark against a naive last-close forecast
- Explore XGBoost and LSTM models
- Add backtesting with transaction costs
- Deploy on Streamlit Community Cloud
