import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def make_model(name: str):
    if name == "Linear Regression":
        return LinearRegression()
    if name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=300, max_depth=10, min_samples_leaf=3,
            random_state=42, n_jobs=-1
        )
    raise ValueError(f"Unknown model: {name}")

def compare_models(data: pd.DataFrame):
    """Compare models on a chronological holdout set; no random shuffling."""
    if len(data) < 30:
        raise ValueError("At least 30 labelled rows are required.")
    split = int(len(data) * 0.8)
    X = data[["Close", "Volume", "Daily_Return", "Return_5D",
              "MA_5", "MA_10", "Volatility_5D", "Volume_Change"]]
    y = data["Target"]
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    rows, predictions = [], {}
    for name in ["Linear Regression", "Random Forest"]:
        model = make_model(name)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        predictions[name] = pred
        rows.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "R²": r2_score(y_test, pred)
        })
    results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    best_name = results.iloc[0]["Model"]
    split_data = pd.DataFrame({
        "dates": y_test.index,
        "actual": y_test.to_numpy(),
        "predicted_best": predictions[best_name]
    })
    return results, split_data

def train_final_model(data: pd.DataFrame, model_name: str):
    X = data[["Close", "Volume", "Daily_Return", "Return_5D",
              "MA_5", "MA_10", "Volatility_5D", "Volume_Change"]]
    y = data["Target"]
    model = make_model(model_name)
    model.fit(X, y)
    return model

def predict_next_session(model, prices: pd.DataFrame, model_name: str) -> float:
    from .features import add_features
    latest = add_features(prices).dropna().tail(1)
    columns = ["Close", "Volume", "Daily_Return", "Return_5D",
               "MA_5", "MA_10", "Volatility_5D", "Volume_Change"]
    if latest.empty:
        raise ValueError("Not enough recent rows to calculate prediction features.")
    return float(model.predict(latest[columns])[0])
