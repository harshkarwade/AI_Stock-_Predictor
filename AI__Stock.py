# application.py — Improved Flask backend with stronger prediction model

from flask import Flask, render_template, request, jsonify
import os
import yfinance as yf
import requests
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import math

app = Flask(__name__)

# -------- OPTIONAL NEWS API KEY -----------
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")   # set using: export NEWSAPI_KEY=xxxx
# -----------------------------------------


# ---------------- STOCK DATA ----------------
def get_stock_data(ticker, period="3mo", interval="1d"):
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period=period, interval=interval)

        if hist.empty or "Close" not in hist.columns:
            return None

        hist = hist.reset_index()

        # Ensure all columns exist
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            if col not in hist.columns:
                hist[col] = pd.NA

        return hist

    except Exception as e:
        print("Stock fetch error:", e)
        return None


# ------------- LAG FEATURE CREATION -------------
def create_lag_features(df, n_lags=5):
    df = df.copy()
    for lag in range(1, n_lags + 1):
        df[f"lag_{lag}"] = df["Close"].shift(lag)

    df["target"] = df["Close"]
    df = df.dropna().reset_index(drop=True)
    return df


# ------------- MAIN PREDICTION MODEL -------------
def predict_next_price(df, n_lags=5):

    data = create_lag_features(df, n_lags=n_lags)

    if data.shape[0] < 10:
        last_close = float(df["Close"].iloc[-1])
        return {
            "predicted_price": last_close,
            "model": "fallback_last_close",
            "rmse": None,
        }

    feature_cols = [f"lag_{i}" for i in range(1, n_lags + 1)]
    X = data[feature_cols].values
    y = data["target"].values

    # time–based split
    split_index = int(len(X) * 0.8)
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]

    try:
        model = RandomForestRegressor(n_estimators=200, random_state=42)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        rmse = math.sqrt(mean_squared_error(y_test, preds)) if len(y_test) else None

        last_row = df["Close"].iloc[-n_lags:][::-1].values
        if len(last_row) < n_lags:
            last_row = np.append(last_row, [last_row[-1]] * (n_lags - len(last_row)))

        predicted = float(model.predict(last_row.reshape(1, -1))[0])

        return {
            "predicted_price": predicted,
            "model": "RandomForestRegressor",
            "rmse": rmse,
        }

    except Exception as e:
        print("RandomForest failed → fallback:", e)

        try:
            lr = LinearRegression()
            lr.fit(X_train, y_train)

            preds = lr.predict(X_test)
            rmse = math.sqrt(mean_squared_error(y_test, preds)) if len(y_test) else None

            last_row = df["Close"].iloc[-n_lags:][::-1].values
            if len(last_row) < n_lags:
                last_row = np.append(last_row, [last_row[-1]] * (n_lags - len(last_row)))

            predicted = float(lr.predict(last_row.reshape(1, -1))[0])

            return {
                "predicted_price": predicted,
                "model": "LinearRegression",
                "rmse": rmse,
            }

        except Exception as e2:
            print("LinearRegression failed → FINAL fallback:", e2)
            last_close = float(df["Close"].iloc[-1])

            return {
                "predicted_price": last_close,
                "model": "fallback_last_close",
                "rmse": None,
            }


# ------------------- NEWS (optional) -------------------
def get_news(ticker, top_n=5):
    if not NEWSAPI_KEY:
        return []

    try:
        url = (
            f"https://newsapi.org/v2/everything?"
            f"q={ticker}&sortBy=publishedAt&apiKey={NEWSAPI_KEY}"
        )
        r = requests.get(url, timeout=10)

        if r.status_code == 200:
            articles = r.json().get("articles", [])
            return [a["title"] for a in articles[:top_n]]
        return []
    except:
        return []


# ------------------ SAFE AI INSIGHTS --------------------
def gen_insights(ticker, df, predicted, rmse):
    last_close = float(df["Close"].iloc[-1])
    change = (predicted - last_close) / last_close * 100

    msg = f"""
**Stock:** {ticker}

**Last Close:** {last_close:.2f}  
**Predicted Next Close:** {predicted:.2f}  

**Expected Move:** {change:.2f}%  
**Model RMSE:** {rmse if rmse else "N/A"}  

**Note:** This is a statistical model. Use along with market analysis.
"""
    return msg


# -------------------- ROUTES --------------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    ticker = data.get("ticker")

    if not ticker:
        return jsonify({"error": "Ticker is required"}), 400

    stock_df = get_stock_data(ticker)

    if stock_df is None:
        return jsonify({"error": "No data found"}), 404

    result = predict_next_price(stock_df)
    predicted_price = result["predicted_price"]

    news = get_news(ticker)
    insights = gen_insights(ticker, stock_df, predicted_price, result["rmse"])

    return jsonify(
        {
            "stock_price": float(stock_df["Close"].iloc[-1]),
            "predicted_price": predicted_price,
            "model_used": result["model"],
            "rmse": result["rmse"],
            "news": news,
            "insights": insights,
            "stock_data": stock_df.to_dict(orient="records"),
        }
    )


@app.route("/chatbot")
def chatbot_page():
    return render_template("chatbot.html")


@app.route("/get_response", methods=["POST"])
def get_response():
    user_msg = request.json.get("message", "")
    reply = (
        f"Financial tip: diversify & manage risk. (Your query: {user_msg[:80]})"
    )
    return jsonify({"response": reply})


if __name__ == "__main__":
    app.run(debug=True)
