import numpy as np
import pandas as pd
import yfinance as yf


def fetch_stock_data(ticker: str, period: str = "2y") -> pd.DataFrame:
    """Fetch historical OHLCV data and compute daily log returns."""
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)

    if df.empty:
        raise ValueError(f"No historical data found for ticker '{ticker}'.")

    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
    return df.dropna()


def compute_parameters(df: pd.DataFrame) -> dict[str, float]:
    """Estimate annualized drift (mu), volatility (sigma), and last closing price."""
    if len(df) < 2:
        raise ValueError("Not enough historical data to compute parameters.")

    last_price = float(df["Close"].iloc[-1])
    mu = float(df["log_return"].mean() * 252)
    sigma = float(df["log_return"].std() * np.sqrt(252))

    return {
        "last_price": round(last_price, 4),
        "mu": round(mu, 6),
        "sigma": round(sigma, 6),
    }
