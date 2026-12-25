# Monte Carlo Stock Risk API

A modular FastAPI service that simulates future stock price trajectories using Geometric Brownian Motion (GBM) and computes quantitative risk metrics (VaR, CVaR, Sharpe Ratio, and path-wise Maximum Drawdown).

## Tech Stack
- **Backend:** Python 3.12, FastAPI, Pydantic, Uvicorn
- **Quantitative Engine:** NumPy, Pandas, yfinance
- **Testing & Tooling:** PyTest, HTTPX, uv

## Project Structure
```text
monte-carlo-risk-api/
├── app/
│   ├── data_fetcher.py   # Historical OHLCV ingestion and parameter estimation
│   ├── simulator.py      # Geometric Brownian Motion (GBM) simulation engine
│   ├── risk_metrics.py   # VaR, CVaR, Sharpe Ratio, and path-wise Max Drawdown
│   └── main.py           # FastAPI application and Pydantic schemas
├── tests/
│   ├── test_simulator.py # Unit tests for math invariants and edge cases
│   └── test_api.py       # Mocked FastAPI endpoint integration tests
└── pyproject.toml
```

## Setup & Usage

1. **Install dependencies:**
   ```bash
   uv sync
   ```
2. **Start the API server:**
   ```bash
   uv run fastapi dev app/main.py
   ```
3. **Open interactive Swagger documentation:**
   Navigate to `[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)`.

## Example Request

```bash
curl -X POST "http://127.0.0.1:8000/simulate" \
  -H "Content-Type: application/json" \
  -d '{"ticker": "RELIANCE.NS", "days": 252, "simulations": 1000}'
```

## Running Tests

```bash
uv run pytest -v
```
