from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.data_fetcher import compute_parameters, fetch_stock_data
from app.risk_metrics import full_risk_report
from app.simulator import run_monte_carlo

app = FastAPI(
    title="Monte Carlo Stock Risk API",
    description="Simulates future stock price paths using Geometric Brownian Motion (GBM) and computes risk metrics.",
    version="1.0.0",
)


class SimulationRequest(BaseModel):
    ticker: str = Field(..., min_length=1, examples=["RELIANCE.NS"])
    period: str = Field(default="2y", examples=["2y"])
    days: int = Field(default=252, ge=2, le=1260)
    simulations: int = Field(default=1000, ge=100, le=10000)
    risk_free_rate: float = Field(default=0.07, ge=0.0, le=0.5)


class SimulationResponse(BaseModel):
    ticker: str
    current_price: float
    parameters: dict[str, float]
    risk_report: dict[str, float]


@app.get("/health")
def health_check() -> dict[str, str]:
    """Verify that the API service is running."""
    return {"status": "ok", "version": "1.0.0"}


@app.post("/simulate", response_model=SimulationResponse)
def simulate_stock(request: SimulationRequest) -> SimulationResponse:
    """Fetch historical data, run GBM simulations, and return risk metrics."""
    try:
        df = fetch_stock_data(request.ticker, period=request.period)
        params = compute_parameters(df)
        paths = run_monte_carlo(
            s0=params["last_price"],
            mu=params["mu"],
            sigma=params["sigma"],
            days=request.days,
            n_simulations=request.simulations,
        )
        report = full_risk_report(
            paths, params["last_price"], risk_free_rate=request.risk_free_rate
        )
        return SimulationResponse(
            ticker=request.ticker.upper(),
            current_price=params["last_price"],
            parameters={"mu": params["mu"], "sigma": params["sigma"]},
            risk_report=report,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Simulation failed: {exc}")
