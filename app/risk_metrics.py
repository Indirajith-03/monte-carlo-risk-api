import numpy as np


def compute_var(final_prices: np.ndarray, s0: float, confidence: float = 0.95) -> float:
    """Compute Value at Risk (VaR) as a return percentage at a given confidence level."""
    returns = (final_prices - s0) / s0
    var = np.percentile(returns, (1 - confidence) * 100)
    return round(float(var), 4)


def compute_cvar(final_prices: np.ndarray, s0: float, confidence: float = 0.95) -> float:
    """Compute Conditional Value at Risk (Expected Shortfall) below the VaR threshold."""
    returns = (final_prices - s0) / s0
    var = compute_var(final_prices, s0, confidence)
    tail_losses = returns[returns <= var]
    return round(float(tail_losses.mean()), 4)


def compute_sharpe(
    final_prices: np.ndarray, s0: float, risk_free_rate: float = 0.07
) -> float:
    """Compute annualized Sharpe Ratio from simulated final returns."""
    returns = (final_prices - s0) / s0
    std = float(returns.std())
    if std == 0:
        return 0.0
    excess_return = float(returns.mean()) - risk_free_rate
    return round(excess_return / std, 4)


def compute_max_drawdown(paths: np.ndarray) -> float:
    """
    Compute the average Maximum Drawdown across all simulated paths.
    Calculating per-path avoids volatility cancellation from averaging paths first.
    """
    running_peaks = np.maximum.accumulate(paths, axis=0)
    drawdowns = (paths - running_peaks) / running_peaks
    max_drawdowns_per_path = drawdowns.min(axis=0)
    return round(float(max_drawdowns_per_path.mean()), 4)


def full_risk_report(
    paths: np.ndarray, s0: float, risk_free_rate: float = 0.07
) -> dict[str, float]:
    """Generate a complete summary of risk and price distribution metrics."""
    final_prices = paths[-1]
    return {
        "var_95": compute_var(final_prices, s0, 0.95),
        "var_99": compute_var(final_prices, s0, 0.99),
        "cvar_95": compute_cvar(final_prices, s0, 0.95),
        "cvar_99": compute_cvar(final_prices, s0, 0.99),
        "sharpe_ratio": compute_sharpe(final_prices, s0, risk_free_rate),
        "avg_max_drawdown": compute_max_drawdown(paths),
        "expected_final_price": round(float(final_prices.mean()), 2),
        "median_final_price": round(float(np.median(final_prices)), 2),
        "p05_final_price": round(float(np.percentile(final_prices, 5)), 2),
        "p95_final_price": round(float(np.percentile(final_prices, 95)), 2),
    }
