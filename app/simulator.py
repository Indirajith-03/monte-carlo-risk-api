import numpy as np


def run_monte_carlo(
    s0: float,
    mu: float,
    sigma: float,
    days: int = 252,
    n_simulations: int = 1000,
    seed: int | None = None,
) -> np.ndarray:
    """
    Simulate future stock price paths using Geometric Brownian Motion (GBM).
    Returns a 2D NumPy array of shape (days, n_simulations).
    """
    if s0 <= 0:
        raise ValueError("Starting price (s0) must be positive.")
    if days < 2 or n_simulations < 1:
        raise ValueError("days must be >= 2 and n_simulations must be >= 1.")

    rng = np.random.default_rng(seed)
    dt = 1 / 252

    paths = np.zeros((days, n_simulations))
    paths[0] = s0

    for t in range(1, days):
        z = rng.standard_normal(n_simulations)
        paths[t] = paths[t - 1] * np.exp(
            (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
        )

    return paths
